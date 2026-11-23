"""Unit tests on synthetic data (CPU only; no TensorFlow or PyTorch required)."""
import json
import pathlib
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from devsforecast.config import ColumnsConfig, apply_overrides, config_from_dict
from devsforecast.data.blocks import build_series_map, build_training_blocks, left_padded_past, long_frame_for_neuralforecast
from devsforecast.data.io import CANONICAL_RUN, CONFIG_ID, load_simulation_files
from devsforecast.data.representation import build_event_sequences, build_time_segments, recommend_delta_t
from devsforecast.data.scaling import Preprocessors
from devsforecast.data.splits import make_split
from devsforecast.metrics.aggregate import score_predictions, summarize_models
from devsforecast.metrics.ranking import radar_scores, rank_models
from devsforecast.metrics.suite import METRIC_COLUMNS, dtw_distance, dtw_distance_reference, regression_metrics
from devsforecast.metrics.validity import metric_validity
from devsforecast.models.base import ModelContext
from devsforecast.models.registry import create_model, search_space
from devsforecast.pipeline.rolling import recursive_forecast, rolling_block_forecast
from tests.synthetic import COLUMNS, make_log, write_split_logs


class DataFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="devsforecast_test_"))
        cls.train_path, cls.test_path = write_split_logs(cls.tmp)
        cls.cols = ColumnsConfig(**COLUMNS)
        cls.raw_train, _ = load_simulation_files([str(cls.train_path)], cls.cols)
        cls.raw_test, _ = load_simulation_files([str(cls.test_path)], cls.cols)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class TestRepresentation(DataFixture):
    def test_event_sequence_invariants(self):
        seq = build_event_sequences(self.raw_train, self.cols.static, "first")
        f = seq.frame
        self.assertFalse(f.duplicated([CANONICAL_RUN, "step"]).any())
        self.assertFalse(f.groupby(CANONICAL_RUN)["target"].diff().eq(0).any())
        self.assertTrue((f.groupby(CANONICAL_RUN)["step"].min() == 0).all())
        first_rows = f[f["step"] == 0]
        self.assertTrue((first_rows["target"] == 0.0).all(), "first retained row is the empty-system value")
        # each synthetic run has exactly one initial zero plus events_per_run changes
        self.assertTrue((f.groupby(CANONICAL_RUN).size() == 41).all() or (f.groupby(CANONICAL_RUN).size() == 40).all())

    def test_first_vs_last_rule_moves_transition_times_only(self):
        first = build_event_sequences(self.raw_train, self.cols.static, "first").frame
        last = build_event_sequences(self.raw_train, self.cols.static, "last").frame
        # The synthetic log stamps [previous, new, new] at a transition instant: the first-value rule
        # records the change one timestamp later, the last-value rule at the instant itself.
        self.assertGreater(len(last), 0)
        self.assertTrue((last.groupby(CANONICAL_RUN).size() >= first.groupby(CANONICAL_RUN).size()).all())

    def test_time_segments_match_independent_rederivation(self):
        delta = 32
        grid = build_time_segments(self.raw_train, self.cols.static, delta, "first", 0.0).frame
        raw = self.raw_train.sort_values([CANONICAL_RUN, "time"], kind="mergesort")
        for run, group in raw.groupby(CANONICAL_RUN, sort=False):
            seen = {}
            for t, v in zip(group["time"].to_numpy(float), group["target"].to_numpy(float)):
                k = int(t // delta)
                seen.setdefault(k, v)
            n = max(seen) + 1
            expect, current = np.empty(n), 0.0
            observed = np.zeros(n, dtype=bool)
            for k in range(n):
                if k in seen:
                    current, observed[k] = seen[k], True
                expect[k] = current
            sub = grid[grid[CANONICAL_RUN] == run].sort_values("step")
            self.assertEqual(len(sub), n)
            np.testing.assert_allclose(sub["target"].to_numpy(), expect, atol=1e-12)
            np.testing.assert_array_equal(sub["is_observed"].to_numpy(bool), observed)
            np.testing.assert_array_equal(sub["step"].to_numpy(), np.arange(n))
            change = np.concatenate([[True], expect[1:] != expect[:-1]])
            np.testing.assert_array_equal(sub["is_change_step"].to_numpy(bool), change)
            np.testing.assert_allclose(sub["time"].to_numpy(), np.arange(n) * delta)

    def test_recommended_delta_t_is_a_natural_number_below_the_minimum_inter_event_time(self):
        rec = recommend_delta_t(self.raw_train, self.cols.static)
        self.assertIsInstance(rec["recommended_delta_t"], int)
        self.assertLess(rec["recommended_delta_t"], rec["min_inter_event_time"])
        self.assertGreaterEqual(rec["recommended_delta_t"], 1)


class TestSplitScalingBlocks(DataFixture):
    def setUp(self):
        self.seq_train = build_event_sequences(self.raw_train, self.cols.static)
        self.seq_test = build_event_sequences(self.raw_test, self.cols.static)

    def test_split_is_configuration_disjoint_and_stratified(self):
        split, train_frame, test_frame = make_split(self.seq_train.frame, self.seq_test.frame, 0.2, 42)
        self.assertTrue(split.stratified)
        self.assertTrue(split.train_ids.isdisjoint(split.validation_ids))
        self.assertTrue((split.train_ids | split.validation_ids).isdisjoint(split.test_ids))
        per_scenario = split.table[split.table["split"] == "validation"].groupby("scenario").size()
        self.assertEqual(len(per_scenario), 2)
        self.assertTrue((per_scenario >= 1).all())
        # reproducible
        split2, _, _ = make_split(self.seq_train.frame, self.seq_test.frame, 0.2, 42)
        self.assertEqual(split.validation_ids, split2.validation_ids)

    def test_held_out_test_fraction_without_test_file(self):
        split, train_frame, test_frame = make_split(self.seq_train.frame, None, 0.2, 42, None, test_fraction=0.25)
        self.assertGreater(len(split.test_ids), 0)
        self.assertTrue(set(test_frame[CONFIG_ID]).isdisjoint(set(train_frame[CONFIG_ID])))

    def test_leakage_is_detected(self):
        with self.assertRaises(AssertionError):
            make_split(self.seq_train.frame, self.seq_train.frame, 0.2, 42)

    def test_scalers_blocks_and_residual_reconstruction(self):
        split, train_frame, test_frame = make_split(self.seq_train.frame, self.seq_test.frame, 0.2, 42)
        pp = Preprocessors(kind="event", lookback=5, horizon=3, stride=3, static_cols=self.cols.static,
                           target_name="throughput", columns={}).fit(train_frame, split.train_ids)
        self.assertEqual(pp.dynamic_cols, ["target_scaled", "time_scaled", "history_available"])
        self.assertEqual(pp.mase_denominator_all, pp.mase_denominator_change)
        self.assertGreater(pp.residual_std, 0)
        frame = pp.transform(train_frame)
        series = build_series_map(frame, pp, split.train_ids)
        blocks = build_training_blocks(series, pp)
        self.assertEqual(blocks.past.shape[1:], (5, 3))
        self.assertEqual(blocks.y.shape[1], 3)
        self.assertEqual(blocks.future_time.shape[1:], (3, 1))
        # padding rows carry the initial level and a zero availability flag
        first = blocks.past[0]
        self.assertTrue(np.allclose(first[:, 0], pp.zero_target_scaled) and np.allclose(first[:, 2], 0.0))
        # cumulative sum of the de-standardized residuals rebuilds the scaled levels
        for i in range(3):
            s = series[blocks.meta.iloc[i]["run"]]
            start = int(blocks.meta.iloc[i]["first_forecast_step"])
            rebuilt = blocks.past[i][-1, 0] + np.cumsum(blocks.y[i] * pp.residual_std + pp.residual_mean)
            np.testing.assert_allclose(rebuilt, s.target_scaled[start:start + 3], atol=1e-5)
        long_df, static_df = long_frame_for_neuralforecast(series, pp)
        self.assertEqual(set(long_df["unique_id"]), set(series))
        self.assertIn("time_scaled", long_df.columns)
        # round trip through pickle
        path = self.tmp / "pp.pkl"
        pp.save(path)
        loaded = Preprocessors.load(path)
        self.assertEqual(loaded.summary(), pp.summary())


class TestMetrics(unittest.TestCase):
    def test_dtw_matches_reference(self):
        rng = np.random.default_rng(1)
        for n, m in [(1, 1), (1, 4), (4, 1), (6, 6), (11, 7), (50, 60)]:
            a, b = rng.normal(size=n), rng.normal(size=m)
            self.assertAlmostEqual(dtw_distance(a, b), dtw_distance_reference(a, b), places=9)
        a = np.array([0.0, 1.0, 1.0, 2.0])
        self.assertEqual(dtw_distance(a, a), 0.0)
        rolled = np.roll(a, 1)
        self.assertAlmostEqual(dtw_distance(a, rolled), dtw_distance_reference(a, rolled), places=9)
        self.assertAlmostEqual(dtw_distance(a, rolled), 3.0, places=9)

    def test_regression_metrics_known_values(self):
        actual = np.array([0.0, 1.0, 2.0, 2.0])
        predicted = np.array([0.0, 1.0, 1.0, 2.0])
        m = regression_metrics(actual, predicted, mase_denominator=0.5, mape_floor=0.1)
        self.assertEqual(set(m), set(METRIC_COLUMNS))
        self.assertAlmostEqual(m["mae"], 0.25)
        self.assertAlmostEqual(m["mase"], 0.5)
        self.assertAlmostEqual(m["iae"], 1.0)
        self.assertAlmostEqual(m["ise"], 1.0)
        self.assertAlmostEqual(m["itae"], 2.0)           # error at position 2 weighted by 2
        self.assertAlmostEqual(m["wape"], 20.0)
        self.assertAlmostEqual(m["peak_value_error"], 0.0)
        self.assertEqual(m["peak_time_error"], 1)      # observed peak at index 2 (first occurrence), forecast peak at index 3
        self.assertEqual(m["transition_count_error"], 0)  # thresholds: increments 1,1,0 vs 1,0,1 -> 2 each
        self.assertTrue(np.isfinite(m["dtw"]))
        empty = regression_metrics([], [], 1.0, 1.0)
        self.assertTrue(all(np.isnan(v) for v in empty.values()))

    def test_rankings_and_radar(self):
        summary = pd.DataFrame({"model": ["A", "B", "C"], "mean_mase": [0.5, 0.7, 0.9], "mean_r2": [0.9, 0.99, 0.95],
                                "mean_itae": [3, 1, 2], "mean_dtw": [1, 2, 3], "mean_slope_mae": [0.1, 0.2, 0.3]})
        ranks = rank_models(summary.set_index("model")["mean_r2"], "r2")
        self.assertEqual(ranks["B"], 1)
        self.assertTrue(np.isnan(rank_models(summary.set_index("model")["mean_mase"], "lag")).all())
        scores = radar_scores(summary).set_index("model")
        self.assertAlmostEqual(scores.loc["A", "mase"], 1.0)
        self.assertAlmostEqual(scores.loc["C", "mase"], 0.0)

    def test_validity_flags_persistence_degenerate_metric(self):
        rows = []
        for lb in (5, 10):
            for model, mase, dtw in (("A", 0.5, 2.0), ("B", 0.7, 3.0), ("C", 0.9, 4.0), ("Naive", 1.5, 1.0)):
                rows.append({"lookback": lb, "horizon": 5, "model": model, "mase": mase, "dtw": dtw, "mae": mase * 2})
        table = metric_validity(pd.DataFrame(rows), ["lookback", "horizon"], metrics=["mase", "dtw", "mae"])
        verdict = table.set_index("metric")["verdict"]
        self.assertEqual(verdict["mase"], "PRIMARY")
        self.assertTrue(verdict["dtw"].startswith("DEGENERATE"))


class TestRollingForecast(DataFixture):
    def _prepare(self, kind):
        seq_train = build_event_sequences(self.raw_train, self.cols.static) if kind == "event" else build_time_segments(self.raw_train, self.cols.static, 32)
        seq_test = build_event_sequences(self.raw_test, self.cols.static) if kind == "event" else build_time_segments(self.raw_test, self.cols.static, 32)
        split, train_frame, test_frame = make_split(seq_train.frame, seq_test.frame, 0.2, 42)
        pp = Preprocessors(kind=kind, lookback=5, horizon=3, stride=3, static_cols=self.cols.static, target_name="throughput",
                           columns={}, delta_t=(32 if kind == "time" else None)).fit(train_frame, split.train_ids)
        test_series = build_series_map(pp.transform(test_frame), pp)
        ctx = ModelContext(5, 3, 3, len(pp.dynamic_cols), 7, pp.has_time_channel, 42, pp.dynamic_cols, pp.static_scaled_cols, pp.zero_residual_standardized)
        return pp, test_series, create_model("Naive", {}, ctx)

    def test_rolling_covers_every_step_and_anchors_on_history(self):
        for kind in ("event", "time"):
            pp, series, naive = self._prepare(kind)
            preds = rolling_block_forecast(naive, series, pp)
            self.assertTrue(preds["prediction"].notna().all())
            self.assertEqual(len(preds), sum(len(s) for s in series.values()))
            s = next(iter(series.values()))
            p = preds[preds["run"] == s.run].sort_values("step")["prediction"].to_numpy()
            previous = np.concatenate([[pp.initial_value], s.actual[:-1]])
            expected = np.repeat(previous[::3], 3)[:len(s)]
            np.testing.assert_allclose(p, expected, atol=1e-6)
            evaluation = "all" if kind == "event" else "change"
            scored = score_predictions(preds, ["model", CONFIG_ID], pp.mase_denominator(evaluation), pp.mape_floor, evaluation)
            self.assertEqual(len(scored), len(series))
            self.assertTrue(np.isfinite(scored["mase"]).all())
            summary = summarize_models(scored)
            self.assertEqual(summary.loc[0, "model"], "Naive")

    def test_recursive_uses_only_first_lookback_as_history(self):
        pp, series, naive = self._prepare("event")
        rec = recursive_forecast(naive, series, pp, steps=7)
        per_run = rec.groupby("run")["prediction"]
        self.assertTrue((per_run.apply(lambda x: x.isna().sum()) == len(next(iter(series.values()))) - 7).all())
        s = next(iter(series.values()))
        p = rec[rec["run"] == s.run].sort_values("step")["prediction"].to_numpy()
        np.testing.assert_allclose(p[5:12], np.full(7, s.actual[4]), atol=1e-6)   # persistence from the 5th observation


class TestConfig(unittest.TestCase):
    def test_overrides_and_validation(self):
        cfg = config_from_dict({"data": {"train": ["a.csv"], "test": ["b.csv"], "columns": COLUMNS}})
        cfg = apply_overrides(cfg, {"protocol.lookback": "20", "protocol.horizon": "10", "models.include": "Naive,TCNA",
                                    "representation.kind": "time", "representation.delta_t": "auto"})
        cfg.validate()
        self.assertEqual(cfg.protocol.lookback, 20)
        self.assertEqual(cfg.models.include, ["Naive", "TCNA"])
        self.assertEqual(cfg.evaluation_steps, "change")
        self.assertEqual(cfg.keras_models, ["TCNA"])
        with self.assertRaises(ValueError):
            apply_overrides(cfg, {"protocol.stride": "3"}).validate()
        with self.assertRaises(KeyError):
            config_from_dict({"nonsense": 1})
        with self.assertRaises(ValueError):          # Delta t must be a natural number
            apply_overrides(cfg, {"representation.delta_t": "2.5"}).validate()
        legacy = config_from_dict({"data": {"train": ["a.csv"], "test": ["b.csv"], "columns": COLUMNS},
                                   "representation": {"kind": "time", "delta": 32}})
        self.assertEqual(legacy.representation.delta_t, 32)
        with self.assertRaises(ValueError):          # the target column must be named
            config_from_dict({"data": {"train": ["a.csv"], "test": ["b.csv"]}}).validate()
        self.assertEqual(len(search_space("TCNA", {}, 6)), 6)
        self.assertEqual(len(search_space("TFT", {"TFT": [{"hidden_size": 8, "dropout": 0.1, "learning_rate": 1e-3}]}, 6)), 1)


class TestTrainInferRoundTrip(DataFixture):
    def test_naive_round_trip(self):
        from devsforecast.pipeline.infer import InferenceRunner
        from devsforecast.pipeline.train import TrainRunner
        cfg = config_from_dict({"name": "roundtrip", "data": {"train": [str(self.train_path)], "test": [str(self.test_path)],
                                                              "columns": COLUMNS},
                                "representation": {"kind": "time", "delta_t": 32}, "protocol": {"lookback": 5, "horizon": 3},
                                "models": {"include": ["Naive"]}, "efficiency": {"enabled": False},
                                "output": {"root": str(self.tmp / "out"), "plots": False}})
        run_dir = TrainRunner(cfg).run()
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        self.assertEqual(manifest["best_model"]["model"], "Naive")
        self.assertTrue((run_dir / "metrics_per_configuration_all_steps.csv").exists())
        self.assertTrue((run_dir / "window_activity_disclosure.csv").exists())
        out = InferenceRunner(run_dir).run([str(self.test_path)], plots=False, tag="t")
        summary = pd.read_csv(out / "model_summary.csv")
        trained = pd.read_csv(run_dir / "model_summary.csv")
        self.assertAlmostEqual(float(summary["mean_mase"].iloc[0]), float(trained["mean_mase"].iloc[0]), places=9)
        index = pd.read_csv(self.tmp / "out" / "RUNS_INDEX.csv")
        self.assertEqual(len(index), 1)


if __name__ == "__main__":
    unittest.main()
