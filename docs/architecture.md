# Architecture

## Package layout

```
src/devsforecast/
  cli.py              commands: info, inspect, train, infer, sweep, report
  config.py           FrameworkConfig and its sections; YAML loading; --set overrides
  data/
    io.py             reading output files into the canonical frame (run, time, target, scenario, c_r)
    representation.py discrete-event sequences and time segments; Delta t recommendation
    splits.py         configuration-disjoint train / validation / test split
    scaling.py        Preprocessors: scalers, MASE scales; stored as JSON
    blocks.py         per-run series, padded look-back windows, training blocks W_train
  models/
    base.py           ForecastModel interface (G_theta), ModelContext, BlockInputs
    naive.py          persistence baseline
    keras_models.py   TCNA, TCN, LSTM
    nf_models.py      TFT, Autoformer, FEDformer, N-BEATSx
    registry.py       model families and the search spaces Phi_m
  pipeline/
    train.py          training mode (Algorithm 1 for one (L, H))
    tuning.py         candidate training and validation-MASE selection
    rolling.py        rolling block forecasts (Eq. 1) and recursive forecasts
    infer.py          inference mode on new output files
    sweep.py          one training process per (L, H) in Omega^rho
    efficiency.py     parameters, artifact size, latency, Pareto fronts
  metrics/
    suite.py          the 20 accuracy measures
    aggregate.py      scoring per configuration / scenario / lead; summaries
    ranking.py        ranks, Spearman agreement, radar scores
    validity.py       metric validity audit
  report/
    artifacts.py      run-directory layout
    figures.py        per-run and cross-run figures
    tables.py         cross-run tables and LaTeX export
    build.py          the cross-run report
  utils/              runtime (devices, seeds, versions), hashing, logging
```

## Data flow of a training run

```mermaid
flowchart LR
    A["Simulation output<br/>y_r(t), c_r"] --> B["load_simulation_files"]
    B --> C{"representation.kind"}
    C -- event --> D["build_event_sequences<br/>one step per change"]
    C -- time --> E["build_time_segments<br/>segments of Δt"]
    D --> F["make_split<br/>R_train / R_val / R_test"]
    E --> F
    F --> G["Preprocessors.fit<br/>on R_train"]
    G --> H["build_training_blocks<br/>W_train, W_val"]
    H --> I["tune_and_train<br/>Φ_m → θ*"]
    I --> J["rolling_block_forecast<br/>R_test, Eq. 1"]
    J --> K["score_predictions<br/>20 measures on J_r"]
    K --> L["run directory"]
```

## Main classes

```mermaid
classDiagram
    direction LR
    class FrameworkConfig {
        +DataConfig data
        +RepresentationConfig representation
        +ProtocolConfig protocol
        +ModelsConfig models
        +validate()
    }
    class Sequences {
        +str kind
        +DataFrame frame
        +int delta_t
    }
    class Preprocessors {
        +int lookback
        +int horizon
        +fit(frame, ids)
        +transform(frame)
        +save(path)
        +load(path)$
    }
    class SeriesData {
        +str run
        +ndarray step
        +ndarray actual
        +ndarray dyn
    }
    class ForecastModel {
        <<abstract>>
        +fit(data, final)
        +predict_residuals(inputs)
        +save(directory)
        +load(name, directory, ctx)$
    }
    class NaiveModel
    class KerasForecastModel
    class NeuralForecastModel
    class TrainRunner {
        +run() Path
    }
    class InferenceRunner {
        +run(inputs, models, mode) Path
    }
    ForecastModel <|-- NaiveModel
    ForecastModel <|-- KerasForecastModel
    ForecastModel <|-- NeuralForecastModel
    TrainRunner ..> FrameworkConfig
    TrainRunner ..> Sequences
    TrainRunner ..> Preprocessors
    TrainRunner ..> ForecastModel
    InferenceRunner ..> Preprocessors
    InferenceRunner ..> ForecastModel
    Preprocessors ..> SeriesData
```

## Adding a model

1. Subclass `ForecastModel` (`models/base.py`) and implement `fit`, `predict_residuals`
   (it returns the $H$ standardized residuals of each block), `save` and `load`.
2. Register its family and search space in `models/registry.py`, and add its name to
   `ALL_MODELS` in `config.py`.
3. The tuning, the rolling evaluation, the measures and the reports then work for it
   unchanged.

## Heavy dependencies are optional

The data layer, the measures, the Naive baseline, the reports and the core tests need only
numpy, pandas, scipy, scikit-learn, matplotlib and PyYAML. TensorFlow and PyTorch are
imported only when one of their models is trained or loaded.
