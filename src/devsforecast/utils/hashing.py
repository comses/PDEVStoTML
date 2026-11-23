import hashlib
import json
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj):
    return sha256_text(json.dumps(obj, sort_keys=True, default=str))


def short_digest(obj, length=10):
    return sha256_json(obj)[:length]


def file_size_mb(path):
    path = Path(path)
    if not path.exists():
        return float("nan")
    if path.is_file():
        return path.stat().st_size / (1024 ** 2)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 2)
