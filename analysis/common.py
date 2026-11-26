"""Shared paths, arithmetic and checks for the saved-output replay."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/hybrid_reports/reports"
KIT = ROOT / "validation/CPU_VERIFICATION"
SUP = ROOT / "evidence/supplement"
EXT = SUP / "fresh_evidence/extended"
CPU = SUP / "CPU_Revision"
TABLES = ROOT / "tables"
FIG = ROOT / "CURRENT_FIGURES"
STATS = ROOT / "CURRENT_INDEPENDENT_STATISTICS"
TEST = tuple(f"H{i:02d}" for i in range(11, 51))
SELECT = tuple(f"H{i:02d}" for i in range(1, 11))
sys.path.insert(0, str(ROOT / "code/hybrid"))

def read(path):
    return json.loads(Path(path).read_bytes())

def csvrows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def require(condition, description):
    if not condition:
        raise ValueError(description)

def near(actual, expected, description):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"{description}: {actual} versus {expected}")

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def interval(values, seed):
    values = np.asarray(values, dtype=float)
    sample = np.random.default_rng(seed).integers(len(values), size=(20000, len(values)))
    return np.quantile(values[sample].mean(axis=1), [.025, .975])

def holm(values):
    result = {}
    previous = 0
    for i, key in enumerate(sorted(values, key=values.get)):
        previous = max(previous, min(1.0, (len(values) - i) * values[key]))
        result[key] = previous
    return result
