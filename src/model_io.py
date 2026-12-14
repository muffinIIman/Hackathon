"""Save and reload the XGBoost model together with its train-fitted preprocessing.

Scoring from disk has to repeat the chosen training variant exactly: medians
fitted on days 1–60, the missingness flags those medians were paired with, and
the merchant_category levels seen in training. Levels are never re-inferred
from the frame being scored.

Run the trainer (`python -m src.train`) to write models/preprocess.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config

_REQUIRED_KEYS = (
    "medians",
    "missing_flag_columns",
    "merchant_category_levels",
    "column_order",
    "model_version",
)
_FLAG_SUFFIX = "_is_missing"


def build_preprocessing(train: pd.DataFrame, *, impute: bool, model_version: str) -> dict:
    """Fit preprocessing on `train` only.

    `train` must already be restricted to days 1–60. Medians come from a
    scikit-learn median imputer fitted on that frame. Category levels are the
    sorted unique values of `merchant_category` in that frame.
    """
    numeric = list(config.FEATURE_COLUMNS)
    missing = [c for c in numeric if c not in train.columns]
    if "merchant_category" not in train.columns:
        missing.append("merchant_category")
    if missing:
        raise KeyError(f"Training frame is missing columns: {missing}")
    if train["merchant_category"].isna().any():
        raise RuntimeError("Train merchant_category has missing values.")

    if impute:
        imputer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
        imputer.fit(train[numeric])
        stats = imputer.named_steps["imputer"].statistics_
        medians: dict[str, float] = {}
        for col, stat in zip(numeric, stats):
            value = float(stat)
            if not np.isfinite(value):
                raise RuntimeError(f"Median for {col} fitted on train is not finite.")
            medians[col] = value
        flag_sources = [c for c in numeric if bool(train[c].isna().any())]
    else:
        medians = {}
        flag_sources = []

    levels = sorted(train["merchant_category"].astype(str).unique())
    flags = [f"{col}{_FLAG_SUFFIX}" for col in flag_sources]
    return {
        "medians": medians,
        "missing_flag_columns": flags,
        "merchant_category_levels": levels,
        "column_order": numeric + flags + ["merchant_category"],
        "model_version": model_version,
    }


def save_preprocessing(preprocess: dict, path: Path | None = None) -> Path:
    """Write models/preprocess.json."""
    _validate_preprocess(preprocess)
    if not preprocess["model_version"]:
        raise RuntimeError("model_version is empty; set it before saving preprocessing.")
    dest = config.PREPROCESS_JSON if path is None else Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Medians are plain floats so the file round-trips through json.loads.
    payload = {
        "medians": {k: float(v) for k, v in preprocess["medians"].items()},
        "missing_flag_columns": list(preprocess["missing_flag_columns"]),
        "merchant_category_levels": list(preprocess["merchant_category_levels"]),
        "column_order": list(preprocess["column_order"]),
        "model_version": str(preprocess["model_version"]),
    }
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def load_model(
    model_path: Path | None = None,
    preprocess_path: Path | None = None,
) -> tuple[XGBClassifier, dict]:
    """Load the saved booster and the train-fitted preprocessing."""
    model_path = config.MODEL_JSON if model_path is None else Path(model_path)
    preprocess_path = config.PREPROCESS_JSON if preprocess_path is None else Path(preprocess_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")
    if not preprocess_path.exists():
        raise FileNotFoundError(f"Missing preprocessing file: {preprocess_path}")

    model = XGBClassifier(enable_categorical=True, device="cpu")
    # sklearn 1.10 dropped `_estimator_type`; XGBoost 2.1 still checks it on load.
    model._estimator_type = "classifier"
    model.load_model(model_path)

    preprocess = json.loads(preprocess_path.read_text(encoding="utf-8"))
    _validate_preprocess(preprocess)
    return model, preprocess


def prepare_features(df: pd.DataFrame, preprocess: dict) -> pd.DataFrame:
    """Build the model matrix from raw feature columns plus merchant_category.

    Missingness flags are taken from the pre-fill NaNs. Numeric NaNs are filled
    with the saved train medians. `merchant_category` is cast with the saved
    level list; a value that was not in the training days raises ValueError.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("prepare_features expects a pandas DataFrame.")
    _validate_preprocess(preprocess)

    flags = list(preprocess["missing_flag_columns"])
    levels = list(preprocess["merchant_category_levels"])
    order = list(preprocess["column_order"])
    medians: dict[str, float] = dict(preprocess["medians"])

    needed = [c for c in order if c not in flags and c != "merchant_category"]
    if not medians:
        numeric_cols = needed
    else:
        numeric_cols = list(medians)
    flag_sources = []
    for flag in flags:
        if not flag.endswith(_FLAG_SUFFIX):
            raise ValueError(f"Missing-flag column {flag!r} does not end with {_FLAG_SUFFIX!r}.")
        flag_sources.append(flag[: -len(_FLAG_SUFFIX)])

    required = set(numeric_cols) | set(flag_sources) | {"merchant_category"}
    absent = sorted(required - set(df.columns))
    if absent:
        raise KeyError(f"Frame is missing columns required by preprocess.json: {absent}")

    out = pd.DataFrame(index=df.index)
    for flag, source in zip(flags, flag_sources):
        out[flag] = df[source].isna().astype(np.int8)

    if medians:
        for col, median in medians.items():
            filled = df[col].astype("float64")
            out[col] = filled.fillna(float(median))
    else:
        for col in numeric_cols:
            out[col] = df[col].to_numpy()

    categories = df["merchant_category"]
    as_str = categories.astype(str)
    unknown = categories.isna() | ~as_str.isin(levels)
    if bool(unknown.any()):
        bad = sorted(set(as_str[unknown].tolist()))
        raise ValueError(
            f"Unknown merchant_category {bad}. "
            f"Saved training levels are {levels}. "
            "Levels are fixed at train time and are not inferred from this frame."
        )
    out["merchant_category"] = pd.Categorical(as_str, categories=levels)

    extra = [c for c in order if c not in out.columns]
    if extra:
        raise KeyError(f"prepare_features did not produce columns: {extra}")
    return out.loc[:, order]


def _validate_preprocess(preprocess: dict) -> None:
    if not isinstance(preprocess, dict):
        raise TypeError("preprocess must be a dict.")
    missing = [k for k in _REQUIRED_KEYS if k not in preprocess]
    if missing:
        raise KeyError(f"preprocess.json is missing keys: {missing}")
