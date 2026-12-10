"""Load a trained model from trained-models/ and predict on flow features.

Every trained-models/<experiment>/<model>.pkl is a full sklearn Pipeline saved by
research-mlids.ipynb:

    cast (float32) -> scaler (StandardScaler) -> [pca] -> [smote] -> classifier

So the model already contains its preprocessing: we only have to hand it the raw
CICFlowMeter features in the same columns as the training split. SMOTE only acts
while fitting, so it is dropped before predicting (as the notebook does).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any

# cuML compiles kernels with cupy, which finds the CUDA headers through CONDA_PREFIX.
# `conda activate` sets it, but calling the env's python directly (or through sudo) does not.
os.environ.setdefault("CONDA_PREFIX", sys.prefix)

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINED_MODELS_DIR = os.path.join(ROOT, "trained-models")
CACHE_DIR = os.path.join(ROOT, "cache")

MODEL_NAMES = {
    "knn": "KNN",
    "svm": "SVM",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "logreg": "Logistic Regression",
}


# ---------------------------------------------------------------------------
# The pickles reference a few objects that were defined inside the notebook
# (so they live in __main__). They must exist in __main__ before joblib.load.
# ---------------------------------------------------------------------------
def _to_float32(x):
    return x.astype(np.float32)


def make_smote_targets(labels, target_rank: int = 1):  # only used while fitting
    return {}


def _install_notebook_objects() -> None:
    import __main__

    __main__._to_float32 = _to_float32
    __main__.make_smote_targets = make_smote_targets
    try:  # cuML models (svm, rf, knn, logreg) need the rapids env and a GPU
        from cuml.ensemble import RandomForestClassifier
        from cuml.svm import SVC

        class RetrySVC(SVC):
            pass

        class LeakFreeRandomForestClassifier(RandomForestClassifier):
            pass

        RetrySVC.__module__ = LeakFreeRandomForestClassifier.__module__ = "__main__"
        __main__.RetrySVC = RetrySVC
        __main__.LeakFreeRandomForestClassifier = LeakFreeRandomForestClassifier
    except ImportError:
        pass


def list_models() -> list[tuple[str, str]]:
    """(experiment, model) pairs found in trained-models/."""
    found = []
    for path in sorted(glob.glob(os.path.join(TRAINED_MODELS_DIR, "*", "*.pkl"))):
        experiment = os.path.basename(os.path.dirname(path))
        found.append((experiment, os.path.splitext(os.path.basename(path))[0]))
    return found


def split_experiment(experiment: str) -> tuple[str, str]:
    """'binary_wout-smote_with-pca' -> ('binary', 'no SMOTE · PCA')."""
    kind, _, rest = experiment.partition("_")
    smote = "SMOTE" if "with-smote" in rest else "no SMOTE"
    pca = "PCA" if "with-pca" in rest else "no PCA"
    return kind, f"{smote} · {pca}"


def read_classes(experiment: str) -> list[str]:
    try:
        with open(os.path.join(CACHE_DIR, experiment, "classes.json")) as file:
            return json.load(file)
    except OSError:
        return []


@dataclass
class LoadedModel:
    experiment: str
    model_name: str
    preprocessing: Pipeline
    classifier: Any
    feature_names: list[str]
    classes: list[str]
    steps: list[tuple[str, str]] = field(default_factory=list)  # (step name, description)

    @property
    def title(self) -> str:
        return f"{MODEL_NAMES.get(self.model_name, self.model_name)}  ·  {self.experiment}"

    def predict(self, features: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        """Returns the class name and confidence (NaN if the model has no predict_proba) of each row."""
        components = self.preprocessing.transform(features[self.feature_names])
        confidence = np.full(len(features), np.nan)
        try:
            probabilities = _to_numpy(self.classifier.predict_proba(components))
            indices = probabilities.argmax(axis=1)
            confidence = probabilities.max(axis=1)
        except (AttributeError, NotImplementedError, ValueError):
            indices = _to_numpy(self.classifier.predict(components)).astype(int)
        return [self.classes[i] for i in indices], confidence


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "to_numpy"):  # cudf / pandas
        values = values.to_numpy()
    if hasattr(values, "get"):  # cupy
        values = values.get()
    return np.asarray(values)


def _describe_step(name: str, step: Any) -> str:
    if name == "cast":
        return "cast every feature to float32"
    if name == "scaler":
        return f"StandardScaler: (x - mean) / std over {step.n_features_in_} features"
    if name == "pca":
        variance = step.explained_variance_ratio_.sum() * 100
        return f"PCA: {step.n_features_in_} features -> {step.n_components_} components ({variance:.1f}% variance)"
    if hasattr(step, "fit_resample"):
        return f"SMOTE (k={getattr(step, 'k_neighbors', '?')}): training only, skipped when predicting"
    return f"{type(step).__name__} classifier"


def load_model(experiment: str, model_name: str) -> LoadedModel:
    _install_notebook_objects()
    pipeline: Pipeline = joblib.load(os.path.join(TRAINED_MODELS_DIR, experiment, f"{model_name}.pkl"))

    steps = [(name, _describe_step(name, step)) for name, step in pipeline.steps]
    preprocessing = Pipeline([(n, s) for n, s in pipeline.steps[:-1] if not hasattr(s, "fit_resample")])
    classifier = pipeline.steps[-1][1]
    if hasattr(classifier, "get_xgb_params"):
        classifier.set_params(device="cpu")  # a few hundred flows: CPU is enough, and no GPU/CPU copy warning

    feature_names = None
    for _, step in pipeline.steps:
        if hasattr(step, "feature_names_in_"):
            feature_names = list(step.feature_names_in_)
            break
    if feature_names is None:
        raise ValueError(f"{experiment}/{model_name}: the pipeline does not record its input feature names")

    classes = read_classes(experiment)  # LabelEncoder order: index i -> classes[i]
    if not classes:
        raise FileNotFoundError(f"cache/{experiment}/classes.json is missing")

    return LoadedModel(experiment, model_name, preprocessing, classifier, feature_names, classes, steps)
