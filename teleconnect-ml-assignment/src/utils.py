import os
from pathlib import Path
import joblib


def ensure_dir(path: str):
    """Ensure that a directory exists."""
    if not path:
        return
    Path(path).mkdir(parents=True, exist_ok=True)


def save_model(model, path: str):
    """Persist a model object to disk."""
    directory = Path(path).parent
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    """Load a persisted model from disk."""
    return joblib.load(path)
