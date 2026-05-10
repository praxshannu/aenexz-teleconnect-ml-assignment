import pandas as pd
from pathlib import Path


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: str, index: bool = False):
    """Save a dataframe to a CSV file, creating the directory if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
