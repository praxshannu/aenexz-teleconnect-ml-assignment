from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_regressor(random_state: int = 42) -> Pipeline:
    """Build a simple ridge regression pipeline."""
    return Pipeline([
        ('scale', StandardScaler()),
        ('regressor', Ridge(random_state=random_state))
    ])
