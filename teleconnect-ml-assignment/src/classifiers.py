from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_classifier(random_state: int = 42) -> Pipeline:
    """Build a simple logistic regression classifier pipeline."""
    return Pipeline([
        ('scale', StandardScaler()),
        ('classifier', LogisticRegression(random_state=random_state, max_iter=1000))
    ])
