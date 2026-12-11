from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from src.data_loader import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
    ])


def build_model(model_name="Logistic Regression"):
    if model_name == "Decision Tree":
        classifier = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=5, random_state=42
        )
    else:
        classifier = LogisticRegression(max_iter=2000, class_weight="balanced")
    return Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", classifier),
    ])
