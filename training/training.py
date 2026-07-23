from typing import Optional, Literal

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def build_pipeline(
        max_iters: Optional[int] = 100,
        model_name: Literal["logistic", "random_forest", "xgboost"] = "random_forest",
        random_state: Optional[int] = 1234,
        n_estimators: int = 200,
        scale_pos_weight: Optional[float] = None,
) -> Pipeline:
    match model_name:

        case "logistic":
            clf = LogisticRegression(
                max_iter=max_iters,
                class_weight="balanced",
                solver="lbfgs",
                random_state=random_state,
            )

        case "random_forest":
            print("n_estimators:", n_estimators)
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=None,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )

        case "xgboost":
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
            )

        case _:
            raise ValueError("Invalid model name")

    return Pipeline([
        ("classifier", clf)
    ])
