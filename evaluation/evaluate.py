from logging import Logger
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from plot.plot_confusion_matrixes import plot_confusion_matrices


def cross_val(
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        log: Optional[Logger] = None,
        plot: bool = False,
        name: str = "model",
        output_path: Optional[str | Path] = None,
        cv_folds: int = 5,
        random_state: int = 1234
) -> None:
    if log:
        log.info(f"=== Cross-validation {name} ({cv_folds}-fold) ===")

    # cross-validation on the training set
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    if log:
        for metric in scoring:
            scores = cv_results[f"test_{metric}"]
            log.info(
                "CV %-9s: %.4f ± %.4f",
                metric, scores.mean(), scores.std(),
            )

    if log:
        log.info(f"=== Hold-out evaluation {name} ===")

    X_train, X_val, y_train, y_val, = train_test_split(
        X_train,
        y_train,
        test_size=0.1,
        random_state=random_state,
        stratify=y_train, 
    )
    pipeline.fit(X_train, y_train)
    # saving the model
    if output_path:
        output_path = Path(output_path) if isinstance(output_path, str) else output_path
    else:
        output_path = Path("./")

    model_path = output_path / "models"
    model_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, f"{model_path}/{name + '.joblib'}")

    pred = pipeline.predict_proba(X_val)[:, 1] > 0.5

    y_pred = [float(x) for x in pred]
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    if plot:
        if output_path is None:
            raise ValueError("If you want to plot the confusion matrix, the output path must be provided.")
        y_pred_train = pipeline.predict(X_train)
        conf_matrix_train = confusion_matrix(y_train, y_pred_train, normalize="true")
        conf_matrix_val = confusion_matrix(y_val, y_pred, normalize="true")
        output_path = Path(output_path) if isinstance(output_path, str) else output_path
        plot_path = output_path / f"images/{name}_confusion_matrix.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_confusion_matrices(
            confusion_matrix_train=conf_matrix_train,
            confusion_matrix_val=conf_matrix_val,
            output_path=plot_path,
        )
    if log:
        log.info("Accuracy:  %.4f", acc)
        log.info("Precision: %.4f", prec)
        log.info("Recall:    %.4f", rec)
        log.info("F1 score:  %.4f", f1)
