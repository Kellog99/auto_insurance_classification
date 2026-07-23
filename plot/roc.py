from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc


def youden_threshold(
        y_true: pd.Series,
        y_proba: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Computes the classification threshold that maximizes Youden's J
    statistic: J = TPR - FPR = sensitivity + specificity - 1.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return (
        thresholds[best_idx],
        tpr[best_idx],
        fpr[best_idx],
        j_scores[best_idx],
    )


def plot_roc_curves(
        y_true: pd.Series,
        probas: Dict[str, np.ndarray],
        output_path: Optional[str] = None,
        title: str = "ROC Curves",
        mark_youden: bool = True,
):
    """
    Plot ROC curves (left) and Precision vs False Positive Rate (right)
    for multiple models.
    """
    fig, (ax_roc, ax_prec) = plt.subplots(
        1,
        2,
        figsize=(17, 7),
        sharex=True,
    )

    summary_rows = []
    colors = plt.cm.tab10(np.linspace(0, 1, len(probas)))

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    for (name, y_proba), color in zip(probas.items(), colors):
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        # Compute precision at each ROC threshold
        tp = tpr * P
        fp = fpr * N
        precision = np.divide(
            tp,
            tp + fp,
            out=np.ones_like(tp),
            where=(tp + fp) != 0,
        )

        # ROC curve
        ax_roc.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{name} (AUC={roc_auc:.3f})",
        )

        # Precision vs FPR
        ax_prec.plot(
            fpr,
            precision,
            color=color,
            linewidth=2,
            label=name,
        )

        if mark_youden:
            best_thr, best_tpr, best_fpr, best_J = youden_threshold(
                y_true, y_proba
            )

            # Find corresponding threshold index
            idx = np.argmin(np.abs(thresholds - best_thr))
            best_precision = precision[idx]
            best_recall = best_tpr  # recall == sensitivity == TPR

            # Compute Accuracy at best threshold
            best_tp = best_tpr * P
            best_tn = (1 - best_fpr) * N
            best_acc = (best_tp + best_tn) / (P + N)

            # F1 score = harmonic mean of precision and recall
            if (best_precision + best_recall) > 0:
                best_f1 = (
                        2 * best_precision * best_recall
                        / (best_precision + best_recall)
                )
            else:
                best_f1 = 0.0

            ax_roc.scatter(
                best_fpr,
                best_tpr,
                color=color,
                edgecolor="black",
                s=70,
                zorder=5,
            )

            ax_prec.scatter(
                best_fpr,
                best_precision,
                color=color,
                edgecolor="black",
                s=70,
                zorder=5,
            )

            summary_rows.append(
                {
                    "model": name,
                    "auc": roc_auc,
                    "best_threshold": best_thr,
                    "sensitivity_tpr": best_tpr,
                    "precision": best_precision,
                    "recall": best_recall,
                    "f1score": best_f1,
                    "accuracy": best_acc,
                }
            )
        else:
            summary_rows.append(
                {
                    "model": name,
                    "auc": roc_auc,
                }
            )

    # ROC formatting
    ax_roc.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        linewidth=1,
        label="Chance",
    )
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title(title)
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=9)

    # Precision plot formatting
    ax_prec.set_xlim(-0.02, 1.02)
    ax_prec.set_ylim(-0.02, 1.02)
    ax_prec.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_prec.set_ylabel("Precision")
    ax_prec.set_title("Precision vs False Positive Rate")
    ax_prec.grid(alpha=0.3)
    ax_prec.legend(loc="lower left", fontsize=9)

    fig.tight_layout()

    if output_path:
        print(f"Saving to {output_path}")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    return pd.DataFrame(summary_rows)
