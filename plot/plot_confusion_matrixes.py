from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrices(
        confusion_matrix_train: Optional[list[list[float]]] = None,
        confusion_matrix_val: Optional[list[list[float]]] = None,
        output_path: str | Path = "./confusion_matrix.png",
) -> None:
    """
    This function expects regularized matrices, i.e. the sum over the column is 1.
    """
    if confusion_matrix_train is None and confusion_matrix_val is None:
        raise ValueError("Must specify either confusion_matrix_train or confusion_matrix_val")

    # 1. Determine layout dynamically
    has_train = confusion_matrix_train is not None
    has_val = confusion_matrix_val is not None
    ncols = 2 if (has_train and has_val) else 1
    figsize = (12, 6) if ncols == 2 else (6, 5)

    fig, axs = plt.subplots(nrows=1, ncols=ncols, figsize=figsize)
    fig.suptitle("Normalized Confusion Matrices (Probabilities)", fontsize=14, fontweight='bold')

    # 2. Map axes properly (subplots returns a single axis object if ncols=1, or an array if ncols>1)
    ax_train = axs[0] if ncols == 2 else axs
    ax_val = axs[1] if ncols == 2 else axs

    # 3. Plot Training Matrix if available
    if has_train:
        disp_train = ConfusionMatrixDisplay(confusion_matrix=np.array(confusion_matrix_train))
        disp_train.plot(ax=ax_train, cmap='Blues', im_kw={'vmax': 1.0})
        ax_train.set_title("Training (Recall/True Positive Rate)")

    # 4. Plot Validation Matrix if available
    if has_val:
        disp_val = ConfusionMatrixDisplay(confusion_matrix=np.array(confusion_matrix_val))
        disp_val.plot(ax=ax_val, cmap='Blues', im_kw={'vmax': 1.0})
        ax_val.set_title("Validation (Recall/True Positive Rate)")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
