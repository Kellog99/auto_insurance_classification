import os
from typing import Optional

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from tqdm import tqdm


def plot_corr(
        df: pd.DataFrame,
        absolute: bool = True,
        save: bool = False,
        name: Optional[str] = None,
        output_path: Optional[str] = None,
) -> None:
    """
    This function will plot the correlation between numerical variables.
    """
    # df = your dataframe
    corr = df.corr()
    if absolute:
        corr = corr.abs()

    plt.figure(figsize=(16, 12))
    sns.heatmap(
        corr,
        annot=True,  # show correlation values
        fmt=".2f",
        cmap="coolwarm",  # similar to R's default diverging palette
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("Correlation Matrix")
    plt.tight_layout()
    if save:
        if output_path is None:
            raise ValueError("You must provide a path to save the plot")
        plt.savefig(os.path.join(output_path, name if name else 'correlation_matrix.png'))
    plt.close()


def plot_distribution(
        dataframe: pd.DataFrame,
        categorical_columns: Optional[list[str]] = None,
        save: bool = False,
        name: Optional[str] = None,
        output_path: Optional[str] = None,
) -> None:
    # before doing any plot, it is necessary to do the conversion of the categorical value
    # into "number" with a counting
    df = dataframe.copy()
    if categorical_columns is not None:
        for col in categorical_columns:
            vars = df[col].unique()
            mapping = {var: i for i, var in enumerate(vars)}
            df[col] = df[col].map(mapping)

    columns = df.columns.tolist()
    n = len(columns)

    fig, axes = plt.subplots(
        nrows=n,
        ncols=n,
        figsize=(5 * n, 5 * n)
    )

    for i in tqdm(range(n)):
        for j in range(0, i + 1):
            col = columns[i]
            row = columns[j]
            x = df[col].values
            y = df[row].values

            if i != j:

                axes[i, j].plot(x, y, marker='o', linestyle='', markersize=3)

                axes[i, j].set_xlabel(row)
                axes[i, j].set_ylabel(col)
            else:
                axes[i, j].hist(x)

        # hide unused axes (diagonal and upper triangle) so they don't render empty boxes
        for j in range(i, n):
            axes[i, j].axis('off')

    plt.suptitle("Pairwise Correlation Grid", y=1.02, fontsize=14)
    plt.tight_layout()

    if save:
        if output_path is None:
            raise ValueError("You must provide a path to save the plot")
        plt.savefig(os.path.join(output_path, name if name else 'correlation_grid.png'))
    plt.close()
