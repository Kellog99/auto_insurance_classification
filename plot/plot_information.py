import os
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

from plot.plot import plot_corr, plot_distribution


def plot_information(
        df: pd.DataFrame,
        numerical_columns: list[str],
        categorical_columns: list[str],
        output_path: str,
) -> None:
    plot_corr(
        df=df[numerical_columns],
        save=True,
        output_path=os.path.join(output_path, "images")
    )
    # correlation plot among categorical variables
    if categorical_columns is not None:
        for col in categorical_columns:
            vars = df[col].unique()
            mapping = {var: i for i, var in enumerate(vars)}
            df[col] = df[col].map(mapping)
    plot_corr(
        df=df,
        save=True,
        name="categorical_correlation.png",
        output_path=os.path.join(output_path, "images")
    )
    plot_distribution(
        dataframe=df[numerical_columns],
        save=True,
        output_path=os.path.join(output_path, "images")
    )
    plot_distribution(
        dataframe=df[categorical_columns],
        categorical_columns=categorical_columns,
        save=True,
        name="grid_with_categorical.png",
        output_path=os.path.join(output_path, "images")
    )
    # Last plot is for the balancing seeing if the classes are balanced.
    plt.hist(df.TARGET_FLAG.values.tolist())
    plt.title("Balancement of the classes ", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'class_balance.png'))


def plot_boxplot(
        df: pd.DataFrame,
        output_path: str | Path,
        columns: list[str],
) -> None:
    if len(columns) == 0:
        return

    # 1. Clean missing values and extract clean data per column
    data_to_plot = [df[col].dropna().values for col in columns]

    fig, ax = plt.subplots(figsize=(10, 6))

    # 2. Pass all columns at once so Matplotlib places them side-by-side
    ax.boxplot(data_to_plot, label=columns)
    ax.set_title("Boxplot of Columns")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # 3. Handle saving or displaying safely
    save_file = Path(output_path).expanduser()

    # If output_path is a directory, append default filename
    if save_file.is_dir() or not save_file.suffix:
        save_file = save_file / "images/boxplot.png"

    # Ensure target directory exists before saving
    save_file.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_file)
    plt.close()
