import os

import matplotlib.pyplot as plt
import torch
from sklearn.pipeline import Pipeline

from inference.load_models import load_pipeline, load_tabularNet
from ingestion.ingestion import load_csv
from process.cleaning import cleaning
from training.tabular_net import TabularNet


def test_models(
        test_path: str,
        numerical_columns: list[str],
        output_path: str,
        device: torch.device,
        thresholds: dict[str, float],
        random_state: int = 1234,
):
    test_df = load_csv(
        path=test_path,
        index_col=0
    )
    test_df.drop(columns=["TARGET_FLAG", "TARGET_AMT"], inplace=True, errors="ignore")
    # categorical variables
    categorical_columns = [col for col in test_df.columns if col not in numerical_columns]

    # cleaning the dataset
    x_test = cleaning(
        dataframe=test_df,
        numerical_columns=numerical_columns,
        random_state=random_state,
        save=False
    )
    out = []
    for model_name in ["logistic", "random_forest", "xgboost", "nn"]:
        threshold = thresholds[model_name]
        if model_name != "nn":
            pipeline: Pipeline = load_pipeline(os.path.join(output_path, f"models/{model_name}.joblib"))
            y_pred = (pipeline.predict_proba(x_test)[:, 1] > threshold).astype(float)
            out.append(y_pred)

        else:
            df = x_test.copy()

            model: TabularNet = load_tabularNet(
                num_card=len(numerical_columns),
                model_path=f"{output_path}/models/nn_state.pth",
                params_path=f"{output_path}/models/model_parameters.json",
                device=device
            )
            x_cat: torch.Tensor = torch.tensor(df[categorical_columns].values, dtype=torch.long).to(device)
            x_num: torch.Tensor = torch.tensor(df[numerical_columns].values, dtype=torch.float32).to(device)

            with torch.no_grad():
                y_pred = (model(x_num=x_num, x_cat=x_cat).sigmoid() > threshold).float().detach().cpu()
                out.append(y_pred.numpy())

    plt.figure(figsize=(10, 2))
    plt.imshow(out, cmap="gray", interpolation="nearest", aspect="auto", vmin=0, vmax=1)
    plt.yticks(range(len(out)), [model_name for model_name in ["logistic", "random_forest", "xgboost", "nn"]])
    plt.savefig(f"{output_path}/images/model_predictions.png", bbox_inches="tight")
    plt.close()

    # --- Vectorized Pairwise Agreement Matrix ---
    out = torch.as_tensor(list(out)).float().to(device)
    num_models = out.shape[0]
    # Broadening (num_models, 1, N) == (1, num_models, N) -> (num_models, num_models)
    matrix = (out.unsqueeze(1) == out.unsqueeze(0)).float().mean(dim=-1).cpu().numpy()

    # --- Plotting ---
    plt.figure(figsize=(8, 6))
    im = plt.imshow(matrix, cmap="Blues", vmin=0, vmax=1)

    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label("Agreement Rate", rotation=270, labelpad=15)

    # Label axes
    model_names = ["logistic", "random_forest", "xgboost", "nn"]
    plt.xticks(range(num_models), model_names)
    plt.yticks(range(num_models), model_names)
    plt.title("Inter-Model Prediction Agreement Matrix")

    # Annotate each cell with its numerical value
    for i in range(num_models):
        for j in range(num_models):
            val = matrix[i, j]
            # Choose text color based on background darkness
            color = "white" if val > 0.7 else "black"
            plt.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                weight="bold",
            )

    plt.tight_layout()
    plt.savefig(f"{output_path}/images/test_predictions.png", bbox_inches="tight", dpi=300)
    plt.close()
