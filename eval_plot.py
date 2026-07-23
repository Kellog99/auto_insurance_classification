import os

import torch
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader

from inference.load_models import load_pipeline, load_tabularNet
from ingestion.ingestion import load_csv
from main import NUMERICAL_COLUMNS
from plot.roc import plot_roc_curves
from process.cleaning import cleaning
from training.dataloader import get_dataloader
from training.tabular_net import TabularNet

# --------------------------------------------------------------------------- #
# Example usage
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # loading the cleaned dataset
    output_path = "./out"
    df = load_csv(path="~/Desktop/mle_test/train_auto.csv", index_col=0)
    CATEGORICAL_COLUMNS = [col for col in df.columns if col not in NUMERICAL_COLUMNS]

    df = cleaning(
        dataframe=df,
        numerical_columns=NUMERICAL_COLUMNS,
        normalization="mean",
    )

    # list of all the CATEGORICAL columns without the target CATEGORICAL column
    categorical_columns = CATEGORICAL_COLUMNS.copy()
    categorical_columns.remove("TARGET_FLAG")
    # list of all the NUMERICAL columns without the target NUMERICAL column
    numerical_columns = NUMERICAL_COLUMNS.copy()
    numerical_columns.remove("TARGET_AMT")

    device = torch.device("cpu")  # torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred = {}
    y = df[["TARGET_FLAG"]].values


    for model_name in ["logistic", "random_forest", "xgboost", "nn"]:
        if model_name != "nn":
            X = df.drop(columns=["TARGET_AMT", "TARGET_FLAG"])

            pipeline: Pipeline = load_pipeline(model_path=os.path.join(output_path, f"models/{model_name}.joblib"))
            y_pred = pipeline.predict_proba(X)[:, 1]
        else:
            model: TabularNet = load_tabularNet(
                num_card=len(NUMERICAL_COLUMNS) - 1,
                model_path=f"{output_path}/models/nn_state.pth",
                params_path=f"{output_path}/models/model_parameters.json",
                device=device
            )

            dl: DataLoader = get_dataloader(
                df=df,
                num_columns=numerical_columns,
                cat_columns=categorical_columns,
                target_columns=["TARGET_FLAG"],
            )
            with torch.no_grad():
                y_pred = []
                for x_cat, x_num, _ in dl:
                    y_pred.append(model(x_num=x_num, x_cat=x_cat).sigmoid())
                y_pred = torch.cat(y_pred, dim=0).cpu().numpy()

        pred[model_name] = y_pred
    summary = plot_roc_curves(
        y_true=y,
        probas=pred,
        output_path="./out/images/roc.png"
    )
    print(summary)
