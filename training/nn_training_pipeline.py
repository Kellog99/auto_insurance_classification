import json
import os
from logging import Logger
from typing import Optional

import pandas as pd
import torch
from matplotlib import pyplot as plt
from pydantic import BaseModel
from sklearn.metrics import confusion_matrix

from plot.plot_confusion_matrixes import plot_confusion_matrices
from training.dataloader import get_dataloader
from training.neural_network import train, compute_classification_metrics
from training.tabular_net import TabularNet


class ModelParameters(BaseModel):
    hidden_dims: int = 1024
    categorical_cardinalities: list[int]
    lr: float = 0.001
    epochs: int = 100
    batch_size: int = 1024


def nn_training_pipeline(
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        model_parameters: ModelParameters | dict,
        numerical_columns: list[str],
        categorical_columns: list[str],
        target_columns: list[str],
        output_path: Optional[str] = None,
        log: Optional[Logger] = None,
        device: torch.device = torch.device("cpu")
) -> None:
    """
    This represents the pipeline for training the neural network
    """
    if isinstance(model_parameters, dict):
        model_parameters: ModelParameters = ModelParameters.model_validate(model_parameters)

    dataloader_train = get_dataloader(
        df=df_train,
        cat_columns=categorical_columns,
        num_columns=numerical_columns,
        target_columns=target_columns,
        batch_size=model_parameters.batch_size,
    )

    dataloader_val = get_dataloader(
        df=df_val,
        cat_columns=categorical_columns,
        num_columns=numerical_columns,
        target_columns=target_columns,
        batch_size=model_parameters.batch_size,
    )

    model = TabularNet(
        cat_cardinalities=model_parameters.categorical_cardinalities,
        num_cardinalities=len(numerical_columns),
        hidden_dims=model_parameters.hidden_dims

    )
    if log:
        log.info(
            f"Training a {sum([param.numel() for param in model.parameters()])} parameters model."
        )
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=model_parameters.lr,
        weight_decay=1e-3
    )
    model, loss_train, loss_val = train(
        model=model,
        train_loader=dataloader_train,
        val_loader=dataloader_val,
        optimizer=optimizer,
        epochs=model_parameters.epochs,
        device=device
    )

    # Analysis of the results
    model.eval()
    logits = []
    y = []
    for x_cat, x_num, label in dataloader_train:
        x_cat = x_cat.to(device)
        x_num = x_num.to(device)
        logits.append(model(x_cat=x_cat, x_num=x_num))
        y.append(label)

    logits = torch.concat(logits)
    y = torch.concat(y)
    preds = (logits.sigmoid() > 0.5).cpu().detach()

    conf_matrix_train = confusion_matrix(y.cpu().detach().numpy(), preds, normalize="true")

    logits = []
    y = []
    for x_cat, x_num, label in dataloader_val:
        x_cat = x_cat.to(device)
        x_num = x_num.to(device)
        logits.append(model(x_cat=x_cat, x_num=x_num))
        y.append(label)

    logits = torch.concat(logits)
    y = torch.concat(y)
    preds = (logits.sigmoid() > 0.5).cpu().detach()
    conf_matrix_val = confusion_matrix(y.cpu().detach().numpy(), preds, normalize="true")

    plot_confusion_matrices(
        confusion_matrix_train=conf_matrix_train,
        confusion_matrix_val=conf_matrix_val,
        output_path=f"{output_path}/images/nn_confusion_matrix_train.png",
    )

    if log:
        metrics = compute_classification_metrics(
            logits=logits.to(device),
            targets=y.to(device)
        )
        log.info("Accuracy:  %.4f", metrics["accuracy"])
        log.info("Precision: %.4f", metrics["precision"])
        log.info("Recall:    %.4f", metrics["recall"])
        log.info("F1 score:  %.4f", metrics["f1_score"])

    if output_path is None:
        raise ValueError("The output path must be provided.")

    os.makedirs(os.path.join(output_path, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "models"), exist_ok=True)

    plt.plot(loss_train, label="Train Loss")
    plt.plot(loss_val, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("BCE loss")
    plt.title("Training Loss and Validation Loss")
    plt.legend()
    plt.savefig(os.path.join(output_path, "images/nn_loss.png"))
    plt.close()

    torch.save(
        model.state_dict(), str(os.path.join(output_path, "models/nn_state.pth"))
    )
    save_dir = os.path.join(output_path, "models")
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "model_parameters.json"), "w") as f:
        json.dump(model_parameters.model_dump(), f, indent=2)
