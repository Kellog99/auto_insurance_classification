import json
import os
from pathlib import Path

import joblib
import torch
from sklearn.pipeline import Pipeline

from training.nn_training_pipeline import ModelParameters
from training.tabular_net import TabularNet


def load_pipeline(model_path: str | Path) -> Pipeline:
    if os.path.exists(model_path):
        pipeline = joblib.load(model_path)
    else:
        raise FileNotFoundError(f"Model {model_path} not found")
    return pipeline


def load_tabularNet(
        num_card: int,
        model_path: str | Path,
        params_path: str | Path,
        device: torch.device = torch.device("cpu")
) -> TabularNet:
    """
    Load tabular model from the device
    :param num_card: int
    :param model_path:
    :param params_path:
    :param device:
    :return:
    """
    # making the path to actual path
    params_path = params_path if isinstance(params_path, Path) else Path(params_path)
    model_path = model_path if isinstance(model_path, Path) else Path(model_path)

    if params_path.exists():
        with open(params_path, "rb") as f:
            params = json.load(f)
        model_parameters: ModelParameters = ModelParameters.model_validate(params)
    else:
        raise FileNotFoundError(f"Model's parameters have not been founded, in  {params_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model have not been founded, in  {model_path}")
    model = TabularNet(
        cat_cardinalities=model_parameters.categorical_cardinalities,
        num_cardinalities=num_card,
        hidden_dims=model_parameters.hidden_dims
    )

    state_dict = torch.load(model_path)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
