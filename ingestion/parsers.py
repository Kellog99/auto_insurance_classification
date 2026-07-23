import argparse
from pathlib import Path
from typing import Optional, Union, get_origin, get_args

from pydantic import BaseModel, Field, field_validator


class AnalysisOptions(BaseModel):
    random_state: int = Field(
        default=42,
        description="Random state for setting the seed to provide reproducibility."
    )
    training_data: Optional[str] = Field(
        default=None,
        description="Path to training CSV file."
    )
    test_data: Optional[str] = Field(
        default=None,
        description="Path to test CSV file."
    )
    out_path: str = Field(
        default="./out",
        description="Path for the output predictions CSV"
    )
    inspect: bool = Field(
        default=False,
        description="If true allows to examine the dataset."
    )
    plot_distribution: bool = Field(
        default=False,
        description="If true, plot the distribution of the training data."
    )

    # models' parameters
    n_estimators: int = Field(
        default=300,
        description="Number of trees in the forest."
    )
    hidden_dims: int = Field(
        default=512,
        description="Number of hidden units in the mlp model."
    )
    batch_size: int = Field(
        default=4096,
        description="Batch size for training."
    )
    num_epochs: int = Field(
        default=200,
        description="Number of epochs to train for.",
        ge=1,
    )
    lr: float = Field(
        default=1e-3,
        description="Learning rate to use.",
        gt=0,
    )

    @field_validator("out_path")
    def out_path_validator(cls, v):
        """
        Validate the output path. If it doesn't exist, create it.
        """
        out = Path(v).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        return str(out)


def _resolve_type(annotation):
    """
    Unwrap Optional[X] / X | None -> X. Falls back to str for anything
    else that isn't directly callable (e.g. unresolved / complex types).
    """
    origin = get_origin(annotation)
    if origin is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _resolve_type(args[0])
        # multiple non-None types in the union - just fall back to str
        return str
    if annotation in (str, int, float):
        return annotation
    return str


def get_argparser() -> AnalysisOptions:
    parser = argparse.ArgumentParser(description="End-to-end classification pipeline.")

    for name, field in AnalysisOptions.model_fields.items():
        arg_name = "--" + name
        kwargs = {"help": field.description}

        if field.annotation is bool:
            kwargs["action"] = "store_true" if field.default is False else "store_false"
        else:
            kwargs["type"] = _resolve_type(field.annotation)
            if field.is_required():
                kwargs["required"] = True
            else:
                kwargs["default"] = field.default

        parser.add_argument(arg_name, **kwargs)

    args = parser.parse_args()
    return AnalysisOptions(**vars(args))
