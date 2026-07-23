import pandas as pd
from torch.utils.data import DataLoader, Dataset

from training.TabularDataset import TabularDataset


def get_dataloader(
        df: pd.DataFrame,
        cat_columns: list[str],
        num_columns: list[str],
        target_columns: list[str],
        batch_size: int = 128
) -> DataLoader:
    """
    Transform a pandas dataframe into a DataLoader object.
    """
    # transforming the string into integer for one-hot encoding
    cat_columns = cat_columns or []
    num_columns = num_columns or []

    dataset: Dataset = TabularDataset(
        df=df,
        numerical_columns=num_columns,
        categorical_columns=cat_columns,
        target_columns=target_columns
    )

    dataloader: DataLoader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
    )
    return dataloader
