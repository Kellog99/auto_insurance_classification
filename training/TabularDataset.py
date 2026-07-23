from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    def __init__(
            self,
            df: pd.DataFrame,
            numerical_columns: list[str],
            categorical_columns: list[str],
            target_columns: list[str]
    ):
        super().__init__()

        self.X_num = torch.tensor(df[numerical_columns].values, dtype=torch.float32)
        self.X_cat = torch.tensor(df[categorical_columns].values, dtype=torch.long)
        self.y = torch.tensor(df[target_columns].values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X_cat[idx], self.X_num[idx], self.y[idx]
