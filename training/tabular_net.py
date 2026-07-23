import torch
import torch.nn as nn


class TabularNet(nn.Module):
    def __init__(
            self,
            cat_cardinalities: list[int],
            num_cardinalities: int,
            hidden_dims: int = 128,
            dropout: float = 0.2,
    ):
        """
        MLP for binary classification on tabular data.

        Parameters
        ----------
        cat_cardinalities : list[int]
            Number of unique values for each categorical feature.

        num_cardinalities : int
            Number of numerical features.

        hidden_dims : list[int]
            Hidden layer dimensions.

        dropout : float
            Dropout probability.
        """
        super().__init__()

        # Smaller embeddings for small-cardinality features
        embedding_dims = [
            min(7, round(card ** (1 / 4)))
            for card in cat_cardinalities
        ]
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, dim)
            for card, dim in zip(cat_cardinalities, embedding_dims)
        ])
        input_dim = num_cardinalities + sum(embedding_dims)
        self.mlp = nn.Sequential(*[
            nn.Linear(input_dim, hidden_dims),
            nn.BatchNorm1d(hidden_dims),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, 1),
        ])

    def forward(
            self,
            x_cat: torch.Tensor,
            x_num: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass of the model.

        :param x_cat: the categorical features to embed.
        :param x_num: the numerical features to embed.
        :return: the logit
        """
        x = x_num
        if len(self.embeddings) > 0:
            cat_embeds = [
                emb(x_cat[:, i])
                for i, emb in enumerate(self.embeddings)
            ]
            x = torch.cat(cat_embeds + [x_num], dim=1)

        logits = self.mlp(x)

        return logits.squeeze(1)
