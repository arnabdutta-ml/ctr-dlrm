"""MLP components for DLRM: Bottom MLP and Top MLP."""

import torch
import torch.nn as nn


def build_mlp(
    input_dim: int,
    layer_sizes: list[int],
    dropout: float = 0.0,
    use_batch_norm: bool = False,
    final_activation: str | None = None,
) -> nn.Sequential:
    """Build an MLP as an nn.Sequential of Linear + ReLU pairs.

    Args:
        input_dim: input feature dimension.
        layer_sizes: list of hidden layer sizes. The last element is the
            output dimension.
        dropout: dropout probability (applied after each ReLU except the last).
        use_batch_norm: whether to add BatchNorm1d before ReLU.
        final_activation: activation for the final layer. None means no
            activation, 'sigmoid' adds nn.Sigmoid(), 'relu' adds nn.ReLU().

    Returns:
        nn.Sequential module.
    """
    layers: list[nn.Module] = []
    prev_dim = input_dim

    for i, size in enumerate(layer_sizes):
        layers.append(nn.Linear(prev_dim, size))
        is_last = (i == len(layer_sizes) - 1)

        if is_last:
            if final_activation == "sigmoid":
                layers.append(nn.Sigmoid())
            elif final_activation == "relu":
                layers.append(nn.ReLU())
        else:
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))

        prev_dim = size

    return nn.Sequential(*layers)


class BottomMLP(nn.Module):
    """Transforms dense (numerical) features into the embedding space.

    The bottom MLP projects the 13 dense features into a vector of the same
    dimension as the sparse embeddings. This is necessary so that dense and
    sparse representations can interact via dot products in the interaction
    layer.

    Default architecture: 13 -> 256 -> 128 -> embedding_dim
    """

    def __init__(
        self,
        dense_dim: int = 13,
        layer_sizes: list[int] | None = None,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        """
        Args:
            dense_dim: number of dense input features (13 for Criteo).
            layer_sizes: hidden + output sizes. The last element MUST equal
                the embedding_dim so dot products with sparse embeddings work.
            dropout: dropout rate between hidden layers.
            use_batch_norm: add batch norm before activations.
        """
        super().__init__()
        if layer_sizes is None:
            layer_sizes = [256, 128, 64]

        self.mlp = build_mlp(
            input_dim=dense_dim,
            layer_sizes=layer_sizes,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            final_activation="relu",
        )
        self.output_dim = layer_sizes[-1]

    def forward(self, dense_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            dense_features: FloatTensor of shape (batch_size, dense_dim).

        Returns:
            FloatTensor of shape (batch_size, embedding_dim).
        """
        return self.mlp(dense_features)


class TopMLP(nn.Module):
    """Final prediction layers that produce P(click) from interaction features.

    Takes the concatenated interaction output (pairwise dot products between
    all feature vectors) and the dense embedding, then predicts click
    probability through a series of fully-connected layers.

    Default architecture: interaction_dim -> 512 -> 256 -> 1
    """

    def __init__(
        self,
        input_dim: int,
        layer_sizes: list[int] | None = None,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        """
        Args:
            input_dim: dimension of the interaction layer output.
            layer_sizes: hidden sizes + final output size (should end with 1).
            dropout: dropout rate between hidden layers.
            use_batch_norm: add batch norm before activations.
        """
        super().__init__()
        if layer_sizes is None:
            layer_sizes = [512, 256, 1]

        # No final activation here — we use BCEWithLogitsLoss which
        # applies sigmoid internally for numerical stability.
        self.mlp = build_mlp(
            input_dim=input_dim,
            layer_sizes=layer_sizes,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            final_activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: FloatTensor of shape (batch_size, input_dim).

        Returns:
            FloatTensor of shape (batch_size, 1) — raw logits (pre-sigmoid).
        """
        return self.mlp(x)
