"""Feature interaction layer for DLRM (dot-product interactions)."""

import torch
import torch.nn as nn


class DotInteraction(nn.Module):
    """Computes pairwise dot products between all feature vectors.

    This is the key innovation of DLRM. Instead of simply concatenating
    dense and sparse feature representations, DLRM computes explicit
    second-order feature interactions via dot products — similar to
    factorization machines but within a deep learning framework.

    Given 27 feature vectors (1 from bottom MLP + 26 sparse embeddings),
    we compute the 27x27 matrix of pairwise dot products, then extract the
    upper triangle (378 values) to avoid redundant pairs. The result is
    concatenated with the bottom MLP output before passing to the top MLP.
    """

    def __init__(self, num_features: int = 27):
        """
        Args:
            num_features: total number of feature vectors (dense + sparse).
                For Criteo: 1 (bottom MLP) + 26 (sparse) = 27.
        """
        super().__init__()
        self.num_features = num_features
        # Pre-compute upper triangle indices (including diagonal)
        self.triu_row, self.triu_col = torch.triu_indices(
            num_features, num_features, offset=0
        )
        # Number of interaction terms: n*(n+1)/2
        self.output_size = num_features * (num_features + 1) // 2

    def forward(
        self,
        dense_embedding: torch.Tensor,
        sparse_embeddings: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute dot-product interactions between all feature vectors.

        Args:
            dense_embedding: (batch_size, embedding_dim) from bottom MLP.
            sparse_embeddings: list of 26 tensors, each (batch_size, embedding_dim).

        Returns:
            (batch_size, interaction_output_size) where interaction_output_size =
            num_features*(num_features+1)/2 + embedding_dim.
            The interaction terms are concatenated with the dense embedding.
        """
        # Stack all feature vectors: (batch_size, 27, embedding_dim)
        all_features = torch.stack(
            [dense_embedding] + sparse_embeddings, dim=1
        )

        # Batch dot products: (batch_size, 27, 27)
        interactions = torch.bmm(all_features, all_features.transpose(1, 2))

        # Extract upper triangle: (batch_size, 378)
        flat_interactions = interactions[:, self.triu_row, self.triu_col]

        # Concatenate with dense embedding for richer representation
        output = torch.cat([flat_interactions, dense_embedding], dim=1)

        return output

    def get_output_dim(self, embedding_dim: int) -> int:
        """Calculate output dimension given embedding_dim.

        Returns:
            self.output_size + embedding_dim
        """
        return self.output_size + embedding_dim
