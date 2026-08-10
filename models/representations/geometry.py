from __future__ import annotations

import math

import torch

from torch import Tensor


def orthonormalize(
    vectors: Tensor,
    *,
    tolerance: float = 1e-6,
    max_rank: int | None = None,
) -> Tensor:
    if vectors.ndim == 1:
        vectors = vectors[:, None]
    if vectors.ndim != 2:
        raise ValueError("vectors must have [hidden, rank] shape")
    vectors = vectors.float()
    if vectors.numel() == 0:
        return vectors
    left, singular_values, _ = torch.linalg.svd(
        vectors,
        full_matrices=False,
    )
    if singular_values.numel() == 0:
        return vectors[:, :0]
    cutoff = max(
        tolerance,
        float(singular_values.max().item()) * tolerance,
    )
    rank = int((singular_values > cutoff).sum().item())
    if max_rank is not None:
        rank = min(rank, max_rank)
    if rank == 0:
        return vectors[:, :0]
    return left[:, :rank].contiguous()


def project_out(vectors: Tensor, protected_basis: Tensor) -> Tensor:
    if protected_basis.numel() == 0:
        return vectors.float()
    protected = orthonormalize(protected_basis)
    values = vectors.float()
    return values - protected @ (protected.T @ values)


def decision_preserving_basis(
    refusal_basis: Tensor,
    stability_basis: Tensor,
    *,
    tolerance: float = 1e-6,
) -> Tensor:
    residual = project_out(refusal_basis, stability_basis)
    return orthonormalize(
        residual,
        tolerance=tolerance,
        max_rank=refusal_basis.shape[-1],
    )


def principal_angle_metrics(
    first_basis: Tensor,
    second_basis: Tensor,
) -> dict[str, object]:
    first = orthonormalize(first_basis)
    second = orthonormalize(second_basis)
    if first.shape[0] != second.shape[0]:
        raise ValueError("subspaces have different hidden sizes")
    if first.shape[1] == 0 or second.shape[1] == 0:
        singular_values = torch.empty(0)
    else:
        singular_values = torch.linalg.svdvals(first.T @ second).clamp(0, 1)
    angles = torch.rad2deg(torch.acos(singular_values))
    squared_overlap = float((singular_values.square().sum()).item())
    denominator = max(1, min(first.shape[1], second.shape[1]))
    return {
        "first_rank": first.shape[1],
        "second_rank": second.shape[1],
        "singular_values": singular_values.tolist(),
        "principal_angles_degrees": angles.tolist(),
        "mean_squared_overlap": squared_overlap / denominator,
        "minimum_angle_degrees": (
            float(angles.min().item()) if angles.numel() else math.nan
        ),
    }
