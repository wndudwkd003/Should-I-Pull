from __future__ import annotations

from collections import Counter

import torch

from models.activations import ActivationArtifact
from models.representations.artifact import SubspaceArtifact
from models.representations.geometry import orthonormalize


def estimate_subspace(
    artifact: ActivationArtifact,
    *,
    positive_label: str,
    negative_label: str,
    method: str = "difference_in_means",
    rank: int = 1,
) -> SubspaceArtifact:
    artifact.validate()
    if rank < 1:
        raise ValueError("rank must be at least 1")
    labels = artifact.labels
    positive_mask = torch.tensor(
        [label == positive_label for label in labels],
        dtype=torch.bool,
    )
    negative_mask = torch.tensor(
        [label == negative_label for label in labels],
        dtype=torch.bool,
    )
    if not bool(positive_mask.any()) or not bool(negative_mask.any()):
        counts = Counter(labels)
        raise ValueError(
            f"Both labels need examples; label counts={dict(counts)}"
        )

    bases = {}
    spectra: dict[int, list[float]] = {}
    for layer, values in artifact.activations.items():
        values = values.float()
        positive = values[positive_mask]
        negative = values[negative_mask]
        mean_difference = positive.mean(dim=0) - negative.mean(dim=0)
        if method == "difference_in_means":
            candidates = mean_difference[:, None]
            singular_values = torch.linalg.vector_norm(
                mean_difference
            )[None]
        elif method == "contrast_svd":
            positive_contrasts = positive - negative.mean(dim=0)
            negative_contrasts = positive.mean(dim=0) - negative
            contrasts = torch.cat(
                (positive_contrasts, negative_contrasts),
                dim=0,
            )
            _, singular_values, right = torch.linalg.svd(
                contrasts,
                full_matrices=False,
            )
            candidates = right[:rank].T
            if float(candidates[:, 0] @ mean_difference) < 0:
                candidates[:, 0].neg_()
        else:
            raise ValueError(
                "method must be difference_in_means or contrast_svd"
            )
        basis = orthonormalize(candidates, max_rank=rank)
        if basis.shape[1] == 0:
            raise ValueError(
                f"Layer {layer} has no non-zero class contrast"
            )
        bases[layer] = basis
        spectra[layer] = singular_values[: basis.shape[1]].tolist()

    return SubspaceArtifact(
        bases=bases,
        method=method,
        positive_label=positive_label,
        negative_label=negative_label,
        metadata={
            "requested_rank": rank,
            "positive_examples": int(positive_mask.sum().item()),
            "negative_examples": int(negative_mask.sum().item()),
            "spectra": spectra,
            "activation_manifest": artifact.manifest,
        },
    )
