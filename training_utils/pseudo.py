"""Utilities for mixing pseudo-labeled batches into supervised training."""

from collections.abc import Callable
from hashlib import sha256

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


class MixedBatchLoader:
    """Append a class-weighted batch from a pseudo-labeled dataset to each batch."""

    pin_memory = False

    def __init__(self, original_loader, pseudo, *, pseudo_batch_size=4, sampling_power=0.75):
        self.original_loader = original_loader
        self.sampler = original_loader.sampler
        targets = torch.as_tensor(pseudo.targets, dtype=torch.long, device="cpu")
        weights = torch.bincount(targets)[targets].double().pow(-sampling_power)
        self.pseudo_sampler = WeightedRandomSampler(
            weights,
            pseudo_batch_size * len(original_loader),
            generator=torch.Generator(),
        )
        self.pseudo_loader = DataLoader(
            pseudo,
            batch_size=pseudo_batch_size,
            sampler=self.pseudo_sampler,
            generator=torch.Generator(),
        )

    @property
    def pseudo_batch_size(self) -> int:
        return self.pseudo_loader.batch_size

    def __len__(self) -> int:
        return len(self.original_loader)

    def batches(self):
        # Derive the pseudo sampling seed without advancing the original generator.
        generator = getattr(self.sampler, "generator", None) or self.original_loader.generator
        state = generator.get_state() if generator is not None else torch.get_rng_state()
        pseudo_seed = int.from_bytes(sha256(state.numpy().tobytes()).digest()[:8], "little")
        self.pseudo_sampler.generator.manual_seed(pseudo_seed)
        return zip(self.original_loader, self.pseudo_loader)

    def __iter__(self):
        for (images, labels), (pseudo_images, pseudo_labels) in self.batches():
            yield torch.cat((images, pseudo_images)), torch.cat((labels, pseudo_labels))


def compute_pseudo_weighted_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    pseudo_loss_weight: float,
) -> torch.Tensor:
    """Compute labeled loss + pseudo_loss_weight * pseudo-labeled loss for a mixed batch."""
    pseudo_count = getattr(loader, "pseudo_batch_size", 0)
    if not isinstance(pseudo_count, int) or not 0 < pseudo_count < targets.shape[0]:
        raise ValueError(
            "Pseudo-label training needs pseudo_batch_size and both kinds of examples in each batch"
        )
    original_loss = loss_fn(logits[:-pseudo_count], targets[:-pseudo_count])
    pseudo_loss = loss_fn(logits[-pseudo_count:], targets[-pseudo_count:])
    return original_loss + pseudo_loss_weight * pseudo_loss
