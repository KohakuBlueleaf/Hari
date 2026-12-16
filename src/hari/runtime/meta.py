"""Cached MPS metadata buffers and broadcast helpers for zero-recompile kernels."""


from functools import lru_cache

import torch


@lru_cache(maxsize=512)
def cached_int32_meta(*values: int) -> torch.Tensor:
    """Return a cached 1D ``int32`` MPS tensor holding runtime kernel metadata.

    Caching avoids the ~0.25–0.30 ms per-call H2D allocation/synchronization cost
    of constructing tiny parameter buffers on MPS.
    """
    return torch.tensor(values, device="mps", dtype=torch.int32)


@lru_cache(maxsize=512)
def cached_float32_meta(*values: float) -> torch.Tensor:
    """Return a cached 1D ``float32`` MPS tensor holding runtime float scalars."""
    return torch.tensor(values, device="mps", dtype=torch.float32)


def prep_adaln_modulation(
    t: torch.Tensor,
    x: torch.Tensor,
    n: int,
    d: int,
) -> tuple[torch.Tensor, int]:
    """Flatten an AdaLN scale/shift tensor to ``(R, D)`` distinct rows plus broadcast group.

    Matches ``comfy_kitchen.backends._modulation.adaln_prep_modulation`` so row ``r``
    reads modulation row ``r // group`` without materializing an ``expand()`` copy
    whenever the broadcast dims are inner to the kept leading dims.
    """
    if t.shape[-1] == d:
        lead_x = x.shape[:-1]
        lead_t = t.shape[:-1]
        pad = len(lead_x) - len(lead_t)
        if pad >= 0:
            lead_t = (1,) * pad + tuple(lead_t)
            groupable = True
            seen_broadcast = False
            for s_i, x_i in zip(lead_t, lead_x, strict=True):
                if s_i == x_i:
                    if x_i != 1 and seen_broadcast:
                        groupable = False
                        break
                elif s_i == 1:
                    if x_i != 1:
                        seen_broadcast = True
                else:
                    groupable = False
                    break

            if groupable:
                rows = t.numel() // d
                if rows > 0 and n % rows == 0:
                    flat = t.reshape(rows, d)
                    if not flat.is_contiguous():
                        flat = flat.contiguous()
                    return flat, n // rows

    flat = t.expand_as(x).reshape(n, d)
    return (flat if flat.is_contiguous() else flat.contiguous()), 1


__all__ = [
    "cached_int32_meta",
    "cached_float32_meta",
    "prep_adaln_modulation",
]
