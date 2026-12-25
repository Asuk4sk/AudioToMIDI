"""Small compatibility helpers shared by Milestone 3 transcriber plugins."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_TORCH_LOAD_LOCK = threading.RLock()


@contextmanager
def torch_load_weights_only_false() -> Iterator[None]:
    """Temporarily default ``torch.load(..., weights_only=False)`` for legacy checkpoints.

    PyTorch 2.6+ changed ``torch.load``'s default to ``weights_only=True``, which breaks
    upstream trusted checkpoint loaders (e.g., ADTOF-pytorch and torchfcpe) that omit the
    explicit flag. Serialized with a module-level lock so concurrent callers
    (``gpu_concurrency > 1``) can never interleave and leak the monkey-patch.
    """
    try:
        import torch
    except ImportError:
        yield
        return

    with _TORCH_LOAD_LOCK:
        original_load = torch.load

        def _compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = _compat_load  # type: ignore[assignment]
        try:
            yield
        finally:
            torch.load = original_load  # type: ignore[assignment]
