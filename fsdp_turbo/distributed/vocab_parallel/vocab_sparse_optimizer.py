"""Compatibility import for the original VP optimizer location."""

from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

__all__ = ["VocabSparseAdam"]
