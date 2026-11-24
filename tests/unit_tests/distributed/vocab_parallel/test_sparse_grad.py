"""CPU checks for microbatch row accumulation without a distributed runtime."""

import pytest
import torch

from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import VocabRowGrad


@pytest.mark.parametrize("device_merge,device_sort", [(True, False), (False, False), (False, True)])
def test_microbatch_merge_and_clip(device_merge: bool, device_sort: bool) -> None:
    """Preserve repeated rows, cached clipping and subsequent accumulation."""
    ledger = VocabRowGrad(torch.Size((7, 2)), None, device_merge, False, device_sort=device_sort)
    ledger.add(torch.tensor([4, 1, 4]), torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    ledger.add(torch.tensor([1, 6]), torch.tensor([[7.0, 8.0], [9.0, 10.0]]))
    if device_merge:
        assert not ledger._parts
    expected = torch.zeros(7, 2)
    expected[1], expected[4], expected[6] = (
        torch.tensor([10.0, 12.0]),
        torch.tensor([6.0, 8.0]),
        torch.tensor([9.0, 10.0]),
    )
    gradient = ledger.pending()
    torch.testing.assert_close(gradient.to_dense(), expected)
    gradient.values().mul_(0.5)
    torch.testing.assert_close(ledger.pending().to_dense(), expected * 0.5)
    ledger.add(torch.tensor([4]), torch.ones(1, 2))
    expected *= 0.5
    expected[4] += 1
    torch.testing.assert_close(ledger.pending().to_dense(), expected)
    ledger.clear()
    assert ledger.pending() is None
    ledger.add(torch.empty(0, dtype=torch.long), torch.empty(0, 2))
    assert ledger.pending()._nnz() == 0
