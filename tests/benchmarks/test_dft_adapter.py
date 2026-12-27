import importlib

import pytest

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.dft import atv_adapter
from benchmarks.scf.hf import CapabilityUnavailable


def test_gaussian_cuda_ks_cannot_fall_back_before_importing_native_runtime(monkeypatch):
    item = next(item for item in RKS.rows if item.id == "rks.pbe.sto3g.energy")
    cuda = next(p for p in item.participants if p.backend == "cuda")
    assert not cuda.available and not cuda.required
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: pytest.fail(f"Unexpected import {name}"),
    )
    with pytest.raises(CapabilityUnavailable, match="not implemented"):
        atv_adapter(item, item.systems[0], cuda, 1)
