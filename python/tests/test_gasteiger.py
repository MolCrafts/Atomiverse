"""Public Gasteiger model graph and charge contracts."""

import atomiverse as atv
import molpy as mp
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp
from test_am1bcc_graph import _snapshot, _tetrahedron

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")


class TestGasteigerCharges:
    def test_assign_preserves_graph_and_returns_owned_atom_order(self):
        mol = _tetrahedron(6)
        before = _snapshot(mol)
        model = atv.semiempirical.GasteigerCharges(device="cpu")
        assert type(model) is atv.semiempirical.GasteigerCharges
        q = model.assign(mol)
        assert _snapshot(mol) == before
        assert q.dtype == np.float64 and q.flags.owndata
        assert q.shape == (5,) and q[2] < 0
        np.testing.assert_allclose(q[[0, 1, 3, 4]], -q[2] / 4, rtol=1e-14)
        mol.clear_atom_property("type")
        labelled = mp.ff.typifier.AtdTypifier(parameter_set="gaff").typify(mol)
        before = _snapshot(labelled)
        np.testing.assert_array_equal(model.assign(labelled), q)
        assert _snapshot(labelled) == before

    @pytest.mark.skipif(not hasattr(_cpp, "_CudaEvaluate"), reason="needs ATV_BUILD_CUDA")
    def test_assign_cuda_matches_cpu(self):
        for mol in (_tetrahedron(6), _tetrahedron(7, formal_charge=1)):
            before = _snapshot(mol)
            reference = atv.semiempirical.GasteigerCharges().assign(mol)
            q = atv.semiempirical.GasteigerCharges(device="cuda").assign(mol)
            assert _snapshot(mol) == before
            assert q.dtype == np.float64 and q.flags.owndata
            np.testing.assert_allclose(q, reference, atol=0, rtol=1e-9)
        with pytest.raises(ValueError, match="expected 0 e"):
            atv.semiempirical.GasteigerCharges(charge=0, device="cuda").assign(mol)
        with pytest.raises(ValueError, match="atom type"):
            atv.semiempirical.GasteigerCharges(device="cuda").assign(_tetrahedron(0))

    def test_assign_checks_molecular_charge_without_rescaling(self):
        mol = _tetrahedron(7, formal_charge=1)
        q = atv.semiempirical.GasteigerCharges().assign(mol)
        assert abs(q.sum() - 1) <= 1e-10
        with pytest.raises(ValueError, match="expected 0 e"):
            atv.semiempirical.GasteigerCharges(charge=0).assign(mol)

    def test_assign_rejects_missing_connectivity(self):
        mol = _tetrahedron(6)
        mol.del_bond(next(iter(mol.bonds)))
        with pytest.raises(ValueError, match="connected"):
            atv.semiempirical.GasteigerCharges().assign(mol)

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"])
    def test_assign_rejects_duplicate_bond(self, device):
        mol = _tetrahedron(6)
        mol.add_bond(mol.atoms[0], mol.atoms[2], bond_type=1, bond_number=1)
        with pytest.raises(ValueError, match="distinct"):
            atv.semiempirical.GasteigerCharges(device=device).assign(mol)

    def test_assign_rejects_dummy_site(self):
        with pytest.raises(ValueError, match="atom type"):
            atv.semiempirical.GasteigerCharges().assign(_tetrahedron(0))

    def test_assign_requires_graph(self):
        with pytest.raises(TypeError, match="Atomistic"):
            atv.semiempirical.GasteigerCharges().assign(_tetrahedron(6).to_frame())

    def test_constructor_rejects_unknown_device(self):
        with pytest.raises(ValueError, match="device"):
            atv.semiempirical.GasteigerCharges(device="unknown")

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"])
    def test_evaluate_writes_only_charges_and_retypes_each_frame(self, device):
        driver = atv.Evaluate(device=device).set_evaluator(atv.semiempirical.GasteigerCharges(device=device))
        for mol in (_tetrahedron(6), _tetrahedron(7, formal_charge=1)):
            frame = mol.to_frame()
            original = list(frame["atoms"]["type"])
            driver.run(frame)
            np.testing.assert_allclose(frame["atoms"]["charge"], atv.semiempirical.GasteigerCharges().assign(mol),
                                       atol=0, rtol=1e-9)
            assert list(frame["atoms"]["type"]) == original

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"])
    @pytest.mark.parametrize("site,reason", [(7, "expected 0 e"), (0, "atom type"), (6, "connected")])
    def test_evaluate_preserves_charge_column_on_failure(self, device, site, reason):
        mol = _tetrahedron(site, formal_charge=int(site == 7))
        if site == 6:
            mol.del_bond(next(iter(mol.bonds)))
        frame = mol.to_frame()
        before = list(frame["atoms"]["charge"])
        with pytest.raises(ValueError, match=reason):
            model = atv.semiempirical.GasteigerCharges(charge=0, device=device)
            atv.Evaluate(device=device).set_evaluator(model).run(frame)
        np.testing.assert_array_equal(frame["atoms"]["charge"], before)

    def test_evaluate_converts_charge_to_frame_units(self):
        mol = _tetrahedron(6)
        frame = mol.to_frame()
        frame.meta["units_style"] = "si"
        atv.Evaluate(units="metal").set_evaluator(atv.semiempirical.GasteigerCharges()).run(frame)
        np.testing.assert_allclose(frame["atoms"]["charge"],
                                   atv.semiempirical.GasteigerCharges().assign(mol) * 1.602176634e-19,
                                   atol=0, rtol=1e-9)
