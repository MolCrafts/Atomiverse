import pytest

from benchmarks.periodic import mp1_stress


@pytest.mark.parametrize("mode, count", [("combined", 14), ("stress", 10), ("fd", 8)])
def test_read_measurement_requires_exact_component_count(tmp_path, mode, count):
    log = tmp_path / mode
    log.write_text("MP1 " + "0 " * count)
    with pytest.raises(ValueError, match="Incomplete"):
        mp1_stress.read_measurement(log, mode, 2)


@pytest.mark.parametrize("invalid", [{"converged": False}, {"engine": "Program PWSCF v.7.5 starts"},
                                     {"entropy_energy_ry": float("nan")}, {"forces_ry_bohr": []}])
def test_qe_reference_rejects_invalid_capture(invalid):
    pin = dict(case="synthetic", converged=True, engine="Program PWSCF v.7.6 starts",
               energy_ry=-2, entropy_energy_ry=0.01, forces_ry_bohr=[[0, 0, 0]],
               stress_voigt_ev_ang3=[0] * 6)
    with pytest.raises(ValueError, match="Invalid QE"):
        mp1_stress.qe_reference(pin | invalid, 1)


def test_compare_uses_signed_components_not_difference_of_absolute_errors():
    values = [9e-6, 0, 0] + [0.0015] * 6 + [9e-5] * 3
    assert mp1_stress.compare(values, "combined", 0, [0] * 6, [[0] * 3])["ok"]
    result = mp1_stress.compare(values, "combined", -9e-6, [-0.0015] * 6, [[-9e-5] * 3])
    assert not result["ok"]
    assert result["errors"]["energy"] == pytest.approx([1.8e-5])
    assert result["errors"]["stress"] == pytest.approx([0.003] * 6)
    assert result["errors"]["forces"] == pytest.approx([1.8e-4] * 3)
