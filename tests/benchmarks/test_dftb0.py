"""DFTB0 catalogue, pin format and component gates."""

import tomllib

import numpy as np
import pytest

from benchmarks.__main__ import ROOT, catalog_check, methods
from benchmarks.framework.comparison import compare_values
from benchmarks.semiempirical.bench_dftb0 import SPEC, check_net_force
from tools.tb_oracle.dftb0 import checked_release, transcript

PIN = """|  DFTB+ release 26.1
Electronic solver: Relatively robust
Non-SCC calculation
Total energy: -1.0 H -27.2 eV
Atomic gross charges (e)
Atom Charge
1 0.5
2 -0.5
Total Forces
1 0 0 -0.0
2 0 0 0"""


def test_catalog_maps_each_observable():
    specs = methods()
    assert [m for m in specs if m.id == "dftb0"] == [SPEC]
    # The unsplit catalogue lacks mappings for unrelated plane-wave rows.
    legacy = ROOT / "benchmarks/roadmap.toml"
    catalog = (
        tomllib.loads(legacy.read_text()) if legacy.exists() else catalog_check(specs)
    )
    mappings = {c["id"]: c["rows"] for c in catalog["capabilities"]}
    for row in SPEC.rows:
        assert mappings[row.capability] == [row.id]
        assert [key for key, ids in mappings.items() if row.id in ids] == [
            row.capability
        ]
    assert {row.capability: row.checks[0].observable for row in SPEC.rows} == {
        f"dftb0-{key}": key for key in ("energy", "charges", "forces")
    }
    assert all(len(row.systems) == 5 for row in SPEC.rows)


def test_checked_release_requires_one_pinned_library_marker():
    marker = b"\x00release 26.1 (conda build nompi 101)\x00"
    assert checked_release(marker) == "DFTB+ 26.1"
    for invalid in (b"", marker * 2, b"release 26.10 ", b"release 26.1.1 "):
        with pytest.raises(ValueError):
            checked_release(invalid)


def test_transcript_keeps_hartree_and_signed_zeros():
    pin = transcript(PIN, 2)
    assert pin["energy"] == -1
    assert pin["charges"] == [0.5, -0.5]
    assert np.signbit(pin["forces"][0][2])


@pytest.mark.parametrize(
    "old,new",
    [
        ("26.1", "24.1"),
        ("Relatively robust", "QR"),
        ("Non-SCC", "SCC"),
        ("Total Forces", ""),
        ("2 0 0 0", "2 0 0"),
        ("1 0.5", "2 0.5"),
        ("-0.5", "nan"),
        ("Total energy:", "Total energy:\nTotal energy:"),
        ("2 0 0 0", "2 0 0 0\n3 0 0 0"),
    ],
)
def test_transcript_rejects_invalid_pin(old, new):
    with pytest.raises(ValueError):
        transcript(PIN.replace(old, new), 2)


def test_component_and_net_force_gates():
    checks = {row.checks[0].observable: row.checks[0] for row in SPEC.rows}
    pin = transcript(PIN, 2)
    q, f = checks["charges"], checks["forces"]
    assert not compare_values(pin["charges"][::-1], pin["charges"], q.atol, q.rtol)[
        "pass"
    ]
    forces = np.asarray(pin["forces"])
    forces[0, 2] = 2e-5
    assert not compare_values(forces, pin["forces"], f.atol, f.rtol)["pass"]
    forces[0, 2] = 2e-8
    assert compare_values(forces, pin["forces"], f.atol, f.rtol)["pass"]
    with pytest.raises(ValueError, match="net force"):
        check_net_force(forces)
