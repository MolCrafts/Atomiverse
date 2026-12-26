"""Qualify public PW against the explicit grids in the periodic QE catalogue."""

import re
import tomllib

from benchmarks.periodic.bench_pw import SPEC
from benchmarks.periodic.cases import ROOT, _deck_fft_grid


def catalogue():
    data = tomllib.loads((ROOT / "benchmarks/roadmap.toml").read_text())
    (feature,) = (c for c in data["capabilities"] if c["id"] == "dft.pw.periodic")
    if len(feature["rows"]) != 7 or len(set(feature["rows"])) != 7:
        raise ValueError("Expected seven distinct periodic PW cases")
    for name in feature["rows"]:
        (row,) = (r for r in SPEC.rows if r.id == name)
        (system,) = row.systems
        yield row, system


def deck_settings(row, system):
    """Cross-check the archived QE namelist subset against the native row."""
    model = row.model
    path = ROOT / model["oracle_input"]
    deck = path.read_text()
    grid = _deck_fft_grid(deck, path)
    fields = dict(re.findall(r"([\w()]+)\s*=\s*'?([^',\s]+)", deck))
    bands = (model["expected_electrons"] + 1) // 2
    settings = dict(
        ecutwfc=model["cutoff_ry"],
        ecutrho=4 * model["cutoff_ry"],
        electron_maxstep=model["max_iter"],
        mixing_beta=model["mix_beta"],
        diago_thr_init=1e-12,
        conv_thr=1e-11 if system.id == "si2-rks" else 1e-12,
    )
    if model["fermi_dirac"]:
        bands += model["extra_bands"]
        settings.update(nbnd=bands, degauss=model["degauss_ry"], nspin=1 + system.spin)
        if fields["smearing"] != "fermi-dirac":
            raise ValueError("Expected Fermi-Dirac smearing")
    if system.spin:
        settings["starting_magnetization(1)"] = (
            system.spin / model["expected_electrons"]
        )
    for key, value in settings.items():
        if float(fields[key].replace("d", "e")) != value:
            raise ValueError(f"{path}: inconsistent {key}")
    if (
        grid != [int(fields[f"nr{i}s"]) for i in range(1, 4)]
        or fields["input_dft"].lower() != model["xc"].lower()
        or fields["occupations"] != ("smearing" if model["fermi_dirac"] else "fixed")
    ):
        raise ValueError(f"{path}: inconsistent grids, XC or occupations")
    return dict(fft_grid=grid, bands=bands, **settings)
