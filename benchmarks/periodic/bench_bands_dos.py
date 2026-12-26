"""Si path and mesh against QE 7.6. See regressions/pw/bands-dos/REFERENCE.md."""

from math import exp, pi, sqrt

import numpy as np

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System
from benchmarks.periodic.adapters import _binary, _run
from benchmarks.periodic.cases import ROOT
from tools.qe_oracle.pin_bands_dos import capture

# Frozen from independent convergence controls, in Ry.
LIMITS = {
    "fixed": (1.0973343719501818e-7, 0),
    "fd": (3.4311587878956107e-7, 2.355300325577331e-7),
    "spin-fixed": (9.038215883751369e-8, 0),
    "spin-fd": (3.414472555499798e-7, 1.9777817558387758e-7),
    "spin-m2": (3.3326849543637127e-7, 0),
}
RY_EV = 13.605693
UPF = ROOT / "tests/data/pw/Si_lda_nc.upf"
INPUTS = ROOT / "tools/qe_oracle/inputs/bands-dos"


def edges(case, values):
    # Occupied and empty edges over the multiplicity seed, including both spins.
    counts = [5, 3] if case == "spin-m2" else [4] * values.shape[1]
    v = np.maximum.reduce([values[:, s, b - 1] for s, b in enumerate(counts)])
    c = np.minimum.reduce([values[:, s, b] for s, b in enumerate(counts)])
    return [c.min() - v.max(), v.max(), c.min()], c - v


def qe_observables(case, records):
    spins = 2 if case.startswith("spin") else 1
    fd = case.endswith("fd")
    obs = {}
    for stage, nk in (("bands", 16), ("nscf", 64)):
        rows = records[stage]["states"]
        if len(rows) != nk or any(
            abs(r["weight"] - 2 / spins / nk) > 1e-14 for r in rows
        ):
            raise ValueError(f"{stage}: unexpected QE k-point weights")
        # QE XML k vectors are Cartesian, in units of 2π / |a1|.
        points = np.loadtxt(INPUTS / f"{stage}.k", skiprows=1)[:, :3]
        reciprocal = (np.ones((3, 3)) - 2 * np.eye(3)) / sqrt(2)
        if not np.allclose(
            [r["k"] for r in rows], points @ reciprocal, atol=1e-13, rtol=0
        ):
            raise ValueError(f"{stage}: unexpected k-point order")
        spectrum = 2 * np.array([r["eigenvalues_ha"] for r in rows]).reshape(
            nk, spins, 8
        )
        obs[stage] = spectrum.tolist()
        extrema, local = edges(case, spectrum)
        obs[stage + "_edges"] = extrema
        obs[stage + "_local"] = local.tolist()
        if stage == "bands":
            obs["gamma_x"] = (
                spectrum[3, 0, 5 if case == "spin-m2" else 4]
                - spectrum[0, 0, 4 if case == "spin-m2" else 3]
            )
    obs["dos_edges"] = extrema
    occ = np.array([r["occupations"] for r in rows]).reshape(64, spins, 8)
    if not np.isfinite(occ).all() or abs(occ.sum() * 2 / spins / 64 - 8) > 1e-7:
        raise ValueError("Expected eight electrons on QE mesh")
    if fd:
        obs["mu"] = [2 * float(records[key]["fermi_ha"]) for key in ("scf", "nscf")]
        if not np.any((occ > 0.1) & (occ < 0.9)):
            raise ValueError("Expected eight electrons and fractional occupations")
        obs["occupations"] = occ.tolist()
    else:
        counts = [5, 3] if case == "spin-m2" else [4] * spins
        if any(
            not np.all(occ[:, s] == (np.arange(8) < b)) for s, b in enumerate(counts)
        ):
            raise ValueError("Incorrect fixed spin filling")
    columns = np.array(
        [line.split() for line in records["dos"]["columns"][1:]], dtype=float
    )
    energy = columns[:, 0] / RY_EV
    channels = columns[:, 1:-1] * RY_EV
    total = channels.sum(axis=1)
    cut = obs["mu"][1] if fd else extrema[1]
    # Linear interpolation of the partial final interval, independently of QE's rectangle sum.
    x = np.append(energy[energy < cut], cut)
    y = np.append(total[energy < cut], np.interp(cut, energy, total))
    obs["integral"] = float(np.dot(np.diff(x), (y[:-1] + y[1:]) / 2))
    obs["energy"] = energy.tolist()
    obs["dos"] = channels.tolist()
    return obs


def cpu_observables(case, output):
    spins = 2 if case.startswith("spin") else 1
    fields = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        key, *values = line.split()
        if key in ("bands", "nscf", "dos", "state", "bin"):
            fields.setdefault(key, []).append(list(map(float, values)))
    obs = {}
    for key, start, end in (("bands", 0, 16), ("nscf", 16, 80)):
        states = np.array(fields["state"][start * spins : end * spins]).reshape(
            end - start, spins, -1
        )
        spectrum = states[:, :, :8]
        if not np.all(np.diff(spectrum, axis=2) >= 0):
            raise ValueError("Unsorted spectrum")
        obs[key] = spectrum.tolist()
        obs[key + "_edges"] = fields[key][0][:3]
        obs[key + "_local"] = edges(case, spectrum)[1].tolist()
        if key == "bands":
            b = 5 if case == "spin-m2" else 4
            obs["gamma_x"] = spectrum[3, 0, b] - spectrum[0, 0, b - 1]
    if case.endswith("fd"):
        occ = states[:, :, 8:]
        if not np.isfinite(occ).all() or abs(occ.sum() * 2 / spins / 64 - 8) > 1e-7:
            raise ValueError("Incorrect mesh electron count")
        obs["occupations"] = occ.tolist()
        obs["mu"] = [fields["bands"][0][3], fields["dos"][0][3]]
    obs["dos_edges"] = fields["dos"][0][:3]
    obs["integral"] = fields["dos"][0][4]
    bins = np.array(fields["bin"])
    if spins == 2 and not np.array_equal(bins[:, 1], bins[:, 2] + bins[:, 3]):
        raise ValueError("Inconsistent total spin DOS")
    obs["energy"] = bins[:, 0].tolist()
    obs["dos"] = bins[:, -spins:].tolist()
    return obs


def adapter(row, system, participant, threads):
    case = system.id
    oracle = participant.role == "oracle"
    binary = _binary("ATV_BENCH_BANDS_DOS", "spectrum") if not oracle else None

    def run():
        if oracle:
            records = capture(INPUTS, UPF, case, "1d-12")
            obs = qe_observables(case, records)
            metadata = {"program": records["scf"]["program"]}
        else:
            obs = cpu_observables(case, _run(binary, cwd=ROOT, args=(case, "1e-8")))
            metadata = {"binary_sha256": file_hash(binary)}
        return {"observables": obs, "metadata": metadata}

    return run


def row(case, de, dm):
    explanation = "QE convergence controls and printed DOS precision, regressions/pw/bands-dos/REFERENCE.md"
    # Max Gaussian slope times the total spectral weight of eight doubly occupied bands.
    slope = 16 * exp(-0.5) / (sqrt(2 * pi) * 0.05**2)
    checks = [
        Check(observable=name, unit="Ry", atol=limit, justification=explanation)
        for name, limit in (
            ("bands", de),
            ("nscf", de),
            ("energy", 1e-14),
            ("bands_edges", 2 * de),
            ("nscf_edges", 2 * de),
            ("dos_edges", 2 * de),
            ("bands_local", 2 * de),
            ("nscf_local", 2 * de),
            ("gamma_x", 2 * de),
        )
    ]
    checks += [
        Check(
            observable="dos",
            unit="states/Ry",
            atol=slope * de,
            rtol=0.0005,
            justification=explanation,
        ),
        Check(
            observable="integral",
            unit="electron",
            atol=0.006 + 3 * slope * de,
            justification=explanation,
        ),
    ]
    if dm:
        checks += [
            Check(observable="mu", unit="Ry", atol=dm, justification=explanation),
            Check(
                observable="occupations",
                unit="fraction",
                atol=(de + dm) / 0.08,
                justification=explanation,
            ),
        ]
    pos = [2.715 * x for x in (0.62, 0.53, 0.45)] if case == "spin-m2" else [1.3575] * 3
    return Row(
        id=f"pw.si2.{case}.bands-dos",
        capability="dft.pw.bands-dos",
        task="bands_dos",
        label=f"Si2 LSDA {case} path and DOS",
        model={
            "xc": "SLA+VWN",
            "ecut_ry": 15,
            "fft_grid": [32] * 3,
            "upf_sha256": file_hash(UPF),
            "comparison_class": "numerical_only",
            "oracle_version": "7.6",
        },
        systems=[
            System(
                id=case,
                label=f"Si2 {case}",
                atomic_numbers=[14, 14],
                positions_angstrom=[[0, 0, 0], pos],
                spin=2 if case == "spin-m2" else 0,
            )
        ],
        reference="qe.cpu",
        checks=checks,
        participants=[
            Participant(
                id=ident,
                engine=engine,
                backend="cpu",
                role=role,
                required=True,
                entrypoint="benchmarks.periodic.bench_bands_dos:adapter",
            )
            for ident, engine, role in (
                ("atv.cpu", "atomiverse", "atv"),
                ("qe.cpu", "qe", "oracle"),
            )
        ],
    )


SPEC = Method(
    id="pw-bands-dos", rows=[row(case, *limits) for case, limits in LIMITS.items()]
)
