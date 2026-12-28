"""PBE-family rows using the original periodic oracle decks and gates."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

ROOT = Path(__file__).resolve().parents[2]
QE_LOCAL_XC = {"PZ81": "PZ", "LSDA": "SLA+VWN+NOGX+NOGC"}
PBE_VARIANTS = ("PBEsol", "RevPBE", "RPBE")
ATOMIC_NUMBERS = {"H": 1, "O": 8, "Al": 13, "Si": 14}

# PW rows beyond the PBE-family archive: deck, pseudopotential directory and
# control overrides live here instead of as fixture-id branches below.
#   deck          archived QE input, relative to ROOT
#   asset_dir     directory of the deck's UPF files, relative to ROOT
#   controls      overrides of the shared PW controls
#   deck_fft_grid run Atomiverse on the deck's nr1/nr2/nr3 (PW.fft_grid)
PW_FIXTURE_DATA = {
    "si2-rks-blyp": {
        "asset_dir": "regressions/pw/pbe-family/qe-inputs/si2-rks-pbe",
        "deck_fft_grid": True,
    },
    "h3-uks-blyp": {
        "asset_dir": "regressions/pw/pbe-family/qe-inputs/h3-uks-pbe",
        "deck_fft_grid": True,
    },
    "al2-rks-local": {
        "asset_dir": "tests/data/pw",
        "controls": {"cutoff_ry": 16.0, "tol": 1e-12, "expected_electrons": 6, "extra_bands": 5, "mix_beta": 0.35},
        "deck_fft_grid": True,
    },
    "h3-uks-local": {
        "asset_dir": "regressions/pw/pbe-family/qe-inputs/h3-uks-pbe",
        "deck_fft_grid": True,
    },
    "h2-empty": {
        "asset_dir": "regressions/pw/pbe-family/qe-inputs/h3-uks-pbe",
        "controls": {"expected_electrons": 2, "fermi_dirac": False, "extra_bands": 0},
        "deck_fft_grid": True,
    },
    "nc-upf-kb-force": {
        "deck": "regressions/pw/nc-upf-kb-force/input.in",
        "asset_dir": "tests/data/pw",
        "controls": {"cutoff_ry": 48.0, "tol": 1e-8},
        "deck_fft_grid": True,
    },
}


def _deck_fft_grid(deck: str, path: Path) -> list[int]:
    """The explicit QE dense grid (nr1, nr2, nr3) of a deck."""
    grid = []
    for axis in (1, 2, 3):
        match = re.search(rf"\bnr{axis}\s*=\s*(\d+)", deck)
        if match is None:
            raise ValueError(f"{path}: deck does not set nr{axis}")
        grid.append(int(match[1]))
    return grid


def _fixture(
    method: str, fixture_id: str, path: Path, spin: int
) -> tuple[System, dict]:
    """Read the geometry cards from these specific, archived input dialects."""
    deck = path.read_text()
    isolated = fixture_id == "gpw-mt-product-boundary"
    grid_controls = {}
    scale = 1.0 if method == "pw" or isolated else BOHR_IN_ANGSTROM
    if method == "pw":
        data = PW_FIXTURE_DATA.get(path.parent.name, PW_FIXTURE_DATA.get(fixture_id, {}))
        grid_controls["fft_grid"] = (
            _deck_fft_grid(deck, path) if data.get("deck_fft_grid") else [0, 0, 0]
        )
        cell_text, geometry = deck.split("CELL_PARAMETERS angstrom\n")[1].split(
            "ATOMIC_POSITIONS angstrom\n"
        )
        atoms_text = geometry.split("K_POINTS gamma")[0]
        cell = [[float(x) for x in line.split()] for line in cell_text.splitlines()]
        species_text = deck.split("ATOMIC_SPECIES\n")[1].split(
            "CELL_PARAMETERS angstrom\n"
        )[0]
        species = [line.split() for line in species_text.splitlines() if line.strip()]
        masses = {symbol: float(mass) for symbol, mass, _ in species}
        potentials = []
        assets = []
        for symbol, _, name in species:
            z = ATOMIC_NUMBERS[symbol]
            asset = path.with_name(name)
            if "asset_dir" in data:
                asset = ROOT / data["asset_dir"] / name
            if fixture_id == "h2o-rks-skew":
                asset = (
                    ROOT / "tests/data/pw" / name
                    if symbol == "O"
                    else ROOT
                    / "regressions/pw/pbe-family/qe-inputs/h3-uks-pbesol"
                    / name
                )
            relative = str(asset.relative_to(ROOT))
            assets.append(relative)
            if asset.suffix.lower() == ".upf":
                potentials.append((z, "upf", relative))
            else:
                _, family, functional, charge = asset.stem.split("_")
                potentials.append((z, "gth", f"{family}-{functional}-{charge}"))
    else:
        if isolated:
            if "PSOLVER MT" not in deck or deck.count("PERIODIC NONE") != 2:
                raise ValueError(f"{path}: expected isolated MT electrostatics and cell")
            atoms_text = deck.split("&COORD")[1].split("&END COORD")[0]
            abc = re.search(r"^\s*ABC ([0-9. ]+)$", deck, re.MULTILINE)
        else:
            atoms_text = deck.split("UNIT bohr\n")[1].split("&END COORD")[0]
            abc = re.search(r"^\s*ABC \[bohr\] (.+)$", deck, re.MULTILINE)
        if abc is None:
            raise ValueError(f"{path}: expected archived orthorhombic CP2K cell")
        cell = [
            [float(length) * scale if i == j else 0.0 for j in range(3)]
            for i, length in enumerate(abc[1].split())
        ]
        assets = []
        masses = {"H": 1.008, "O": 15.999, "Si": 28.0855}
        potentials = []
        mgrid = deck.partition("&MGRID\n")[2].partition("&END MGRID")[0]
        grid = {}
        for line in mgrid.splitlines():
            if line.strip():
                key, *values = line.split()
                grid[key] = " ".join(values)
        cutoff = float(grid.get("CUTOFF", "280"))
        ngrids = int(grid.get("NGRIDS", "4"))
        commensurate = grid.get("COMMENSURATE", "F").upper() in {"", "T", "TRUE", ".TRUE."}
        subgrid_cutoffs = []
        if grid.get("MULTIGRID_SET", "F").upper() in {"", "T", "TRUE", ".TRUE."}:
            if commensurate:
                raise ValueError(f"{path}: CP2K forbids manual cutoffs with COMMENSURATE")
            cutoffs = [float(x) for x in grid["MULTIGRID_CUTOFF"].split()]
            if len(cutoffs) != ngrids or not cutoffs or any(
                not math.isfinite(c) or c <= 0 for c in cutoffs
            ) or any(b >= a for a, b in zip(cutoffs, cutoffs[1:])):
                raise ValueError(f"{path}: invalid manual MGRID cutoff list")
            # CP2K chooses the smallest listed cutoff >= CUTOFF, clamped
            # to the finest level. These GPW decks use that finest density grid.
            if len(cutoffs) > 1 and cutoff <= cutoffs[1]:
                raise ValueError(f"{path}: GPW fixture requires the finest density grid")
            cutoff, *subgrid_cutoffs = cutoffs
        grid_controls = {
            "cutoff_ry": cutoff,
            "subgrid_cutoffs_ry": subgrid_cutoffs,
            "commensurate": commensurate,
            "default_grid_controls": [
                key for key in ("CUTOFF", "NGRIDS", "REL_CUTOFF", "PROGRESSION_FACTOR")
                if key not in grid
            ],
            "ngrids": ngrids,
            "progression_factor": float(grid.get("PROGRESSION_FACTOR", "3")),
            "rel_cutoff": float(grid.get("REL_CUTOFF", "40")),
        }
        mesh = re.search(r"^\s*SCHEME MONKHORST-PACK (\d+) (\d+) (\d+)$", deck, re.MULTILINE)
        grid_controls["k_mesh"] = [int(n) for n in mesh.groups()] if mesh else [1, 1, 1]
        centered = re.search(r"^[ \t]*GAMMA_CENTERED\b([^\n]*)$", deck, re.MULTILINE)
        grid_controls["k_gamma_centered"] = bool(
            centered and centered[1].strip().upper() in {"", "T", "TRUE", ".TRUE."}
        )
        if re.search(r"^\s*SCHEME GENERAL\s*$", deck, re.MULTILINE):
            points = [
                list(map(float, item.split()))
                for item in re.findall(r"^[ \t]*KPOINT[ \t]+([^\n]+)$", deck, re.MULTILINE)
            ]
            if not points or any(len(point) != 4 for point in points):
                raise ValueError(f"{path}: expected GENERAL points with three coordinates and a weight")
            grid_controls["explicit_kpoints"] = points
        if fixture_id in {"h3-uks-full-four-kpoints", "h3-uks-inversion-kpoints"}:
            # CP2K 2026.2 BRILLOUIN table: weight and three fractional coordinates.
            folded = fixture_id == "h3-uks-inversion-kpoints"
            grid_controls["inversion_only"] = folded
            quadrature = [[0.5 if folded else 0.25, 0, 0, -0.25], [0.25, 0, 0, 0]]
            if not folded:
                quadrature.append([0.25, 0, 0, 0.25])
            grid_controls["reference_quadrature"] = [*quadrature, [0.25, 0, 0, 0.5]]
        grid_controls["stress_kind"] = None if isolated else re.search(
            r"^\s*STRESS_TENSOR (ANALYTICAL|NUMERICAL)$", deck, re.MULTILINE
        )[1].title()
        grid_controls["basis_set_file"] = Path(re.search(
            r"^\s*BASIS_SET_FILE_NAME\s+(\S+)", deck, re.MULTILINE
        )[1]).name
    atoms = [line.split() for line in atoms_text.splitlines() if line.strip()]
    if len(cell) != 3 or any(len(vector) != 3 for vector in cell):
        raise ValueError(f"{path}: expected three lattice vectors")
    system = System(
        id=fixture_id,
        label={
            "al2-rks-local": "Displaced Al₂ RKS Γ, skew",
            "h3-uks-local": "Magnetic H₃ UKS Γ, skew",
            "h2-empty": "Fully polarized H₂ UKS Γ, skew",
            "si2-rks": "Si₂ RKS Γ",
            "si32-rks": "Displaced diamond Si₃₂ RKS Γ",
            "si16-rks": "Displaced diamond Si₁₆ RKS Γ",
            "nc-upf-kb-force": "Displaced Si₂ RKS Γ, NC-UPF KB forces",
            "h2o-rks-skew": "H₂O RKS Γ, skew",
            "h3-uks-skew": "H₃ UKS Γ, skew",
            "water": "Periodic water octamer, displaced oxygen across a cell face",
            "gpw-mt-product-boundary": f"Isolated MT water / {path.stem}",
            "h2-rks-ortho": "H₂ RKS Γ",
            "h2-rks-boundary": "H₂ RKS Γ across a periodic boundary",
            "h2-rks-moved": "H₂ RKS Γ after an atomic displacement",
            "h2-rks-commensurate-multigrid": "H₂ RKS Γ, commensurate multigrid",
            "h2-rks-multigrid": "H₂ RKS Γ, multigrid",
            "h3-uks-ortho": "H₃ UKS Γ",
            "h3-uks-weighted-kpoints": "H₃ UKS, two explicit k points",
            "h3-uks-full-four-kpoints": "H₃ UKS, full Γ-centered four-point mesh",
            "h3-uks-inversion-kpoints": "H₃ UKS, inversion-reduced Γ-centered four-point mesh",
            "h3-uks-centered-kpoints": "H₃ UKS, Γ-centered two-point mesh",
            "h3-uks-kpoints": "H₃ UKS, two k points",
            "h3-uks-kpoints-multigrid": "H₃ UKS, two k points and three grid levels",
            "si4-rks-centered-kpoints": "Displaced diamond Si₄ RKS, Γ-centered two-point mesh",
            "si4-rks-kpoints": "Displaced diamond Si₄ RKS, two k points",
            "si4-rks-kpoints-multigrid": "Displaced diamond Si₄ RKS, two k points and three grid levels",
        }[fixture_id],
        atomic_numbers=[ATOMIC_NUMBERS[atom[0]] for atom in atoms],
        positions_angstrom=[[float(x) * scale for x in atom[1:]] for atom in atoms],
        spin=spin,
    )
    return system, {
        "cell_vectors_angstrom": cell,
        "atomic_masses_amu": [masses[atom[0]] for atom in atoms],
        "nc_potentials": potentials,
        "oracle_input": str(path.relative_to(ROOT)),
        "oracle_input_sha256": file_hash(path),
        "oracle_assets": {name: file_hash(ROOT / name) for name in assets},
        **grid_controls,
    }


def method_spec(method: str) -> Method:
    pw = method == "pw"
    oracle = "qe" if pw else "cp2k"
    reference_dir = ROOT / "regressions" / method / "pbe-family"
    rows = []
    fixtures = (
        [
            ("si2-rks", 0, (*PBE_VARIANTS, "PW86PBE", "PBE", "BLYP")),
            ("h3-uks-skew", 1, (*PBE_VARIANTS, "PW86PBE", "PBE", "BLYP")),
            ("h2o-rks-skew", 0, ("PBE",)),
            ("al2-rks-local", 0, tuple(QE_LOCAL_XC)),
            ("h3-uks-local", 1, tuple(QE_LOCAL_XC)),
            ("h2-empty", 2, ("PZ81",)),
            ("nc-upf-kb-force", 0, ("PBE",)),
        ]
        if pw
        else [
            ("h2-rks-ortho", 0, PBE_VARIANTS),
            ("h3-uks-ortho", 1, ("PBE", *PBE_VARIANTS)),
            ("h3-uks-u-szv", 1, ("PBE",)),
            ("h3-uks-u-dzv", 1, ("PBE",)),
            ("water", 0, ("PBEsol",)),
            ("h2-rks-boundary", 0, ("PBEsol",)),
            ("h2-rks-moved", 0, ("PBEsol",)),
            ("h2-rks-multigrid", 0, ("PBEsol",)),
            ("h2-rks-commensurate-multigrid", 0, ("PBEsol",)),
            ("h2-rks-manual-multigrid", 0, ("PBEsol",)),
            ("h2-rks-small-relative-multigrid", 0, ("PBEsol",)),
            ("h2-rks-zero-relative-multigrid", 0, ("PBEsol",)),
            ("h2-rks-negative-relative-multigrid", 0, ("PBEsol",)),
            ("h2-rks-default-multigrid", 0, ("PBEsol",)),
            ("h2-rks-implicit-multigrid", 0, ("PBEsol",)),
            ("si4-rks-kpoints", 0, ("PBE",)),
            ("si4-rks-centered-kpoints", 0, ("PBE",)),
            ("si4-rks-kpoints-multigrid", 0, ("PBE",)),
            ("h3-uks-kpoints", 1, ("PBE",)),
            ("h3-uks-weighted-kpoints", 1, ("PBE",)),
            ("h3-uks-zero-weighted-kpoints", 1, ("PBE",)),
            ("h3-uks-signed-weighted-kpoints", 1, ("PBE",)),
            ("h3-uks-centered-kpoints", 1, ("PBE",)),
            ("h3-uks-full-four-kpoints", 1, ("PBE",)),
            ("h3-uks-inversion-kpoints", 1, ("PBE",)),
            ("h3-uks-kpoints-multigrid", 1, ("PBE",)),
        ]
    )
    mt_decks = {}
    if not pw:
        inputs = ROOT / "tools/cp2k_oracle/inputs"
        pins = ROOT / "regressions/gpw/rks/mt-water.jsonl"
        for pin in map(json.loads, pins.read_text().splitlines()):
            name = pin["deck"]
            centered = name == "h2o_forces_mt.inp"
            directory = inputs if centered else inputs / "gpw-mt-product-boundary"
            tag = "centered" if centered else Path(name).stem
            mt_decks[f"mt-water-{tag}"] = (directory / name, pin)
        fixtures.extend((key, 0, ("PBE",)) for key in mt_decks)
    for fixture_id, spin, functionals in fixtures:
        archive_id = fixture_id.removesuffix("-ortho").removesuffix("-skew")
        mixed = fixture_id == "h2o-rks-skew"
        boundary = fixture_id == "h2-rks-boundary"
        moved = fixture_id == "h2-rks-moved"
        multigrid = fixture_id.endswith("-multigrid")
        kpoints = "-kpoints" in fixture_id
        silicon = fixture_id.startswith("si4-")
        plus_u = fixture_id.startswith("h3-uks-u-")
        mt = fixture_id in mt_decks
        water = fixture_id == "water"
        cpu_only = water or mt or plus_u or (not pw and spin and kpoints and multigrid)
        for xc in functionals:
            local_pw = pw and xc in QE_LOCAL_XC
            folder = f"{archive_id}-{xc.lower()}"
            if pw:
                path = (
                    Path(__file__).with_name("fixtures") / f"{folder}.in"
                    if mixed
                    else reference_dir / "qe-inputs" / folder / "input.in"
                )
                controls = {
                    "cutoff_ry": 6.0 if spin else 12.0,
                    "tol": 1e-9,
                    "max_iter": 250 if spin else 200,
                    "fermi_dirac": not mixed,
                    "expected_electrons": 3 if spin else 8,
                    "degauss_ry": 0.02,
                    "extra_bands": 3 if spin else 2,
                    "mix_beta": 0.35 if spin else (0.3 if mixed else 0.2),
                }
                data = PW_FIXTURE_DATA.get(fixture_id, {})
                if xc == "BLYP":
                    path = ROOT / "regressions/pw/blyp/qe-inputs" / folder / "input.in"
                if local_pw:
                    suffix = "pz" if xc == "PZ81" else "vwn"
                    case = f"{fixture_id.removesuffix('-local')}-{suffix}"
                    path = ROOT / "regressions/pw/pz81/qe-inputs" / case / "input.in"
                if "deck" in data:
                    path = ROOT / data["deck"]
                controls.update(data.get("controls", {}))
            else:
                # The translated and geometry-reuse rows finish at the
                # same physical system as the archived H2 reference.
                if boundary or moved:
                    folder = "h2-rks-pbesol"
                path = (
                    Path(__file__).with_name("fixtures") / f"{folder}.inp"
                    if water or multigrid or kpoints
                    else reference_dir / "cp2k-inputs" / f"gpw-{folder}" / "input.inp"
                )
                controls = {
                    "tol": 1e-10,
                    "max_iter": 200 if kpoints else 100,
                    "eps_default": 1e-12 if kpoints else 1e-10,
                    "diis_depth": 8 if kpoints else 6,
                    "strain_step": 0.002,
                    "pseudopotential": "GTH-PBE-q4" if silicon else "GTH-PBE-q1",
                    "basis": "DZVP-MOLOPT-GTH" if silicon else "DZV-GTH-PADE",
                    "expected_electrons": (3 if spin else 16) if kpoints else 0,
                    "first_atom_image": [-1, -1, -1] if boundary else [0, 0, 0],
                    "first_atom_seed_shift_bohr": -0.4 if moved else 0.0,
                }
            # All cutoff ladders sample the same H2 multigrid system.
            system_id = re.sub(r"-(default|manual|implicit|small-relative|zero-relative|negative-relative)-multigrid$", "-multigrid", fixture_id)
            system_id = re.sub(r"-(zero|signed)-weighted-kpoints$", "-weighted-kpoints", system_id)
            if plus_u:
                system_id = "h3-uks-ortho"
                basis = fixture_id[-3:].upper()
                path = ROOT / "tools/cp2k_oracle/inputs/gpw-u" / f"{basis}.inp"
                # Match CP2K's printed 2006 CODATA [a.u.] -> [eV] conversion.
                controls.update(
                    basis=f"{basis}-GTH-PADE",
                    plus_u_shells=1 if basis == "SZV" else 2,
                    u_minus_j_ev=HARTREE_IN_EV / 27.2113838565563,
                    stress_components=[],
                )
            if water:
                del controls["pseudopotential"]
                controls.update(
                    nonperiodic=False, mix=0.5, max_iter=200, expected_electrons=64,
                    basis="DZVP-MOLOPT-SR-GTH",
                    potentials=[[8, "GTH-PBE-q6"], [1, "GTH-PBE-q1"]],
                    first_atom_seed_shift_bohr=24.05,
                )
            if mt:
                system_id = "gpw-mt-product-boundary"
                path, pin = mt_decks[fixture_id]
                controls = {
                    "nonperiodic": True,
                    "basis": "DZVP-MOLOPT-GTH",
                    "potentials": [[8, "GTH-PBE-q6"], [1, "GTH-PBE-q1"]],
                    "eps_default": 1e-12,
                    "tol": 1e-7,
                    "max_iter": 200,
                    "mix": 0.3,
                    "stress_components": [],
                    "first_atom_image": [0, 0, 0],
                    "reference_net": [math.fsum(axis) for axis in zip(*pin["forces_hartree_per_bohr"])],
                    "bound_net": path.name in {"h2o_forces_mt.inp", "padded.inp", "cluster.inp"},
                }
                if path.name == "h2o_forces_mt.inp":
                    controls["centered_energy"] = -17.21233714458516
            system, geometry = _fixture(method, system_id, path, spin)
            if fixture_id == "h2-rks-small-relative-multigrid":
                # CP2K assigns all 557 H₂ products to the coarsest grid at 10⁻⁶ Ry.
                geometry["coarsest_products_only"] = True
            if water:
                system.tiers = ["performance"]
            elif boundary or moved or multigrid or spin or xc != "PBEsol":
                system.tiers = ["acceptance", "performance"]
            checks = [
                Check(
                    observable="energy_hartree",
                    unit="Ha",
                    atol=1e-5 if pw else 5e-6,
                    justification="Original PBE-family gate for the matched total energy, including the entropy term for smeared rows.",
                ),
                Check(
                    observable="forces_hartree_per_bohr",
                    unit="Ha/Bohr",
                    atol=1e-4 if pw else 5e-5,
                    justification="Original PBE-family gate on every atom and Cartesian component.",
                ),
                Check(
                    observable="stress",
                    unit="eV/Å³" if pw else "Ha/Bohr³",
                    atol=2e-3 if pw else 5e-5,
                    justification="Original PBE-family gate on all six PW components or the three supported GPW diagonal components.",
                ),
            ]
            if mt:
                checks = [
                    Check(observable=observable, unit=unit, atol=1e-3,
                          justification="Isolated MT water gate from regressions/gpw/rks/REFERENCE.md.")
                    for observable, unit in (("energy_hartree", "Ha"), ("forces_hartree_per_bohr", "Ha/Bohr"))
                ]
            if local_pw:
                checks.append(Check(
                    observable="electrons", unit="electrons", atol=1e-8,
                    justification="Sum the occupied bands against the printed QE population.",
                ))
                if controls["fermi_dirac"]:
                    checks.append(Check(
                        observable="entropy_energy_ry", unit="Ry", atol=1e-5,
                        justification="Resolve the FD contribution within the total energy budget.",
                    ))
                if spin:
                    checks.append(Check(
                        observable="magnetization", unit="electrons", atol=0.005,
                        justification="Half the last printed QE magnetization digit.",
                    ))
            if plus_u:
                checks = [check for check in checks if check.observable != "stress"]
                checks.extend(
                    [
                        Check(
                            observable="eu_ha",
                            unit="Ha",
                            atol=1e-8,
                            justification="100 times the SCF threshold, checked at tighter convergence.",
                        ),
                        Check(
                            observable="occupations",
                            unit="electrons",
                            atol=0.00050001,
                            justification="CP2K F8.3 diagonals and traces plus 1e-8 absolute allowance.",
                        ),
                    ]
                )
            if boundary or moved:
                for check in checks:
                    if check.observable == "energy_hartree":
                        check.atol = 1e-6
                    elif check.observable == "forces_hartree_per_bohr":
                        check.atol = 1e-5
            if boundary:
                checks += [
                    check.model_copy(update={"observable": f"translated_{check.observable}"})
                    for check in checks
                ]
            weight_label = ""
            if points := geometry.get("explicit_kpoints"):
                weight_label = " / relative weights " + ":".join(f"{p[3]:g}" for p in points)
            grid_label = ""
            if multigrid and not geometry["commensurate"]:
                grid_label = (
                    " / manual cutoffs" if geometry["subgrid_cutoffs_ry"]
                    else f" / grid ratio {geometry['progression_factor']:g}"
                )
                grid_label += f", REL_CUTOFF {geometry['rel_cutoff']:g} Ry"
            if fixture_id == "h2-rks-implicit-multigrid":
                grid_label = " / CP2K MGRID defaults"
            if plus_u:
                grid_label = f" / net Mulliken +U {basis}"
            capability = f"dft.{method}.periodic"
            if mt:
                capability = "dft.gpw.mt"
            elif plus_u:
                capability = "dft.gpw.plus-u"
            elif xc == "BLYP":
                capability = "dft.pw.blyp"
            elif local_pw:
                capability = "dft.pw.pz81"
            rows.append(
                Row(
                    id=f"{method}.{archive_id}.{xc.lower()}",
                    label=f"{method.upper()} {system.label} / {xc}{weight_label}{grid_label}",
                    capability=capability,
                    task="energy_forces" if mt or plus_u else "energy_forces_stress",
                    model={
                        "method": method,
                        "xc": xc,
                        "comparison_class": "numerical_only",
                        "oracle_version": "7.6" if pw else "2026.2",
                        "stress_components": ["xx", "yy", "zz", "xy", "xz", "yz"]
                        if pw
                        else ["xx", "yy", "zz"],
                        **controls,
                        **geometry,
                    },
                    systems=[system],
                    reference=f"{oracle}.cpu",
                    participants=[
                        Participant(
                            id="atv.cpu",
                            engine="atomiverse",
                            backend="cpu",
                            role="atv",
                            required=True,
                            entrypoint="benchmarks.periodic.adapters:water_adapter" if mt or water
                            else "benchmarks.periodic.adapters:atv_adapter",
                        ),
                        *(
                            []
                            if cpu_only or xc == "BLYP"
                            else [
                                Participant(
                                    id="atv.cuda",
                                    engine="atomiverse",
                                    backend="cuda",
                                    cpu_reference="atv.cpu",
                                    role="atv",
                                    entrypoint="benchmarks.periodic.adapters:atv_adapter",
                                )
                            ]
                        ),
                        Participant(
                            id=f"{oracle}.cpu",
                            engine=oracle,
                            backend="cpu",
                            role="oracle",
                            required=True,
                            entrypoint="benchmarks.periodic.adapters:oracle_adapter",
                        ),
                    ],
                    checks=checks,
                )
            )
    return Method(id=method, rows=rows)
