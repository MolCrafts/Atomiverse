#!/usr/bin/env python3
"""Offline PySCF 2.15.1 JKFIT rows and immutable subsequent fitting inputs.

Independent of Atomiverse's basis generator. No SCF or fitting calculation.
PySCF source/data: Apache-2.0; see sources/pyscf-2.15.1/{LICENSE,NOTICE}.
"""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASIS = "def2-universal-jkfit"
SOURCE_SHA256 = "8970edf068a6010954535eb2b1ee978900dbea989b20e305c730dabb0298de5a"
ELEMENTS = [(1, "H"), (5, "B"), (6, "C"), (7, "N"), (8, "O"), (9, "F"),
            (11, "Na"), (12, "Mg"), (13, "Al"), (14, "Si"), (15, "P"),
            (16, "S"), (17, "Cl"), (18, "Ar"), (35, "Br"), (53, "I")]
ACCEPTANCE = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
LEGACY = [symbol for _, symbol in ELEMENTS if symbol not in ("B", "Br", "I")]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def order(mol):
    """Explicit shell and real-spherical AO order from the oracle Mole."""
    offsets = mol.ao_loc_nr()
    occurrences = {}
    shells = []
    for sh in range(mol.nbas):
        atom = int(mol.bas_atom(sh))
        element_shell = occurrences.get(atom, 0)
        occurrences[atom] = element_shell + 1
        shells.append({
            "shell": sh, "atom": atom, "element_shell": element_shell,
            "l": int(mol.bas_angular(sh)), "nprim": int(mol.bas_nprim(sh)),
            "nctr": int(mol.bas_nctr(sh)),
            "ao_start": int(offsets[sh]), "ao_stop": int(offsets[sh + 1]),
        })
    return {"nao": int(mol.nao), "shells": shells,
            "ao_labels": [[int(a), sym, nl, harmonic]
                          for a, sym, nl, harmonic in mol.ao_labels(fmt=False)],
            "ao_loc": offsets.tolist()}


def fitting_inputs(rows, source_hashes):
    from pyscf import gto
    from pyscf.df import addons

    subset_path = HERE / "pins/spice_reference_subset.json"
    subset = json.loads(subset_path.read_text())
    orbital = {sym: gto.basis.load("def2-tzvppd", sym, optimize=False)
               for sym in ACCEPTANCE}
    ecp = {sym: gto.basis.load_ecp("def2-tzvppd", sym) for sym in ACCEPTANCE}
    ecp = {sym: value for sym, value in ecp.items() if value}
    auxiliary = {sym: rows[sym] for sym in ACCEPTANCE}
    cases = []
    covered = set()
    for record in subset["records"]:
        if record["conformer_index"] != 0:
            continue
        atoms = [[gto.mole._symbol(z), xyz] for z, xyz in zip(
            record["atomic_numbers"], record["spice"]["conformations"]["value"])]
        covered.update(sym for sym, _ in atoms)
        elements = sorted({sym for sym, _ in atoms})
        orbmap = {sym: orbital[sym] for sym in elements}
        ecpmap = {sym: ecp[sym] for sym in elements if sym in ecp}
        auxmap = {sym: auxiliary[sym] for sym in elements}
        mol = gto.M(atom=atoms, unit="Bohr", basis=orbmap, ecp=ecpmap,
                    charge=record["charge"], spin=record["spin"],
                    cart=False, verbose=0)
        auxmol = addons.make_auxmol(mol, auxbasis=auxmap)
        cases.append({
            "id": f'{record["source_group"]}/0',
            "geometry_source": "SPICE exported float32 coordinates, promoted exactly to float64",
            "atoms_bohr": atoms, "charge": record["charge"], "spin": record["spin"],
            "orbital_map_keys": elements, "auxiliary_map_keys": elements,
            "ecp_map_keys": sorted(ecpmap),
            "core_electrons": [mol.atom_nelec_core(i) for i in range(mol.natm)],
            "orbital_order": order(mol), "auxiliary_order": order(auxmol),
        })
    if covered != set(ACCEPTANCE):
        raise RuntimeError(f"fitting input element coverage changed: {sorted(covered)}")
    return {
        "schema_version": 1,
        "purpose": "Frozen inputs for later fitting matrix/metric/derivative pins; no matrix results yet",
        "pyscf_version": "2.15.1", "libcint_version": "6.2.0",
        "subset_pins_sha256": sha256(subset_path), "source_sha256": source_hashes,
        "unit": "Bohr", "cart": False,
        "orbital_basis": "def2-tzvppd", "auxiliary_basis": BASIS,
        "orbital_map": orbital, "auxiliary_map": auxiliary, "ecp_map": ecp,
        "normalization": {
            "table": "Raw gto.basis.load(optimize=False); no normalization or shell merging",
            "integrals": "gto.mole.make_bas_env: primitive gto_norm then contracted AO normalization (NORMALIZE_GTO=True)",
            "ordering": "Atoms in listed order; element shells in load order; real spherical PySCF ao_labels/ao_loc order",
            "p_order": ["x", "y", "z"],
            "l_ge_2_order": "real spherical m=-l,...,+l as recorded by ao_labels",
            "ecp": "I: def2 28-electron core; Br all electron; auxiliary integrals use no ECP operator",
        },
        "operators": [
            {"name": "full", "omega_bohr_inverse": 0.0, "kernel": "1/r12"},
            {"name": "erf", "omega_bohr_inverse": 0.3, "kernel": "erf(omega*r12)/r12"},
        ],
        "integrals": {
            "three_center": {"entry": "df.incore.aux_e2", "intor": "int3c2e_sph", "aosym": "s1", "axes": ["i", "j", "P"]},
            "metric": {"entry": "df.incore.fill_2c2e", "intor": "int2c2e_sph", "hermi": 1, "axes": ["P", "Q"]},
            "range_context": "Both mol and auxmol with_range_coulomb(omega); omega=0 is bare Coulomb",
            "derivatives": [
                {"intor": "int3c2e_ip1_sph", "axes": ["xyz", "i", "j", "P"], "leg": "first orbital i"},
                {"intor": "int3c2e_ip2_sph", "axes": ["xyz", "i", "j", "P"], "leg": "auxiliary P"},
                {"intor": "int2c2e_ip1_sph", "axes": ["xyz", "P", "Q"], "leg": "first auxiliary P"},
            ],
            "derivative_convention": "ip is electronic-coordinate gradient on the named bra; nuclear basis-center derivative is minus ip; obtain the other orbital/metric leg by transpose and accumulate every leg owned by each atom",
            "xyz_order": ["x", "y", "z"], "derivative_aosym": "s1",
            "units": "Atomic units; an ip lane adds Bohr^-1 to its parent integral",
        },
        "cases": cases,
    }


def header(elements):
    """Flat independent pins, deliberately different from the production table."""
    shells, primitives, atoms = [], [], []
    for entry in elements:
        atoms.append((entry["z"], len(shells), len(entry["shells"])))
        for sh in entry["shells"]:
            shells.append((sh["index"], sh["l"], len(primitives), len(sh["primitives"])))
            primitives.extend(sh["primitives"])
    lines = [
        "// Generated offline by tools/pyscf_oracle/pin_spice_jkfit_basis.py.",
        "// PySCF 2.15.1 def2-universal-jkfit.dat (Apache-2.0), optimize=False.",
        f"// Source SHA256: {SOURCE_SHA256}",
        "#pragma once", "", "namespace spice_jkfit_pins {", "",
        "// clang-format off",
        "struct Element { int z, first_shell, nshell; };",
        "struct Shell { int index, l, first_primitive, nprim; };",
        "struct Primitive { double exponent, coefficient; };", "",
    ]
    for typename, name, values in [("Element", "kElements", atoms),
                                   ("Shell", "kShells", shells),
                                   ("Primitive", "kPrimitives", primitives)]:
        lines.append(f"inline constexpr {typename} {name}[] = {{")
        lines.extend("    {" + ", ".join(repr(v) for v in row) + "}," for row in values)
        lines.append("};")
    lines.extend(["// clang-format on", "", "} // namespace spice_jkfit_pins", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs-output", type=Path, required=True)
    args = parser.parse_args()

    import pyscf
    from pyscf import gto, lib

    if pyscf.__version__ != "2.15.1":
        parser.error("PySCF 2.15.1 required")
    lib.num_threads(1)
    root = Path(pyscf.__file__).parent
    source = root / "gto/basis/def2-universal-jkfit.dat"
    snapshot = HERE / "sources/pyscf-2.15.1/def2-universal-jkfit.dat"
    if sha256(source) != SOURCE_SHA256 or snapshot.read_bytes() != source.read_bytes():
        parser.error("JKFIT source/snapshot SHA256 mismatch")
    files = ["gto/basis/def2-universal-jkfit.dat", "gto/basis/def2-tzvppd.dat",
             "gto/basis/__init__.py", "gto/basis/parse_nwchem.py", "gto/mole.py",
             "df/addons.py", "df/incore.py", "df/grad/rhf.py"]
    hashes = {path: sha256(root / path) for path in files}
    rows = {sym: gto.basis.load(BASIS, sym, optimize=False) for _, sym in ELEMENTS}
    elements = []
    for z, sym in ELEMENTS:
        shells = []
        for index, shell in enumerate(rows[sym]):
            if not shell[1:] or any(len(p) != 2 for p in shell[1:]):
                raise RuntimeError(f"unexpected contraction for {sym}/{index}")
            shells.append({"index": index, "l": shell[0], "primitives": shell[1:]})
        elements.append({"z": z, "symbol": sym, "shells": shells})
    inputs_text = json_text(fitting_inputs(rows, hashes))
    pins = {
        "schema_version": 1, "pyscf_version": pyscf.__version__, "basis": BASIS,
        "source_file": "pyscf/gto/basis/def2-universal-jkfit.dat",
        "source_sha256": SOURCE_SHA256, "license": "Apache-2.0",
        "data_provenance": "Basis Set Exchange v0.8.12, data version 1 from Turbomole 7.3",
        "loader": "pyscf.gto.basis.load(..., optimize=False)",
        "generator_sha256": sha256(Path(__file__)),
        "inputs_sha256": hashlib.sha256(inputs_text.encode()).hexdigest(),
        "acceptance_elements": ACCEPTANCE, "legacy_elements": LEGACY,
        "elements": elements,
    }
    for path, value in [(args.output, json_text(pins)),
                        (args.output.with_suffix(".h"), header(elements)),
                        (args.inputs_output, inputs_text)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
