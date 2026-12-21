#!/usr/bin/env python3
"""Pin spherical def2-TZVPPD overlaps and bra derivatives from PySCF 2.15.1 (offline only)."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib

BASIS = "def2-tzvppd"
# Exact Bohr coordinates. Off-axis geometries exercise all real harmonics.
METHYL = [
    ("C", (0.12, -0.31, 0.09)),
    ("H", (1.84, 0.38, -0.84)),
    ("H", (-0.83, 1.23, 1.01)),
    ("H", (-0.15, -1.92, -1.15)),
]
CASES = [
    ("Water", [("O", (0.0, 0.0, 0.0)), ("H", (1.41, 1.09, -0.22)),
               ("H", (-1.28, 1.13, 0.62))], 74),
    ("MethylBromide", METHYL + [("Br", (-1.15, -1.12, 3.36))], 145),
    ("MethylIodide", METHYL + [("I", (-1.29, -1.24, 3.72))], 147),
]


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "benchmarks/perf/scf/erf_perf_fixture.json"
SPICE = json.loads(FIXTURE.read_text())
CASES.append(("Spice103147721", [(gto.mole._symbol(z), tuple(r))
                                    for z, r in SPICE["atoms"]], 639))


def molecule(name, atoms):
    basis = {sym: gto.basis.load(BASIS, sym) for sym, _ in atoms}
    ecp = {sym: row for sym in basis if (row := gto.basis.load_ecp(BASIS, sym))}
    return gto.M(atom=atoms, unit="Bohr", basis=basis, ecp=ecp, cart=False,
                 charge=SPICE["charge"] if name.startswith("Spice") else 0,
                 spin=SPICE["spin"] if name.startswith("Spice") else 0, verbose=0)


def pin_case(name, atoms, expected_nao):
    mol = molecule(name, atoms)
    overlap = mol.intor_symmetric("int1e_ovlp")
    assert mol.nao == expected_nao
    assert np.max(np.abs(overlap.diagonal() - 1)) <= 1e-15

    # Keep the oracle's native AO order. Shell occurrences are per atom and l,
    # independent of the spectroscopic labels' ECP-dependent principal numbers.
    labels = iter(mol.ao_labels(fmt=False, base=0))
    counts = defaultdict(int)
    lines = [f"inline constexpr Atom k{name}Atoms[] = {{"]
    for i, (_, xyz) in enumerate(atoms):
        coords = ", ".join(repr(x) for x in xyz)
        core = mol.atom_nelec_core(i)
        lines.append(f"    {{{mol.atom_charge(i) + core}, {{{coords}}}, {core}}},")
    lines.extend(["};", f"inline constexpr AO k{name}Order[] = {{"])
    for sh in range(mol.nbas):
        atom, l = mol.bas_atom(sh), mol.bas_angular(sh)
        occurrence = counts[atom, l]
        counts[atom, l] += 1
        assert mol.bas_nctr(sh) == 1
        for _ in range(2 * l + 1):
            ia, _, _, harmonic = next(labels)
            assert ia == atom
            lines.append(f'    {{{atom}, {l}, {occurrence}, "{harmonic}"}},')
    assert next(labels, None) is None
    lines.extend(["};", f"inline constexpr double k{name}Overlap[] = {{"])
    lower = overlap[np.tril_indices(mol.nao)]
    for i in range(0, len(lower), 4):
        lines.append("    " + ", ".join(repr(float(v)) for v in lower[i:i+4]) + ",")
    lines.extend(["};", ""])
    ip = mol.intor("int1e_ipovlp_sph", comp=3)
    lo, hi = mol.aoslice_by_atom()[0, 2:]
    derivative = -ip[:, lo:hi, :].reshape(-1)
    lines.append(f"inline constexpr int k{name}DerivativeRows = {hi - lo};")
    lines.append(f"inline constexpr double k{name}BraDerivative[] = {{")
    for i in range(0, len(derivative), 4):
        lines.append("    " + ", ".join(repr(float(v)) for v in derivative[i:i+4]) + ",")
    lines.extend(["};", ""])
    if name == "MethylIodide":
        from pyscf.scf.hf import get_hcore
        hcore = get_hcore(mol)
        # Probe local and projector contributions in the real (non-ghost)
        # workspace, including a contracted iodine d shell and off-center AOs.
        pairs = [(0, 0), (37, 37), (88, 88), (95, 95), (116, 116),
                 (136, 136), (94, 4), (116, 41), (130, 37), (143, 24)]
        lines.append("inline constexpr CoreEntry kMethylIodideCore[] = {")
        for i, j in pairs:
            lines.append(f"    {{{i}, {j}, {float(hcore[i, j])!r}}},")
        lines.extend(["};", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if pyscf.__version__ != "2.15.1":
        parser.error("PySCF 2.15.1 required")
    lib.num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_root = Path("/root/data/dft-loop/oracle-src/libcint-v6.2.0")
    pyscf_root = Path(pyscf.__file__).parent
    sources = {"libcint-6.2.0/" + f: source_root / f for f in
               ("src/cint1e.c", "src/g1e.c", "src/optimizer.c", "src/cart2sph.c",
                "src/autocode/grad1.c")}
    sources.update({"pyscf-2.15.1/" + f: pyscf_root / f for f in
                    ("gto/mole.py", "gto/moleintor.py", "lib/gto/fill_int2c.c",
                     "grad/rhf.py", "gto/basis/def2-tzvppd.dat", "lib/deps/lib/libcint.so")})
    provenance = {"pyscf": pyscf.__version__, "libcint": "6.2.0",
                  "source_license": "Apache-2.0", "units": "Bohr, overlap dimensionless, derivative 1/Bohr",
                  "ao_order": "PySCF ao_labels; per-atom shell occurrence; p=x,y,z; d/f real m order",
                  "normalization": "unit-normalized contracted real spherical AOs",
                  "derivative": "-int1e_ipovlp_sph, bra center derivative; all first-atom rows, all columns, xyz",
                  "spice_fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                  "source_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in sources.items()},
                  "cases": [{"name": name, "atoms_bohr": atoms, "nao": nao,
                             "charge": SPICE["charge"] if name.startswith("Spice") else 0,
                             "spin": SPICE["spin"] if name.startswith("Spice") else 0}
                            for name, atoms, nao in CASES]}
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    args.output.write_text(
        """// PySCF 2.15.1: gto.M(cart=False, unit="Bohr") with explicit orbital/ECP
// maps from gto.basis.load/load_ecp("def2-tzvppd", element).
// Source projects PySCF 2.15.1 / libcint 6.2.0, Apache-2.0; hashes in adjacent JSON.
// intor_symmetric("int1e_ovlp"), row-major lower triangle; ao_labels order.
// Generated by tools/pyscf_oracle/pin_def2_tzvppd.py. Do not edit.
#pragma once

namespace def2_tzvppd_pins {

struct Atom {
    int z;
    double bohr[3];
    int core;
};

struct CoreEntry {
    int i;
    int j;
    double hartree;
};

struct AO {
    int atom;
    int l;
    int occurrence;
    const char* harmonic;
};

""" + "\n".join(pin_case(*case) for case in CASES)
        + "\n} // namespace def2_tzvppd_pins\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
