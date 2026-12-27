#!/usr/bin/env python3
"""Pin the PySCF references of the scf.hf-cpu and scf.mp2* atv_perf cases.

Writes benchmarks/perf/scf/pyscf_pins.h (C++), the references those cases
check against. Run where PySCF is installed (the devbox image has it):

    python benchmarks/perf/scf/pin_pyscf.py --out benchmarks/perf/scf/pyscf_pins.h

Geometries, bases and SCF controls are those of scf/hf_cpu.cpp and
scf/water_chain.h; the SCF is converged tighter than the cases' own controls
(energy 1e-12 Ha, gradient 1e-10) so the pin carries no convergence error.
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, mp, scf

HF_ENERGY_SIZES = {
    ("RHF", "water", "sto3g"): (1, 4, 16),
    ("RHF", "water", "def2svp"): (1, 4, 8),
    ("UHF", "o2", "sto3g"): (1,),
    ("UHF", "o2", "def2svp"): (1,),
    ("ROHF", "o2", "sto3g"): (1,),
    ("ROHF", "o2", "def2svp"): (1,),
    ("GHF", "h2", "sto3g"): (1,),
    ("GHF", "h3", "sto3g"): (1,),
}
# Gradients are pinned where the case's forces option is meaningful and cheap.
HF_FORCE = {("RHF", "water", "sto3g"): (1, 4), ("RHF", "water", "def2svp"): (1, 4),
            ("UHF", "o2", "sto3g"): (1,), ("UHF", "o2", "def2svp"): (1,),
            ("ROHF", "o2", "sto3g"): (1,), ("ROHF", "o2", "def2svp"): (1,),
            ("GHF", "h2", "sto3g"): (1,), ("GHF", "h3", "sto3g"): (1,)}
MP2_SIZES = (1, 2, 4, 8)
HARTREE_PER_BOHR_TO_EV_PER_A = 27.211386245988 / 0.529177210903


def atoms(system: str, waters: int):
    """scf/hf_cpu.cpp geometry() [Å]."""
    if system == "water":
        return [(z, (4.0 * w, y, zpos)) for w in range(waters)
                for z, y, zpos in [(8, 0, .1173), (1, .7572, -.4692), (1, -.7572, -.4692)]]
    if system == "h3":
        return [(1, (0, 0, 0)), (1, (1, 0, 0)), (1, (.5, 3**.5 / 2, 0))]
    return [(8 if system == "o2" else 1, (i * (1.207 if system == "o2" else .74), 0, 0))
            for i in range(2)]


def solve(method: str, system: str, basis: str, waters: int):
    mol = gto.M(atom=atoms(system, waters), basis="sto-3g" if basis == "sto3g" else "def2-svp",
                spin=2 if system == "o2" else 1 if system == "h3" else 0,
                cart=basis == "sto3g", verbose=0)
    mf = getattr(scf, method)(mol)
    mf.chkfile = None
    mf.init_guess = "1e"
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 500
    if method == "GHF":
        mf.diis_space, mf.diis_start_cycle, mf.damp = 6, 5, .7
    seed = None
    if method == "GHF" and system == "h3":
        seed = np.zeros((6, 6))
        for mu in range(3):
            c, s = np.cos(np.pi * mu / 3), np.sin(np.pi * mu / 3)
            seed[mu, mu], seed[3 + mu, 3 + mu] = c * c, s * s
            seed[mu, 3 + mu] = seed[3 + mu, mu] = c * s
    energy = float(mf.kernel(dm0=seed))
    if not mf.converged:
        raise RuntimeError(f"PySCF {method} {system} {basis} {waters} did not converge")
    return mf, energy


def cxx(values) -> str:
    return "{" + ", ".join(f"{v:.17g}" for v in values) + "}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    hf_rows, mp2_rows = [], []
    for (method, system, basis), sizes in HF_ENERGY_SIZES.items():
        for waters in sizes:
            mf, energy = solve(method, system, basis, waters)
            forces = []
            if waters in HF_FORCE.get((method, system, basis), ()):
                grad = mf.nuc_grad_method().kernel()
                forces = (-grad * HARTREE_PER_BOHR_TO_EV_PER_A).ravel().tolist()
            key = f"{method.lower()}-{system}-{basis}"
            hf_rows.append(f'    {{"{key}", {waters}, {energy:.17g}, {cxx(forces)}}},')
            print(key, waters, energy, flush=True)
    for waters in MP2_SIZES:
        mf, _ = solve("RHF", "water", "sto3g", waters)
        pt = mp.MP2(mf)
        pt.kernel()
        mp2_rows.append(f"    {{{waters}, {pt.e_tot:.17g}, {pt.e_corr:.17g}, "
                        f"{pt.e_corr_os:.17g}, {pt.e_corr_ss:.17g}}},")
        print("mp2", waters, pt.e_tot, flush=True)
    stamp = datetime.date.today().isoformat()
    out.write_text(f"""/// @file benchmarks/perf/scf/pyscf_pins.h
/// @brief PySCF {pyscf.__version__} references of the scf.hf-cpu and scf.mp2*
///        cases. Generated {stamp} by benchmarks/perf/scf/pin_pyscf.py; do
///        not edit by hand.
#pragma once

#include <string_view>
#include <vector>

namespace atv_perf::pyscf_pins {{

inline constexpr const char* kVersion = "PySCF {pyscf.__version__}";

/// Converged HF energy [Ha] and, where pinned, forces [eV/Å, flat x y z].
struct HfPin {{
    std::string_view variant;
    int waters;
    double energy_ha;
    std::vector<double> forces_ev_a;
}};

inline const std::vector<HfPin>& hf() {{
    static const std::vector<HfPin> pins = {{
{chr(10).join(hf_rows)}
    }};
    return pins;
}}

/// RHF + canonical MP2 on the STO-3G water chain [Ha].
struct Mp2Pin {{
    int waters;
    double e_tot, e_corr, e_os, e_ss;
}};

inline constexpr Mp2Pin kMp2[] = {{
{chr(10).join(mp2_rows)}
}};

}} // namespace atv_perf::pyscf_pins
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
