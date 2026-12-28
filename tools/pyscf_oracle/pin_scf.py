#!/usr/bin/env python3
"""Offline PySCF pin helper for Atomiverse regressions.

NEVER imported by CMake/ctest. Developers / autonomous agents run this,
then paste numbers into REFERENCE.md and hard-coded regression asserts.

Examples:
  python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py dhf --geom h2-1A --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py dhf --geom h2-1A --basis cc-pvdz
  # Γ-point PBC RHF (offline only): pyscf.pbc gto+scf on the same geom/cell
  # as regressions/scf/periodic-hf/REFERENCE.md
  python tools/pyscf_oracle/pin_scf.py krhf --kmesh 2,1,1
  python tools/pyscf_oracle/pin_scf.py kuhf --kmesh 2,1,1 --spin 2
  python tools/pyscf_oracle/pin_scf.py uhf --geom o2 --basis sto-3g --spin 2
  python tools/pyscf_oracle/pin_scf.py ump2 --geom o2 --basis sto-3g --spin 2
  python tools/pyscf_oracle/pin_scf.py romp2 --geom o2 --basis sto-3g --spin 2
  python tools/pyscf_oracle/pin_scf.py mp2-fc --geom water --basis 6-31g* --frozen 1
  python tools/pyscf_oracle/pin_scf.py scs-mp2 --geom water --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py sos-mp2 --geom water --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py mp2 --geom water --basis sto-3g --grad
  python tools/pyscf_oracle/pin_scf.py mp3 --geom h2 --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py ccsd --geom h2 --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py ccsd-t --geom water --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py casci --geom h2 --basis sto-3g --ncas 2 --nelecas 2
  python tools/pyscf_oracle/pin_scf.py casscf --geom h2 --basis sto-3g --ncas 2 --nelecas 2
  python tools/pyscf_oracle/pin_scf.py nevpt2 --geom h2 --basis sto-3g --ncas 2 --nelecas 2
  python tools/pyscf_oracle/pin_scf.py eom-ee-ccsd --geom h2 --basis sto-3g --nstates 1
  python tools/pyscf_oracle/pin_scf.py eom-ip-ccsd --geom water --basis sto-3g --nstates 1
  python tools/pyscf_oracle/pin_scf.py b2plyp --geom water --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py rks --geom water --basis 6-31g* --xc b3lyp
  # CAM-B3LYP v1 mix (B3LYP sl + Yanai HF): --xc '0.19*HF + 0.46*LR_HF(0.33) + 0.08*LDA_X + 0.72*GGA_X_B88 + 0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP'
  python tools/pyscf_oracle/pin_scf.py roks --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN
  python tools/pyscf_oracle/pin_scf.py tda --geom h2co --basis 6-31g* --nstates 3
  python tools/pyscf_oracle/pin_scf.py cisd --geom h2co --basis sto-3g --nstates 3
  python tools/pyscf_oracle/pin_scf.py adc2 --geom h2co --basis sto-3g --nstates 3
  python tools/pyscf_oracle/pin_scf.py rks-tda --geom h2 --basis sto-3g --xc b3lyp --nstates 1
  python tools/pyscf_oracle/pin_scf.py rks-tddft --geom h2 --basis sto-3g --xc b3lyp --nstates 1 --channel singlet --td-conv-tol 1e-9
  python tools/pyscf_oracle/pin_scf.py uks-tda --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --nstates 5
  python tools/pyscf_oracle/pin_scf.py uks-tddft --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --nstates 5
  python tools/pyscf_oracle/pin_scf.py sf-tda --geom o2 --basis sto-3g --spin 2 --nstates 5
  python tools/pyscf_oracle/pin_scf.py d3bj --geom water --basis sto-3g --xc pbe
  python tools/pyscf_oracle/pin_scf.py g0w0 --geom h2 --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py delta-scf --geom n2 --basis sto-3g
  python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis 6-31g* --grad --pcm
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

# CODATA Ha→eV (same constant Atomiverse units::kHartreeInEv uses for gates).
_HA_TO_EV = 27.211386245988


def _as_float(x) -> float:
    """Coerce scalar / 0-d / length-1 array to float (PySCF dispersion returns)."""
    if isinstance(x, dict):
        if "energy" in x:
            return _as_float(x["energy"])
        raise TypeError(f"dict without 'energy': {x!r}")
    arr = np.asarray(x)
    if arr.ndim == 0:
        return float(arr)
    return float(arr.ravel()[0])


def _mol(geom: str, basis: str, charge: int, spin: int, cart: bool | None):
    from math import cos, pi, sin

    from pyscf import gto

    presets = {
        **{
            f"water-chain{n}": [
                (s, (4.0 * i, y, z))
                for i in range(n)
                for s, y, z in (("O", 0.0, 0.1173), ("H", 0.7572, -0.4692), ("H", -0.7572, -0.4692))
            ]
            for n in (20, 24, 26)
        },
        "benzene": [
            (symbol, (r * cos(i * pi / 3), r * sin(i * pi / 3), 0.0))
            for symbol, r in (("C", 1.397), ("H", 2.481))
            for i in range(6)
        ],
        "znh2": "Zn 0 0 0; H 0 0 1.5; H 0.25 0 -1.5",
        "water3": """
O 0 0 0
H 0 0.7572 0.5865
H 0 -0.7572 0.5865
O 0 0 3
H 0.7572 0 3.5865
H -0.7572 0 3.5865
O 3 0.4 1
H 3 1.1572 1.5865
H 3 -0.3572 1.5865
""",
        "water": """
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""",
        "h32": "\n".join(
            f"H {3 * i} 0 {z}"
            for i in range(16)
            for z in (0, 1.10 if i == 0 else 0.74)
        ),
        "he": "He 0 0 0",
        "h2": """
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""",
        "h2-0p9A": "H 0 0 0; H 0 0 0.9",
        "h2-1p5A": "H 0 0 0; H 0 0 1.5",
        "h2-1A": """
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  1.000000
""",
        "o2": """
O  0.000000  0.000000  0.000000
O  0.000000  0.000000  1.207500
""",
        **{
            f"oh{count}": [
                (symbol, (i * spacing, 0, z))
                for i in range(count)
                for symbol, z in (("O", 0), ("H", 0.96966))
            ]
            for count, spacing in ((5, 1.5), (16, 3.5))
        },
        "oh": """
O  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.969660
""",
        "h2co-stretched": """
C  0.000000  0.000000  0.000000
O  0.000000  0.000000  1.300000
H  0.000000  0.943000 -0.587000
H  0.000000 -0.943000 -0.587000
""",
        "h2co-short": """
C  0.000000  0.000000  0.000000
O  0.000000  0.000000  1.150000
H  0.000000  0.943000 -0.587000
H  0.000000 -0.943000 -0.587000
""",
        "h2co": """
C  0.000000  0.000000  0.000000
O  0.000000  0.000000  1.210000
H  0.000000  0.943000 -0.587000
H  0.000000 -0.943000 -0.587000
""",
        "ch2o-tda": """
C  0  0  0
O  0  0  1.203
H  0.9345370953  0 -0.5783091021
H -0.9345370953  0 -0.5783091021
""",
        "ch4": """
C  0.000000  0.000000  0.000000
H  0.629118  0.629118  0.629118
H -0.629118 -0.629118  0.629118
H  0.629118 -0.629118 -0.629118
H -0.629118  0.629118 -0.629118
""",
        "n2": """
N  0.000000  0.000000  0.000000
N  0.000000  0.000000  1.097700
""",
        "ar": "Ar 0 0 0",
        "hcl": """
Cl  0.000000  0.000000  0.000000
H   0.000000  0.000000  1.350000
""",
    }
    if geom == "h10-ring":
        angles = np.arange(10) * 2 * np.pi / 10
        radius = 1.4 / (2 * np.sin(np.pi / 10))
        presets[geom] = [
            ("H", (radius * np.cos(t), radius * np.sin(t), 0.0)) for t in angles
        ]
    if geom not in presets:
        raise SystemExit(f"unknown geom preset {geom!r}; choose {sorted(presets)}")

    # Pople * bases: Cartesian d is Atomiverse default; pure for def2.
    if cart is None:
        cart = not basis.lower().startswith("def2")

    return gto.M(
        atom=presets[geom],
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        cart=cart,
        verbose=0,
    )



def _kmesh_arg(text: str | None, default: list[int]) -> list[int]:
    if text is None:
        return default
    parts = [int(x) for x in text.split(",")]
    if len(parts) != 3 or any(n < 1 for n in parts):
        raise SystemExit(f"--kmesh must be nx,ny,nz with each n>=1, got {text!r}")
    return parts


def _h2_cell(spin: int):
    """H2 along c, 4 Bohr cube. Smaller than STO-3G pair reach (cell.rcut)."""
    import numpy as np
    from pyscf.pbc import gto

    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4"
    cell.a = np.eye(3) * 4.0
    cell.unit = "Bohr"
    cell.basis = "sto-3g"
    cell.verbose = 0
    cell.precision = 1e-8
    cell.spin = spin
    cell.build()
    return cell


def _krhf(kmesh: list[int]) -> int:
    """H2 / STO-3G KRHF, 4 Bohr cube. Default mesh is 1x1x2."""
    from pyscf.pbc import scf

    cell = _h2_cell(0)
    kpts = cell.make_kpts(kmesh)
    mf = scf.KRHF(cell, kpts)
    mf.conv_tol = 1e-12
    e = mf.kernel()
    print(f"pyscf {__import__('pyscf').__version__} KRHF FFTDF exxdiv={mf.exxdiv}")
    print(f"kmesh {kmesh} mesh {cell.mesh.tolist()} nk {len(kpts)}")
    print(f"rcut {float(cell.rcut):.12f} Bohr")
    print(f"E_tot = {e:.16f} Ha")
    print(f"enuc = {float(cell.enuc):.16f} Ha")
    print(f"converged {bool(mf.converged)}")
    return 0


def _kuhf(kmesh: list[int], spin: int) -> int:
    """H2 / STO-3G KUHF. nelec follows kuhf.py (spin is not scaled by nk)."""
    from pyscf.pbc import scf

    cell = _h2_cell(spin)
    kpts = cell.make_kpts(kmesh)
    mf = scf.KUHF(cell, kpts)
    mf.conv_tol = 1e-12
    e = mf.kernel()
    na, nb = (int(x) for x in mf.nelec)
    print(f"pyscf {__import__('pyscf').__version__} KUHF {type(mf.with_df).__name__} exxdiv={mf.exxdiv}")
    print(f"atom {cell.atom} [{cell.unit}] lattice {cell.a.tolist()} basis {cell.basis}")
    print(f"precision {cell.precision} conv_tol {mf.conv_tol} kpts {kpts.tolist()} [Bohr^-1]")
    print(f"kmesh {kmesh} mesh {mf.with_df.mesh.tolist()} nk {len(kpts)}")
    print(f"E_elec = {mf.energy_elec()[0]:.16f} Ha")
    print(f"mo_occ {[[row.tolist() for row in channel] for channel in mf.mo_occ]}")
    print(f"rcut {float(cell.rcut):.12f} Bohr")
    print(f"cell.spin {spin} nelec {na} {nb}")
    print(f"E_tot = {e:.16f} Ha")
    print(f"enuc = {float(cell.enuc):.16f} Ha")
    print(f"converged {bool(mf.converged)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "method",
        choices=["dhf", "rhf", "krhf", "kuhf", "uhf", "rohf", "rks", "uks", "roks", "mp2", "mp2-fc", "mp3", "scs-mp2", "sos-mp2", "ump2", "romp2", "tda", "tdhf", "cisd", "adc2", "rks-tda", "rks-tddft", "uks-tda", "uhf-tda", "sf-tda", "d3bj", "g0w0", "ccsd", "ccsd-t", "fci", "casci", "b2plyp", "delta-scf", "eom-ee-ccsd", "eom-cc2", "eom-ea-ccsd", "adc2x", "ip-adc2", "ea-adc2", "sf-tddft", "mp4", "cc2", "direct-rpa", "bse", "d4", "eom-sf-ccsd", "gf2", "eom-ip-ccsd", "uks-tddft", "casscf", "nevpt2"],
    )
    p.add_argument("--lowdin", action="store_true", help="Include delta-SCF Löwdin populations")
    p.add_argument("--mom-style", choices=("imom", "mom"), default="imom")
    p.add_argument("--davidson", action="store_true", help="Force iterative full CI")
    p.add_argument("--breaksym-mix", action="store_true", help="Mix UHF frontier orbitals from the core guess")
    p.add_argument("--geom", default="water")
    p.add_argument("--basis", default="sto-3g")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--spin", type=int, default=0, help="2S (PySCF spin)")
    p.add_argument(
        "--kmesh",
        default=None,
        help="Monkhorst-Pack nx,ny,nz for krhf/kuhf (default 1,1,2 / 2,1,1)",
    )
    p.add_argument("--xc", default="b3lyp")
    p.add_argument(
        "--ip-space",
        type=int,
        help="Solve this many IP roots before selecting the lowest --nstates",
    )
    p.add_argument(
        "--ncvs", type=int, help="Lowest occupied orbitals retained for CVS-IP-ADC(2)"
    )
    p.add_argument("--nstates", type=int, default=3)
    p.add_argument(
        "--amplitudes", action="store_true",
        help="Include H32+ UHF-TDA X blocks (already included for smaller UHF-TDA cases)",
    )
    p.add_argument(
        "--ncas",
        type=int,
        default=2,
        help="Active spatial orbitals for casci/casscf/nevpt2 (default 2)",
    )
    p.add_argument(
        "--nelecas",
        type=int,
        default=2,
        help="Active electrons for casci/casscf/nevpt2 (default 2; closed-shell even)",
    )
    p.add_argument(
        "--from-mo",
        type=int,
        default=None,
        help="Occupied MO index to depopulate for delta-scf (default: HOMO)",
    )
    p.add_argument(
        "--to-mo",
        type=int,
        default=None,
        help="Virtual MO index to populate for delta-scf (default: LUMO)",
    )
    p.add_argument("--conv-tol", type=float, default=1e-12)
    unrestricted = p.add_argument_group("UHF, UKS and UMP2 reference controls")
    unrestricted.add_argument("--conv-tol-grad", type=float)
    unrestricted.add_argument("--max-cycle", type=int)
    unrestricted.add_argument("--diis-space", type=int)
    p.add_argument(
        "--frozen",
        type=int,
        default=None,
        help="Number of lowest occupied MOs to freeze (mp2-fc default: 1 = O 1s on water)",
    )
    p.add_argument("--cc2-diis", action=argparse.BooleanOptionalAction, default=None,
                   help="Use matched CC2 controls with or without amplitude DIIS")
    p.add_argument("--cart", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--grad", action="store_true")
    p.add_argument(
        "--x2c",
        action="store_true",
        help="Spin-free x2c-1e (x2c1e, xuncontract=False) before SCF/gradient",
    )
    p.add_argument(
        "--pcm",
        action="store_true",
        help="Attach PySCF solvent.PCM (C-PCM) before SCF / gradient",
    )
    p.add_argument("--pcm-eps", type=float, default=78.4, help="PCM dielectric ε")
    p.add_argument(
        "--pcm-scale",
        type=float,
        default=1.2,
        help="PCM vdw radii scale (Bondi × scale)",
    )
    p.add_argument(
        "--pcm-lebedev-order",
        type=int,
        default=29,
        help="Lebedev angular order for PCM cavity",
    )
    p.add_argument(
        "--pcm-method",
        default="C-PCM",
        help="PySCF solvent method string (default C-PCM)",
    )
    p.add_argument(
        "--rks-grid-diagnostics",
        action="store_true",
        help="Pin matched level-3 RKS quadrature and LDA point values",
    )
    p.add_argument(
        "--channel", choices=("singlet", "triplet"), help="RHF TDA, TDHF, RKS TDA or RKS TDDFT excitation spin"
    )
    p.add_argument("--td-conv-tol", type=float)
    p.add_argument("--td-max-cycle", type=int)
    p.add_argument("--td-grad-states", type=int, nargs="+", help="One-based singlet TDA roots")
    p.add_argument("--cphf-conv-tol", type=float)
    p.add_argument("--cphf-max-cycle", type=int)
    args = p.parse_args()
    if args.method == "tda" and args.grad:
        if not args.td_grad_states or args.channel == "triplet" or args.spin:
            p.error("TDA gradients require --td-grad-states and a singlet RHF reference")
    elif any(x is not None for x in (args.td_grad_states, args.cphf_conv_tol, args.cphf_max_cycle)):
        p.error("Gradient controls require tda --grad")
    controls = {
        key: getattr(args, key)
        for key in ("conv_tol_grad", "max_cycle", "diis_space")
        if getattr(args, key) is not None
    }
    if controls and args.method not in ("ump2", "uhf", "uks", "tda"):
        p.error("Reference controls require ump2, uhf, uks or tda")
    if args.breaksym_mix and args.method != "uhf":
        p.error("--breaksym-mix requires uhf")
    if args.rks_grid_diagnostics and args.method != "rks":
        p.error("--rks-grid-diagnostics requires rks")
    if args.method != "ip-adc2" and (
        args.ncvs is not None or args.ip_space is not None
    ):
        p.error("--ncvs and --ip-space require ip-adc2")
    restricted_response = args.method in ("tda", "tdhf", "rks-tda", "rks-tddft")
    if not restricted_response and any(
        x is not None for x in (args.channel, args.td_conv_tol, args.td_max_cycle)
    ):
        p.error("--channel and --td-* require tda, tdhf, rks-tda or rks-tddft")
    if (restricted_response or args.method == "ea-adc2") and (
        args.spin or args.nstates < 1
    ):
        p.error("Restricted response requires spin zero and a positive root count")

    h32 = args.geom == "h32" and args.method == "uhf-tda"
    if args.amplitudes and args.method != "uhf-tda":
        p.error("--amplitudes requires uhf-tda")
    if h32 and (args.charge, args.spin, args.basis.lower(), args.cart, args.nstates) != (
        1, 1, "sto-3g", True, 511
    ):
        p.error("H32+ UHF-TDA requires --charge 1 --spin 1 --basis sto-3g --cart --nstates 511")

    try:
        import pyscf
        from pyscf import scf, dft, mp, tdscf, cc as pyscf_cc
    except ImportError as e:
        print(json.dumps({"ok": False, "error": f"pyscf missing: {e}"}))
        return 2

    if args.method == "krhf":
        return _krhf(_kmesh_arg(args.kmesh, [1, 1, 2]))
    if args.method == "kuhf":
        return _kuhf(_kmesh_arg(args.kmesh, [2, 1, 1]), args.spin)

    mol = _mol(args.geom, args.basis, args.charge, args.spin, args.cart)
    out: dict = {
        "ok": True,
        "pyscf": pyscf.__version__,
        "method": args.method,
        "geom": args.geom,
        "basis": args.basis,
        "charge": args.charge,
        "spin": args.spin,
        "cart": bool(mol.cart),
        "conv_tol": args.conv_tol,
        "natm": mol.natm,
        "nao": mol.nao,
    }

    m = args.method
    if m == "d3bj":
        # Geometry-only DFT-D3(BJ). Requires pyscf-dispersion (simple-dftd3).
        # E_disp is independent of SCF; still report optional e_tot with/without.
        try:
            from pyscf.dispersion import dftd3 as dftd3_mod
        except ImportError as e:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"pyscf-dispersion missing (need dftd3): {e}",
                    }
                )
            )
            return 2
        xc = args.xc if args.xc else "pbe"
        out["xc"] = xc
        model = dftd3_mod.DFTD3Dispersion(mol, xc=xc, version="d3bj")
        ed = _as_float(model.get_dispersion())
        out["e_disp_ha"] = ed
        # Optional KS totals for cross-check (same geometry / basis / xc).
        mf0 = dft.RKS(mol)
        mf0.xc = xc
        mf0.conv_tol = args.conv_tol
        e0 = float(mf0.kernel())
        mf1 = dft.RKS(mol)
        mf1.xc = xc
        mf1.conv_tol = args.conv_tol
        mf1.disp = "d3bj"
        e1 = float(mf1.kernel())
        out["e_tot_no_disp_ha"] = e0
        out["e_tot_with_disp_ha"] = e1
        out["e_tot_ha"] = e1
        out["converged"] = bool(mf1.converged)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if m == "bse":
        # Exact-ERI static-RPA BSE on spectral G0W0 poles — twin of
        # Atomiverse RHF::bse(). Stock DF pyscf.gw.bse is reported as
        # s1_df_ev for comparison only (~meV DF discrepancy on H2/STO-3G).
        import numpy as np
        from pyscf import ao2mo as ao2mo_mod
        from pyscf.gw import gw_exact
        from pyscf import tdscf as tdscf_mod

        mf = dft.RKS(mol)
        mf.xc = "hf"
        mf.conv_tol = args.conv_tol
        e = float(mf.kernel())
        C = np.asarray(mf.mo_coeff, dtype=float)
        nmo = int(C.shape[1])
        nocc = int(mol.nelectron // 2)
        nvir = nmo - nocc
        eri = ao2mo_mod.restore(1, ao2mo_mod.full(mol, C), nmo)
        td = tdscf_mod.dRPA(mf)
        td.nstates = max(1, nocc * nvir)
        td.verbose = 0
        td.kernel()
        ge = gw_exact.GWExact(mf, tdmf=td)
        ge.verbose = 0
        ge.kernel()
        eps = np.asarray(ge.mo_energy, dtype=float)
        nov = nocc * nvir
        S = np.zeros((nov, nov), dtype=float)
        for a in range(nvir):
            for i in range(nocc):
                p = a * nocc + i
                S[p, p] = eps[i] - eps[nocc + a]
                for b in range(nvir):
                    for j in range(nocc):
                        q = b * nocc + j
                        v = float(eri[i, nocc + a, j, nocc + b])
                        S[p, q] -= 4.0 * v
        Pi = 4.0 * np.linalg.inv(S)

        def W(p: int, q: int, r: int, s: int) -> float:
            acc = float(eri[p, q, r, s])
            for a in range(nvir):
                for i in range(nocc):
                    ia = a * nocc + i
                    for b in range(nvir):
                        for j in range(nocc):
                            jb = b * nocc + j
                            acc += (
                                float(eri[p, q, i, nocc + a])
                                * Pi[ia, jb]
                                * float(eri[j, nocc + b, r, s])
                            )
            return acc

        A = np.zeros((nov, nov), dtype=float)
        B = np.zeros((nov, nov), dtype=float)
        for a in range(nvir):
            for i in range(nocc):
                ia = a * nocc + i
                aa = nocc + a
                for b in range(nvir):
                    for j in range(nocc):
                        jb = b * nocc + j
                        bb = nocc + b
                        vc = float(eri[i, aa, j, bb])
                        A[ia, jb] = 2.0 * vc - W(i, j, aa, bb)
                        B[ia, jb] = 2.0 * vc - W(i, bb, aa, j)
                        if ia == jb:
                            A[ia, jb] += float(eps[aa] - eps[i])
        ApB = 0.5 * ((A + B) + (A + B).T)
        AmB = 0.5 * ((A - B) + (A - B).T)
        # Casida: M = (A-B)^{1/2} (A+B) (A-B)^{1/2}
        s_m, U_m = np.linalg.eigh(AmB)
        if s_m[0] <= 0.0:
            raise RuntimeError(f"BSE (A-B) not PD: min eig = {s_m[0]}")
        T = (U_m * np.sqrt(s_m)) @ U_m.T
        M = T @ ApB @ T
        M = 0.5 * (M + M.T)
        w2 = np.linalg.eigvalsh(M)
        w = np.sqrt(np.maximum(w2, 0.0))
        tda = np.linalg.eigvalsh(A)
        nstates = max(1, min(int(args.nstates), nov))
        out["e_tot_ha"] = e
        out["converged"] = bool(mf.converged)
        out["qp_energy_ha"] = eps.tolist()
        out["gap_ev"] = float((eps[nocc] - eps[nocc - 1]) * _HA_TO_EV)
        out["s1_ev"] = float(w[0] * _HA_TO_EV)
        out["energy_ev"] = (w[:nstates] * _HA_TO_EV).tolist()
        out["tda_s1_ev"] = float(tda[0] * _HA_TO_EV)
        out["tda_energy_ev"] = (tda[:nstates] * _HA_TO_EV).tolist()
        out["oracle"] = "exact_eri_bse_on_gw_exact_poles"
        # Optional DF stock twin (info only).
        try:
            from pyscf import gw as gw_mod
            from pyscf.gw import bse as bse_mod

            mf_rhf = scf.RHF(mol)
            mf_rhf.conv_tol = args.conv_tol
            mf_rhf.kernel()
            gdf = gw_mod.GW(mf_rhf)
            gdf.verbose = 0
            gdf.kernel()
            bb = bse_mod.BSE(gdf)
            bb.verbose = 0
            bb.TDA = False
            exci, _, _ = bb.full_diagonalization(multi="s")
            out["s1_df_ev"] = float(exci[0] * _HA_TO_EV)
        except Exception as df_err:  # pragma: no cover — optional twin
            out["df_bse_error"] = str(df_err)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("converged", True) else 1

    if m == "d4":
        # Geometry-only DFT-D4. Requires pyscf-dispersion (libdftd4).
        try:
            from pyscf.dispersion import dftd4 as dftd4_mod
        except ImportError as e:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"pyscf-dispersion missing (need dftd4): {e}",
                    }
                )
            )
            return 2
        xc = args.xc if args.xc else "pbe"
        out["xc"] = xc
        model = dftd4_mod.DFTD4Dispersion(mol, xc=xc, version="d4", atm=True)
        ed = _as_float(model.get_dispersion())
        out["e_disp_ha"] = ed
        mf0 = dft.RKS(mol)
        mf0.xc = xc
        mf0.conv_tol = args.conv_tol
        e0 = float(mf0.kernel())
        mf1 = dft.RKS(mol)
        mf1.xc = xc
        mf1.conv_tol = args.conv_tol
        mf1.disp = "d4"
        e1 = float(mf1.kernel())
        out["e_tot_no_disp_ha"] = e0
        out["e_tot_with_disp_ha"] = e1
        out["e_tot_ha"] = e1
        out["converged"] = bool(mf1.converged)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if m == "gf2":
        # One-shot GF2 / G0F2 (AGF2 SE from HF GF + single Dyson solve) —
        # twin of Atomiverse RHF::gf2(). Not self-consistent RAGF2.kernel().
        import numpy as np
        from pyscf import agf2
        from pyscf.agf2.chempot import binsearch_chempot

        mf = scf.RHF(mol)
        mf.conv_tol = args.conv_tol
        e = float(mf.kernel())
        g1 = agf2.RAGF2(mf)
        g1.verbose = 0
        eri = g1.ao2mo()
        g0 = g1.init_gf()
        se0 = g1.build_se(eri, g0)
        fock = np.diag(np.asarray(mf.mo_energy, dtype=float))
        w, v = se0.eig(fock)
        mu, nerr = binsearch_chempot((w, v), g1.nmo, g1.nocc * 2)
        g_one = agf2.GreensFunction(w, v[: g1.nmo], chempot=mu)
        ip = float(g1.get_ip(g_one, nroots=1)[0][0])
        ea = float(g1.get_ea(g_one, nroots=1)[0][0])
        e_init = float(g1.energy_mp2(mf.mo_energy, se0))
        out["e_tot_ha"] = e
        out["converged"] = bool(mf.converged)
        out["eps_hf_ha"] = np.asarray(mf.mo_energy, dtype=float).tolist()
        out["qp_homo_ha"] = float(-ip)
        out["qp_lumo_ha"] = float(ea)
        out["gap_ha"] = float(ip + ea)
        out["gap_ev"] = float((ip + ea) * _HA_TO_EV)
        out["ip_ev"] = float(ip * _HA_TO_EV)
        out["ea_ev"] = float(ea * _HA_TO_EV)
        out["ip_ha"] = ip
        out["ea_ha"] = ea
        out["e_corr_ha"] = e_init
        out["e_tot_gf2_ha"] = float(e + e_init)
        out["chempot_ha"] = float(mu)
        out["nerr"] = float(nerr)
        out["pole_energy_ha"] = np.asarray(w, dtype=float).tolist()
        out["oracle"] = "pyscf_agf2_ragf2_oneshot"
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("converged", True) else 1

    if m == "delta-scf":
        # UHF ΔSCF with MOM or IMOM occupation locking (PySCF scf.addons.mom_occ_).
        # Default promotion: α HOMO → LUMO on a closed-shell RHF reference.
        from pyscf.scf import addons

        mf0 = scf.RHF(mol)
        mf0.conv_tol = args.conv_tol
        if mol.spin:
            raise ValueError("delta-scf pin requires a closed-shell RHF seed")
        mf0.kernel()
        if not mf0.converged:
            raise RuntimeError("RHF warm start did not converge")
        ground = scf.UHF(mol)
        ground.conv_tol = args.conv_tol
        ground.max_cycle = 200
        half = mf0.make_rdm1() / 2
        e0 = float(ground.kernel((half, half)))
        if not ground.converged:
            raise RuntimeError("ground UHF did not converge")
        nmo = ground.mo_coeff.shape[-1]
        nocc = int(mol.nelectron // 2)
        from_mo = int(args.from_mo) if args.from_mo is not None else nocc - 1
        to_mo = int(args.to_mo) if args.to_mo is not None else nocc
        if from_mo < 0 or from_mo >= nocc or to_mo < nocc or to_mo >= nmo:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"bad promotion from={from_mo} to={to_mo} "
                        f"(nocc={nocc}, nmo={nmo})",
                    }
                )
            )
            return 2
        occ = ground.mo_occ.copy()
        occ[0, from_mo] = 0
        occ[0, to_mo] = 1
        mfu = scf.UHF(mol)
        mfu.conv_tol = args.conv_tol
        mfu.max_cycle = 200
        dm = mfu.make_rdm1(ground.mo_coeff, occ)
        selector = addons.mom_occ_(mfu, ground.mo_coeff, occ).get_occ
        if args.mom_style == "mom":
            # hf.kernel also calls get_occ for the final convergence check.
            def live_occ(mo_energy, mo_coeff):
                nonlocal selector
                selected = selector(mo_energy, mo_coeff)
                selector = addons.mom_occ_(mfu, mo_coeff, selected).get_occ
                mfu.get_occ = live_occ
                return selected

            mfu.get_occ = live_occ
        e1 = float(mfu.kernel(dm))
        if not mfu.converged or not e1 > e0:
            raise RuntimeError("excited UHF failed to converge or collapsed")
        out.update(mom_style=args.mom_style, ground_converged=ground.converged,
                   ao_labels=mol.ao_labels(), mo_occ=mfu.mo_occ.tolist(),
                   mo_energy=mfu.mo_energy.tolist(), density=mfu.make_rdm1().tolist())
        if args.lowdin:
            from tools.pin_charges_oracle import lowdin_populations

            q, spin, *_ = lowdin_populations(mfu)
            ground_q, ground_spin, *_ = lowdin_populations(ground)
            out.update(lowdin_charge=q.tolist(), lowdin_spin=spin.tolist(),
                       charge_sum=float(q.sum()), spin_sum=float(spin.sum()),
                       ground_charge=ground_q.tolist(), ground_spin=ground_spin.tolist())
        de_ha = e1 - e0
        out["e_ground_ha"] = e0
        out["e_excited_ha"] = e1
        out["delta_e_ha"] = de_ha
        out["delta_e_ev"] = de_ha * _HA_TO_EV
        out["from_mo"] = from_mo
        out["to_mo"] = to_mo
        out["nocc"] = nocc
        out["nmo"] = nmo
        out["converged"] = bool(mfu.converged)
        if hasattr(mfu, "spin_square"):
            ss, mult = mfu.spin_square()
            out["s2"] = float(ss)
            out["multiplicity"] = float(mult)
        out["oracle"] = f"pyscf_scf_addons_mom_occ_{args.mom_style}"
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if m == "g0w0":
        # Spectral (frequency-exact) G0W0 with dRPA screening — PySCF
        # gw.gw_exact.GWExact twin of Atomiverse G0W0<RHF>::run(). HF density via
        # RKS(xc='hf') (gw_exact asserts a DFT mean-field object).
        # Local import keeps `np` bound even though later branches also
        # `import numpy as np` (which makes np function-local in Python).
        from unittest.mock import patch

        import numpy as np
        from pyscf.gw import gw_exact
        from pyscf import tdscf as tdscf_mod

        mf = dft.RKS(mol)
        mf.xc = "hf"
        mf.conv_tol = args.conv_tol
        e = float(mf.kernel())
        if not mf.converged:
            raise RuntimeError("GWExact requires converged HF orbitals")
        nocc = int(mol.nelectron // 2)
        nvir = int(mf.mo_coeff.shape[1] - nocc)
        td = tdscf_mod.dRPA(mf)
        requested = nocc * nvir
        if requested <= 0:
            raise ValueError("GWExact needs occupied and virtual orbitals")
        td.nstates = requested
        td.verbose = 0
        td.kernel()
        if (len(td.e) != requested or len(td.xy) != requested
                or np.size(td.converged) != requested or not np.all(td.converged)):
            raise RuntimeError("Incomplete direct-RPA spectrum")
        ge = gw_exact.GWExact(mf, tdmf=td)
        ge.eta = 1e-8
        ge.linearized = False
        ge.verbose = 0
        ge.kernel()
        if not ge.converged:
            raise RuntimeError("Stock GWExact failed, refusing reference energies")
        out["stock_qp_energy_ha"] = ge.mo_energy.tolist()
        residuals = []
        newton = gw_exact.newton

        def strict_root(func, x0, *, tol, maxiter):
            # Evaluate PySCF's own quasiparticle equation at each returned root.
            out["stock_root_tol"] = tol
            out["root_maxiter"] = maxiter
            root = newton(func, x0, tol=1e-8, maxiter=maxiter)
            residuals.append(float(abs(func(root))))
            return root

        with patch.object(gw_exact, "newton", strict_root):
            ge.kernel()
        if (not ge.converged or len(residuals) != nocc + nvir
                or not np.all(np.asarray(residuals) < 1e-8)):
            raise RuntimeError("GWExact root failure or excessive residual")
        out.update(scf_converged=bool(mf.converged), drpa_converged=bool(np.all(td.converged)),
                   gw_converged=bool(ge.converged), requested_states=requested,
                   returned_states=len(td.e), eta_ha=ge.eta, linearized=ge.linearized,
                   root_tol_override=1e-8, root_residuals_ha=residuals)
        qp = np.asarray(ge.mo_energy, dtype=float)
        homo = nocc - 1
        lumo = nocc
        gap_ha = float(qp[lumo] - qp[homo])
        out["e_tot_ha"] = e
        out["converged"] = bool(mf.converged)
        out["eps_hf_ha"] = np.asarray(mf.mo_energy, dtype=float).tolist()
        out["qp_energy_ha"] = qp.tolist()
        out["qp_homo_ha"] = float(qp[homo])
        out["qp_lumo_ha"] = float(qp[lumo])
        out["gap_ha"] = gap_ha
        out["gap_ev"] = gap_ha * _HA_TO_EV
        out["ip_ev"] = float(-qp[homo] * _HA_TO_EV)
        out["ea_ev"] = float(qp[lumo] * _HA_TO_EV)
        out["drpa_omega_ha"] = np.asarray(td.e, dtype=float).tolist()
        # AC companion (default gw.GW on RHF) for near-twin comparison only.
        try:
            from pyscf import gw as gw_mod

            mf_rhf = scf.RHF(mol)
            mf_rhf.conv_tol = args.conv_tol
            mf_rhf.kernel()
            gac = gw_mod.GW(mf_rhf)
            gac.verbose = 0
            gac.kernel()
            qac = np.asarray(gac.mo_energy, dtype=float)
            out["qp_ac_ha"] = qac.tolist()
            out["gap_ac_ev"] = float((qac[lumo] - qac[homo]) * _HA_TO_EV)
        except Exception as ac_err:  # pragma: no cover — optional twin
            out["ac_error"] = str(ac_err)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("converged", True) else 1

    if m == "dhf":
        # pyscf.scf.dhf.DHF. Docstring geometry is --geom h2-1A (1.0 Angstrom).
        mol = _mol(args.geom, args.basis, args.charge, args.spin, False)
        out["cart"] = False
        out["geom"] = args.geom
        out["basis"] = args.basis
        out["nao_2c"] = int(mol.nao_2c())
        mf = scf.DHF(mol)
        mf.conv_tol = args.conv_tol
        e = float(mf.kernel())
        out["e_tot_ha"] = e
        out["converged"] = bool(mf.converged)
        out["cycles"] = int(mf.cycles)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if mf.converged else 1

    if m == "rhf":
        mf = scf.RHF(mol)
    elif m in ("uhf", "uhf-tda", "ump2", "sf-tda", "sf-tddft"):
        mf = scf.UHF(mol)
    elif m in ("rohf", "romp2"):
        mf = scf.ROHF(mol)
    elif m in ("rks", "rks-tda", "rks-tddft"):
        mf = dft.RKS(mol)
        mf.xc = args.xc
        out["xc"] = args.xc
        if restricted_response:
            mf.grids.level = 3
            mf.small_rho_cutoff = 0
            out.update(grid_level=mf.grids.level, radial=mf.grids.radi_method.__name__,
                       partition=mf.grids.radii_adjust.__name__, prune=mf.grids.prune.__name__,
                       small_rho_cutoff=mf.small_rho_cutoff,
                       atomic_numbers=mol.atom_charges().tolist(),
                       xyz_angstrom=mol.atom_coords(unit="Angstrom").tolist())
    elif m == "b2plyp":
        # Grimme B2PLYP double hybrid (JCP 124, 034108 (2006)):
        #   a_x = 0.53 HF, (1-a_x) B88, (1-a_c) LYP, a_c = 0.27 PT2/MP2.
        # Hosted libxc often lacks the named B2PLYP composite; compose the
        # hybrid-KS part explicitly and scale MP2 by a_c offline.
        mf = dft.RKS(mol)
        mf.xc = "0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP"
        out["xc"] = mf.xc
        out["a_x"] = 0.53
        out["a_c"] = 0.27
    elif m in ("uks", "uks-tda", "uks-tddft"):
        mf = dft.UKS(mol)
        mf.xc = args.xc
        out["xc"] = args.xc
    elif m == "roks":
        mf = dft.ROKS(mol)
        mf.xc = args.xc
        out["xc"] = args.xc
    elif m == "mp4":
        # Closed-shell RMP4(SDTQ). PySCF 2.x has no mp.MP4 — exact intermediate-
        # normalization RSPT through order 4 on the full determinant basis built
        # from PySCF RHF MOs + ao2mo ERIs (H₂/STO-3G product gate; C(2 nmo, ne)
        # must stay tiny). Algebraic spin-orbital SDTQ residual form matches.
        from pyscf import ao2mo
        from itertools import combinations
        import numpy as np

        m2 = mp.MP2(mf).run()
        C = np.asarray(mf.mo_coeff)
        eps = np.asarray(mf.mo_energy)
        nmo = C.shape[1]
        ndocc = mol.nelectron // 2
        nocc_so = 2 * ndocc
        nso = 2 * nmo
        if nso > 12 or nocc_so > 6:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "mp4 pin: determinant RSPT limited to tiny "
                        "spaces (nso<=12, nocc_so<=6); use algebraic path",
                    }
                )
            )
            return 2
        eri_chem = ao2mo.restore(1, ao2mo.full(mol, C), nmo)
        h_ao = mf.get_hcore()
        h_mo = C.T @ h_ao @ C
        h_so = np.zeros((nso, nso))
        for p in range(nmo):
            for q in range(nmo):
                h_so[2 * p, 2 * q] = h_mo[p, q]
                h_so[2 * p + 1, 2 * q + 1] = h_mo[p, q]
        # Antisym <pq||rs>
        Vaa = np.zeros((nso, nso, nso, nso))
        for p in range(nso):
            for q in range(nso):
                for r in range(nso):
                    for s in range(nso):
                        val = 0.0
                        if (p % 2) == (r % 2) and (q % 2) == (s % 2):
                            val += eri_chem[p // 2, r // 2, q // 2, s // 2]
                        if (p % 2) == (s % 2) and (q % 2) == (r % 2):
                            val -= eri_chem[p // 2, s // 2, q // 2, r // 2]
                        Vaa[p, q, r, s] = val
        eso = np.repeat(eps, 2)
        dets = list(combinations(range(nso), nocc_so))
        nd = len(dets)
        iref = dets.index(tuple(range(nocc_so)))

        def phase_exc(di, holes, particles):
            orb = list(di)
            phase = 1
            for h in holes:
                pos = orb.index(h)
                phase *= (-1) ** pos
                orb.pop(pos)
            for p_ in particles:
                n_before = sum(1 for o in orb if o < p_)
                phase *= (-1) ** n_before
                orb.append(p_)
                orb.sort()
            return phase

        def H_me(d1, d2):
            s1, s2 = set(d1), set(d2)
            only1 = sorted(s1 - s2)
            only2 = sorted(s2 - s1)
            n = len(only1)
            if n > 2:
                return 0.0
            if n == 0:
                e_ = sum(h_so[i, i] for i in d1)
                for i in d1:
                    for j in d1:
                        e_ += 0.5 * Vaa[i, j, i, j]
                return e_
            if n == 1:
                h, p_ = only1[0], only2[0]
                ph = phase_exc(d1, [h], [p_])
                common = sorted(s1 & s2)
                val = h_so[h, p_] + sum(Vaa[h, k, p_, k] for k in common)
                return ph * val
            i, j = only1
            a, b = only2
            ph = phase_exc(d1, [i, j], [a, b])
            return ph * Vaa[i, j, a, b]

        H = np.array([[H_me(d1, d2) for d2 in dets] for d1 in dets])
        H0 = np.diag([sum(eso[p_] for p_ in d) for d in dets])
        Vmat = H - H0
        E0 = H0[iref, iref]
        E1 = Vmat[iref, iref]
        Psi0 = np.zeros(nd)
        Psi0[iref] = 1.0

        def R0(vec):
            out = np.zeros_like(vec)
            for i in range(nd):
                if i != iref:
                    out[i] = vec[i] / (E0 - H0[i, i])
            return out

        Psi1 = R0(Vmat @ Psi0)
        e2 = float(Psi0 @ Vmat @ Psi1)
        Psi2 = R0(Vmat @ Psi1 - E1 * Psi1 - e2 * Psi0)
        e3 = float(Psi0 @ Vmat @ Psi2)
        Psi3 = R0(Vmat @ Psi2 - E1 * Psi2 - e2 * Psi1 - e3 * Psi0)
        e4 = float(Psi0 @ Vmat @ Psi3)
        e_corr = e2 + e3 + e4
        out["e_hf_ha"] = float(e)
        out["e_corr_mp2_ha"] = e2
        out["e_corr_mp3_ha"] = e3
        out["e_corr_mp4_ha"] = e4
        out["e_corr_ha"] = e_corr
        out["e_tot_mp4_ha"] = float(e) + e_corr
        out["e_corr_mp2_pyscf_ha"] = float(m2.e_corr)
        out["oracle"] = "rspt4_det_on_pyscf_rhf_ao2mo"
    elif m == "eom-sf-ccsd":
        # Spin-flip EOM-CCSD on UHF → UCCSD (PySCF eomsf_ccsd).
        import numpy as _np

        mycc = pyscf_cc.UCCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        e_corr, _t1, _t2 = mycc.kernel()
        e_eom, _v = mycc.eomsf_ccsd(nroots=args.nstates)
        e_eom = _np.atleast_1d(_np.asarray(e_eom, dtype=float))
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(e_corr)
        out["e_tot_ccsd_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(mycc.e_tot)
        out["ccsd_converged"] = bool(mycc.converged)
        out["omega_ha"] = e_eom.tolist()
        out["omega_ev"] = (e_eom * _HA_TO_EV).tolist()
        out["omega0_ev"] = float(e_eom[0] * _HA_TO_EV)
        out["nstates"] = int(args.nstates)
        out["sf_channel"] = "eomsf_ccsd"
    else:
        # tda / tdhf / mp2 / mp3 / ccsd / cc2 ground state: RHF
        mf = scf.RHF(mol)


    if args.pcm:
        if m not in ("rhf", "uhf", "rohf", "rks", "uks", "roks"):
            print(
                json.dumps(
                    {
                        "error": f"--pcm not supported for method {m!r}",
                    },
                    indent=2,
                )
            )
            return 2
        mf = mf.PCM()
        mf.with_solvent.method = args.pcm_method
        mf.with_solvent.eps = args.pcm_eps
        mf.with_solvent.vdw_scale = args.pcm_scale
        mf.with_solvent.lebedev_order = args.pcm_lebedev_order
        out["pcm"] = {
            "method": args.pcm_method,
            "eps": args.pcm_eps,
            "vdw_scale": args.pcm_scale,
            "lebedev_order": args.pcm_lebedev_order,
        }

    if args.x2c:
        if m not in ("rhf", "uhf", "rohf", "rks", "uks", "roks"):
            print(json.dumps({"ok": False, "error": f"--x2c is not supported for method {m!r}"}))
            return 2
        mf = mf.x2c1e()
        mf.with_x2c.xuncontract = False
        out["x2c"] = "sfx2c1e"
        out["xuncontract"] = False

    if args.cc2_diis is not None:
        if m != "cc2":
            p.error("--[no-]cc2-diis requires cc2")
        mf.init_guess = "1e"
        mf.conv_tol_grad = 1e-8
        mf.max_cycle = 200
        mf.diis_space = 8
    if m in ("eom-ip-ccsd", "eom-ea-ccsd"):
        mf.conv_tol_grad = 1e-10
        mf.max_cycle = 300
    if m == "uhf-tda":
        mf.init_guess = "minao"
        mf.conv_tol_grad = 1e-10
        mf.max_cycle = 200
        if h32:
            # The orthonormal commutator contains both vo and ov blocks.
            mf.conv_tol_grad = min(mf.conv_tol_grad, args.conv_tol) / 2**0.5
            mf.conv_check = False
    if args.rks_grid_diagnostics:
        if dft.libxc.xc_type(mf.xc) != "LDA":
            p.error("--rks-grid-diagnostics requires an LDA functional")
        mf.grids.level = 3
        mf.small_rho_cutoff = 0.0
        mf.init_guess = "minao"
        mf.conv_tol_grad = 1e-8
        mf.max_cycle = 200
        mf.damp = 0.0
        mf.diis_space = 8
        mf.diis_start_cycle = 1
    mf.conv_tol = args.conv_tol
    if args.breaksym_mix:
        mf.init_guess = "1e"
        mf.init_guess_breaksym = "mix"
    if m in ("ump2", "uhf", "uks", "tda"):
        mf.set(**controls)
        out.update(controls)
    chain = m == "tdhf" and args.geom in ("water-chain20", "water-chain24", "water-chain26")
    if chain:
        mf.conv_tol_grad = 1e-12
        mf.max_cycle = 200
    e = mf.kernel()
    if chain:
        out.update(conv_tol_grad=mf.conv_tol_grad, max_cycle=mf.max_cycle, cycles=mf.cycles)
    if m in ("uhf", "uks"):
        if not mf.converged:
            raise RuntimeError(f"{m} did not converge")
        out.update(iterations=mf.cycles, init_guess=mf.init_guess, breaksym=mf.init_guess_breaksym)
    if args.rks_grid_diagnostics:
        if not mf.converged:
            raise RuntimeError("RKS did not converge")
        import numpy as np

        def integrate(dm):
            count, exc, vxc = mf._numint.nr_rks(mol, mf.grids, mf.xc, dm)
            return dict(
                density=dm.tolist(),
                ngrid=float(count),
                exc_ha=float(exc),
                vxc_ha=vxc.tolist(),
            )

        rho = np.array([0.0, 1e-16, 1e-15, 1e-14, 1e-10, 0.01, 0.5, 10.0])
        eps, potential = dft.libxc.eval_xc(mf.xc, rho, deriv=1)[:2]
        out.update(
            libxc=dft.libxc.libxc_version(),
            grid=dict(
                level=mf.grids.level,
                points=mf.grids.weights.size,
                radial=mf.grids.radi_method.__name__,
                prune=mf.grids.prune.__name__,
                partition=mf.grids.becke_scheme.__name__,
                radii_adjust=mf.grids.radii_adjust.__name__,
                small_rho_cutoff=mf.small_rho_cutoff,
            ),
            init_guess=mf.init_guess,
            conv_tol_grad=mf.conv_tol_grad,
            max_cycle=mf.max_cycle,
            damping=mf.damp,
            diis_space=mf.diis_space,
            diis_start_cycle=mf.diis_start_cycle,
            final=integrate(mf.make_rdm1()),
            minao=integrate(mf.get_init_guess(key="minao")),
            points=dict(
                rho_bohr3=rho.tolist(),
                energy_density=(rho * eps).tolist(),
                vrho_ha=potential[0].tolist(),
            ),
        )
    out["e_tot_ha"] = float(e)
    out["converged"] = bool(mf.converged)
    if args.pcm and hasattr(mf, "with_solvent"):
        out["e_solvent_ha"] = float(getattr(mf.with_solvent, "e", 0.0) or 0.0)

    if m in ("rohf", "roks", "uks", "uks-tda", "uks-tddft", "uhf", "ump2", "romp2", "sf-tda", "sf-tddft") and hasattr(
        mf, "spin_square"
    ):
        ss, mult = mf.spin_square()
        out["s2"] = float(ss)
        out["multiplicity"] = float(mult)

    if args.grad and m in ("rhf", "uhf", "rohf", "rks", "uks", "roks"):
        g = mf.nuc_grad_method().kernel()
        out["grad_ha_bohr"] = g.tolist()

    if m == "direct-rpa":
        import numpy as np
        from pyscf import ao2mo, tdscf
        from pyscf.gw.rpa import RPA
        from scipy.linalg import cholesky

        if not mf.converged or mol.spin or args.frozen:
            raise ValueError(
                "direct RPA requires converged all-electron closed-shell RHF"
            )
        co = mf.mo_coeff[:, mf.mo_occ == 2]
        cv = mf.mo_coeff[:, mf.mo_occ == 0]
        nov = co.shape[1] * cv.shape[1]
        if not nov:
            raise ValueError("empty occupied-virtual space")

        # tdscf/rks.py dRPA removes exchange only from the response.
        response = tdscf.dRPA(mf.to_rks(xc="HF"))
        response.conv_tol = args.conv_tol
        omega, _ = response.kernel(nstates=nov)
        if (
            omega.size != nov
            or not np.all(response.converged)
            or not np.all(np.isfinite(omega))
            or np.any(omega <= 0)
        ):
            raise RuntimeError("incomplete or unstable direct RPA spectrum")
        a, _ = response.get_ab()
        trace = float(np.trace(a.reshape(nov, nov)))
        plasmon = 0.5 * (float(omega.sum()) - trace)

        # mp/dfmp2.py accepts exact ovL factors, bypassing auxiliary fitting.
        ovov = ao2mo.general(mol, (co, cv, co, cv), compact=False).reshape(nov, nov)
        factor = cholesky(ovov, lower=True)
        np.testing.assert_allclose(factor @ factor.T, ovov, atol=1e-12, rtol=0)
        rpa = RPA(mf)
        eris = rpa.ao2mo(ovL=factor)
        grids = {}
        nw = 40
        previous = None
        while nw <= 2560:
            corr = float(rpa.kernel(eris=eris, nw=nw))
            grids[nw] = corr
            if nw >= 160 and abs(corr - previous) <= 1e-10:
                break
            previous = corr
            nw *= 2
        else:
            raise RuntimeError(f"unconverged RPA quadrature: {grids}")
        if not abs(corr - plasmon) <= 1e-9:
            raise RuntimeError(
                f"RPA quadrature {corr} disagrees with plasmon {plasmon}"
            )
        out.update(
            e_rhf_ha=float(e),
            e_corr_ha=corr,
            e_tot_ha=float(e) + corr,
            omega_ha=omega.tolist(),
            tr_A_ha=trace,
            plasmon_ha=plasmon,
            roots_converged=response.converged.tolist(),
            quadrature_ha=grids,
        )
    elif m == "mp2":
        m2 = mp.MP2(mf).run()
        out["e_corr_ha"] = float(m2.e_corr)
        out["e_tot_mp2_ha"] = float(m2.e_tot)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        if args.grad:
            g = m2.nuc_grad_method().kernel()
            out["grad_ha_bohr"] = g.tolist()
    elif m == "mp2-fc":
        # Frozen-core RMP2: freeze lowest N occupied MOs (default 1 = O 1s on H2O).
        n_frozen = 1 if args.frozen is None else int(args.frozen)
        m2 = mp.MP2(mf, frozen=n_frozen).run()
        out["frozen"] = n_frozen
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(m2.e_corr)
        out["e_tot_mp2_ha"] = float(m2.e_tot)
    elif m == "scs-mp2":
        # Spin-component-scaled MP2 (Grimme, JCP 118, 9095 (2003)):
        # E_corr^SCS = (1/3) E_SS + 1.2 E_OS on the RHF-MP2 spin channels.
        m2 = mp.MP2(mf).run()
        out["e_hf_ha"] = float(e)
        out["e_corr_mp2_ha"] = float(m2.e_corr)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        out["e_corr_ha"] = float(m2.emp2_scs)
        out["e_tot_mp2_ha"] = float(m2.e_tot_scs)
        out["c_os"] = 1.2
        out["c_ss"] = 1.0 / 3.0
    elif m == "sos-mp2":
        # Scaled-opposite-spin MP2 (Jung et al., JCP 121, 9793 (2004)):
        # E_corr^SOS = 1.3 E_OS + 0 * E_SS (opposite-spin only).
        # PySCF has no emp2_sos property; scale the RMP2 OS channel offline.
        m2 = mp.MP2(mf).run()
        c_os, c_ss = 1.3, 0.0
        e_corr_sos = c_os * float(m2.e_corr_os) + c_ss * float(m2.e_corr_ss)
        out["e_hf_ha"] = float(e)
        out["e_corr_mp2_ha"] = float(m2.e_corr)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        out["e_corr_ha"] = e_corr_sos
        out["e_tot_mp2_ha"] = float(e) + e_corr_sos
        out["c_os"] = c_os
        out["c_ss"] = c_ss
    elif m == "mp3":
        if __package__:
            from .mp3 import rmp3_corrections
        else:
            from mp3 import rmp3_corrections

        m2 = mp.MP2(mf).run()
        try:
            e2, e3 = rmp3_corrections(mf)
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2
        e_corr = e2 + e3
        out["e_hf_ha"] = float(e)
        out["e_corr_mp2_ha"] = e2
        out["e_corr_mp3_ha"] = e3
        out["e_corr_ha"] = e_corr
        out["e_tot_mp3_ha"] = float(e) + e_corr
        out["e_corr_mp2_pyscf_ha"] = float(m2.e_corr)
        out["oracle"] = "szabo_psi4numpy_on_pyscf_rhf_ao2mo"
    elif m == "ump2":
        if not mf.converged:
            print(json.dumps({**out, "ok": False, "error": "UHF did not converge"}))
            return 1
        # Explicit UMP2 on the UHF reference (triplet O2, etc.).
        m2 = mp.UMP2(mf).run()
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(m2.e_corr)
        out["e_tot_mp2_ha"] = float(m2.e_tot)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        if hasattr(mf, "spin_square"):
            ss, mult = mf.spin_square()
            out["s2"] = float(ss)
            out["multiplicity"] = float(mult)
        if args.grad:
            g = m2.nuc_grad_method().kernel()
            out["grad_ha_bohr"] = g.tolist()
    elif m == "romp2":
        if not mf.converged:
            raise RuntimeError("ROHF did not converge")
        # Match the archived 2.14 diagonal spin-Fock denominators. Newer
        # PySCF defaults to iterative amplitudes for noncanonical orbitals.
        m2 = mp.UMP2(mf)
        if hasattr(m2, "exclude_t1"):
            default = mp.UMP2(mf)
            default.kernel(with_t2=False)
            out["default_ump2_corr_ha"] = float(default.e_corr)
            out["default_ump2_total_ha"] = float(default.e_tot)
            m2.exclude_t1 = True
        out["denominators"] = "diagonal spin Fock"
        out["exclude_t1"] = getattr(m2, "exclude_t1", None)
        m2.kernel(with_t2=False)
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(m2.e_corr)
        out["e_tot_mp2_ha"] = float(m2.e_tot)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        if hasattr(mf, "spin_square"):
            ss, mult = mf.spin_square()
            out["s2"] = float(ss)
            out["multiplicity"] = float(mult)
    elif m in ("uhf-tda", "tda", "tdhf", "rks-tda", "rks-tddft", "uks-tda", "uks-tddft"):
        import numpy as np

        # rks-tda: hybrid/pure TDDFT-TDA on the KS reference (exact-exchange
        # kernel for hybrids via PySCF's Casida A matrix).
        # rks-tddft / uks-tddft: full RPA TDDFT (Casida A,B) — tdscf.TDDFT, not TDA.
        # uks-tda: open-shell spin-conserving TDA on a UKS reference
        # (PySCF tdscf.TDA on dft.UKS; no closed-shell singlet/triplet split).
        if m == "uhf-tda":
            if not mf.converged or not np.isfinite(e):
                raise RuntimeError("UHF did not converge")
            td = tdscf.uhf.TDA(mf)
            td.conv_tol = 1e-10
            td.max_cycle = 200
            td.positive_eig_threshold = 1e-3
        elif m == "tdhf":
            td = tdscf.TDHF(mf)
        elif m in ("rks-tddft", "uks-tddft"):
            td = tdscf.TDDFT(mf)
        else:
            td = tdscf.TDA(mf)
        td.nstates = args.nstates
        if restricted_response:
            if not mf.converged or not np.isfinite(e):
                raise RuntimeError("Invalid restricted reference")
            td.singlet = args.channel != "triplet"
            if args.td_conv_tol is not None:
                td.conv_tol = args.td_conv_tol
            if args.td_max_cycle is not None:
                td.max_cycle = args.td_max_cycle
            out.update(
                channel=args.channel or "singlet",
                nstates=args.nstates,
                td_conv_tol=td.conv_tol,
                td_max_cycle=td.max_cycle,
            )
        if m == "rks-tda" or chain:
            # Davidson tests squared norms. Keep independent corrections
            # through the requested residual tolerance.
            td.lindep = min(td.lindep, (td.conv_tol * 1e-3) ** 2)
            out["td_lindep"] = td.lindep
        if m in ("rks-tda", "rks-tddft"):
            out.update(scf_cycles=mf.cycles, grid_points=len(mf.grids.weights))
        if m == "tdhf" and args.geom == "znh2":
            # Span all pairs initially to resolve the nearly degenerate singlets.
            nocc = mol.nelectron // 2
            td.kernel(x0=td.get_init_guess(mf, nocc * (mol.nao - nocc)))
        else:
            td.kernel()
        if m == "uhf-tda":
            if not len(td.e) or not all(td.converged):
                raise RuntimeError("UHF-TDA roots did not converge")
            out.update(
                nstates=args.nstates, positive_roots=len(td.e),
                nelec=mol.nelec, mo_coeff=mf.mo_coeff.tolist(),
                mo_occ=mf.mo_occ.tolist(), overlap=mf.get_ovlp().tolist(),
            )
            if h32:
                if mol.nelec != (16, 15) or not np.array_equal(
                    mf.mo_occ, np.arange(32) < np.array([[16], [15]])
                ):
                    raise RuntimeError("Invalid H32+ occupations")
                out.update(
                    scf_cycles=mf.cycles, conv_tol_grad=mf.conv_tol_grad,
                    td_conv_tol=td.conv_tol, max_cycle=mf.max_cycle,
                )
            else:
                out["transition_dipole_au"] = td.transition_dipole().tolist()
            if not h32 or args.amplitudes:
                out["amplitudes"] = [[spin.tolist() for spin in x] for x, _ in td.xy]
        if restricted_response or h32:
            if (
                len(td.e) != args.nstates
                or len(td.converged) != args.nstates
                or not all(td.converged)
                or not np.isfinite(td.e).all()
                or np.any(td.e <= 0)
                or np.any(np.diff(td.e) < 0)
            ):
                raise RuntimeError(
                    f"Invalid response roots: {td.e}, converged={td.converged}"
                )
            out["transition_dipole_au"] = td.transition_dipole().tolist()
        if m == "tdhf":
            # PySCF normalizes to 1/2. Apply its channel-specific H directly
            # and transform the lower (negative) block to P,Q residuals.
            vind, _ = tdscf.rhf.gen_tdhf_operation(mf, singlet=td.singlet)
            xy = np.sqrt(2.0) * np.asarray(td.xy).reshape(td.nstates, -1)
            x, y = np.split(xy, 2, axis=1)
            residual = vind(xy) - td.e[:, None] * xy
            upper, lower = np.split(residual, 2, axis=1)
            norm = np.linalg.norm(residual, axis=1)
            out.update(
                metric=np.sum(x**2 - y**2, axis=1).tolist(),
                residual_plus_ha=np.linalg.norm(upper - lower, axis=1).tolist(),
                residual_minus_ha=np.linalg.norm(upper + lower, axis=1).tolist(),
                residual_ha=norm.tolist(),
                scaled_residual_ha=(norm / np.linalg.norm(xy, axis=1)).tolist(),
            )
        out["excitation_ha"] = [float(x) for x in td.e]
        out["excitation_ev"] = [float(x) * _HA_TO_EV for x in td.e]
        if hasattr(td, "converged"):
            out["td_converged"] = [bool(c) for c in td.converged]
        if hasattr(td, "oscillator_strength"):
            out["oscillator_strength"] = [float(x) for x in td.oscillator_strength()]
        if restricted_response or h32:
            for key, shape in (
                ("transition_dipole_au", (args.nstates, 3)),
                ("oscillator_strength", (args.nstates,)),
            ):
                if np.shape(out[key]) != shape or not np.isfinite(out[key]).all():
                    raise RuntimeError(f"Invalid response {key}")
        if m == "tda" and args.grad:
            grad = td.nuc_grad_method()
            if args.cphf_conv_tol is not None:
                grad.cphf_conv_tol = args.cphf_conv_tol
            if args.cphf_max_cycle is not None:
                grad.cphf_max_cycle = args.cphf_max_cycle
            from pyscf import lib

            # PySCF 2.15.1 cphf.solve_nos1 floors the squared Krylov
            # cutoff at machine epsilon, above tight residual targets.
            krylov = lib.krylov
            residuals = {}

            def checked_krylov(aop, b, **kwargs):
                tol = kwargs["tol"]
                kwargs["lindep"] = min(kwargs["lindep"], tol**2 * 1e-4)
                x = krylov(aop, b, **kwargs)
                residual = float(np.linalg.norm(aop(x) + x - b))
                if not residual <= tol:
                    raise RuntimeError(f"CPHF residual {residual} exceeds {tol}")
                residuals[state] = residual
                return x

            gradients = {}
            for state in args.td_grad_states:
                if not 1 <= state <= len(td.e) or (
                    state == len(td.e) < mf.mol.nelectron // 2 * (mf.mo_coeff.shape[1] - mf.mol.nelectron // 2)
                ):
                    raise ValueError("Request the selected root and its neighbors")
                if np.count_nonzero(abs(td.e - td.e[state - 1]) < 1e-6) != 1:
                    raise ValueError(f"Unresolved TDA state {state}")
                with lib.temporary_env(lib, krylov=checked_krylov):
                    g = grad.kernel(state=state)
                if g.shape != (mol.natm, 3) or not np.isfinite(g).all():
                    raise RuntimeError("Invalid TDA gradient")
                gradients[state] = g.tolist()
            out.update(total_gradients_ha_bohr=gradients, cphf_residuals=residuals, scf_cycles=mf.cycles,
                       cphf_conv_tol=grad.cphf_conv_tol, cphf_max_cycle=grad.cphf_max_cycle,
                       symbols=[mol.atom_symbol(i) for i in range(mol.natm)],
                       positions_angstrom=mol.atom_coords(unit="Angstrom").tolist())
    elif m in ("uhf", "ump2", "sf-tda", "sf-tddft"):
        mf = scf.UHF(mol)
    elif m in ("sf-tda", "sf-tddft"):
        # Collinear spin-flip response (Shao, Head-Gordon, Krylov JCP 118, 4807
        # (2003)). PySCF mainline has no product SF-TDA/SF-RPA; build the
        # Ms-decreasing singles block with PySCF UHF MOs + ao2mo.
        # A_ia,jb = δ_ij δ_ab (ε_a^min - ε_i^maj) - (ij|ab)
        # B_ia,jb = -(ib|aj)   (full SF-RPA only; TDA drops B)
        from pyscf import ao2mo
        import numpy as np

        mo_a, mo_b = mf.mo_coeff
        ea, eb = mf.mo_energy
        occa, occb = mf.mo_occ
        oa = np.where(occa > 0)[0]
        va = np.where(occa == 0)[0]
        ob = np.where(occb > 0)[0]
        vb = np.where(occb == 0)[0]
        alpha_to_beta = len(oa) >= len(ob)
        if alpha_to_beta:
            o_idx, v_idx = oa, vb
            e_o, e_v = ea, eb
            Co, Cv = mo_a[:, oa], mo_b[:, vb]
            out["sf_channel"] = "alpha_to_beta"
        else:
            o_idx, v_idx = ob, va
            e_o, e_v = eb, ea
            Co, Cv = mo_b[:, ob], mo_a[:, va]
            out["sf_channel"] = "beta_to_alpha"
        no, nv = len(o_idx), len(v_idx)
        nov = no * nv
        nstates = min(args.nstates, nov)
        ijab = ao2mo.general(mol, (Co, Co, Cv, Cv), compact=False).reshape(
            no, no, nv, nv
        )
        A = np.zeros((nov, nov))
        for i in range(no):
            for a in range(nv):
                p = i * nv + a
                A[p, p] = e_v[v_idx[a]] - e_o[o_idx[i]]
                for j in range(no):
                    for b in range(nv):
                        q = j * nv + b
                        A[p, q] -= ijab[i, j, a, b]
        A = 0.5 * (A + A.T)
        if m == "sf-tda":
            w = np.linalg.eigvalsh(A)
            out["n_ov"] = int(nov)
            out["excitation_ha"] = [float(x) for x in w[:nstates]]
            out["excitation_ev"] = [float(x) * _HA_TO_EV for x in w[:nstates]]
        else:
            # Full SF-RPA: non-Hermitian [[A,B],[-B,-A]] (positive real ω).
            ibaj = ao2mo.general(mol, (Co, Cv, Cv, Co), compact=False).reshape(
                no, nv, nv, no
            )
            B = np.zeros((nov, nov))
            for i in range(no):
                for a in range(nv):
                    p = i * nv + a
                    for j in range(no):
                        for b in range(nv):
                            q = j * nv + b
                            B[p, q] -= ibaj[i, b, a, j]
            B = 0.5 * (B + B.T)
            M = np.block([[A, B], [-B, -A]])
            w = np.linalg.eigvals(M)
            pos = sorted(
                [
                    float(wi.real)
                    for wi in w
                    if wi.real > 1e-8 and abs(wi.imag) <= 1e-8
                ]
            )
            out["n_ov"] = int(nov)
            out["a_minus_b_min"] = float(np.linalg.eigvalsh(A - B)[0])
            out["excitation_ha"] = pos[:nstates]
            out["excitation_ev"] = [x * _HA_TO_EV for x in pos[:nstates]]
    elif m == "cisd":
        # CIS(D): Head-Gordon et al., Chem. Phys. Lett. 219, 21 (1994).
        # PySCF has no product CIS(D); evaluate spin-orbital eqs. (8)/(13)/(14)
        # on pyscf.tdscf.TDA amplitudes + MO ERIs (offline pin only).
        from pyscf import ao2mo
        import numpy as np

        td = tdscf.TDA(mf)
        td.nstates = args.nstates
        td.conv_tol = min(args.conv_tol, 1e-10)
        td.kernel()
        eps = mf.mo_energy
        C = mf.mo_coeff
        nmo = C.shape[1]
        nocc = mol.nelectron // 2
        nvir = nmo - nocc
        eri_mo = ao2mo.restore(1, ao2mo.full(mf._eri, C), nmo)
        occ_so = [(i, 0) for i in range(nocc)] + [(i, 1) for i in range(nocc)]
        vir_so = [(a, 0) for a in range(nocc, nmo)] + [
            (a, 1) for a in range(nocc, nmo)
        ]
        nso_o, nso_v = len(occ_so), len(vir_so)

        def so_eri(p, q, r, s):
            (P, sp), (Q, sq), (R, sr), (S, ss) = p, q, r, s
            val = 0.0
            if sp == sr and sq == ss:
                val += eri_mo[P, R, Q, S]
            if sp == ss and sq == sr:
                val -= eri_mo[P, S, Q, R]
            return val

        a_amp = np.zeros((nso_o, nso_o, nso_v, nso_v))
        for ii, i in enumerate(occ_so):
            for jj, j in enumerate(occ_so):
                for aa, a in enumerate(vir_so):
                    for bb, b in enumerate(vir_so):
                        denom = (
                            eps[a[0]] + eps[b[0]] - eps[i[0]] - eps[j[0]]
                        )
                        a_amp[ii, jj, aa, bb] = -so_eri(a, b, i, j) / denom

        roots = []
        for s in range(args.nstates):
            X = td.xy[s][0]
            bvec = np.zeros((nso_o, nso_v))
            for i in range(nocc):
                for a in range(nvir):
                    bvec[i, a] = X[i, a]
                    bvec[nocc + i, nvir + a] = X[i, a]
            omega = float(td.e[s])
            u = np.zeros((nso_o, nso_o, nso_v, nso_v))
            for ii, i in enumerate(occ_so):
                for jj, j in enumerate(occ_so):
                    for aa, a in enumerate(vir_so):
                        for bb, bv in enumerate(vir_so):
                            ssum = 0.0
                            for cc, c in enumerate(vir_so):
                                ssum += so_eri(a, bv, c, j) * bvec[ii, cc]
                                ssum -= so_eri(a, bv, c, i) * bvec[jj, cc]
                            for kk, k in enumerate(occ_so):
                                ssum += so_eri(k, a, i, j) * bvec[kk, bb]
                                ssum -= so_eri(k, bv, i, j) * bvec[kk, aa]
                            u[ii, jj, aa, bb] = ssum
            V = 0.0
            for ii, i in enumerate(occ_so):
                for jj, j in enumerate(occ_so):
                    for aa, a in enumerate(vir_so):
                        for bb, bv in enumerate(vir_so):
                            denom = (
                                eps[a[0]]
                                + eps[bv[0]]
                                - eps[i[0]]
                                - eps[j[0]]
                                - omega
                            )
                            V += u[ii, jj, aa, bb] ** 2 / denom
            V *= -0.25
            v = np.zeros((nso_o, nso_v))
            for ii in range(nso_o):
                for aa in range(nso_v):
                    ssum = 0.0
                    for jj in range(nso_o):
                        for kk in range(nso_o):
                            for bb in range(nso_v):
                                for cc in range(nso_v):
                                    jklbc = so_eri(
                                        occ_so[jj],
                                        occ_so[kk],
                                        vir_so[bb],
                                        vir_so[cc],
                                    )
                                    ssum += jklbc * (
                                        bvec[ii, bb] * a_amp[jj, kk, cc, aa]
                                        + bvec[jj, aa] * a_amp[ii, kk, cc, bb]
                                        + 2.0
                                        * bvec[jj, bb]
                                        * a_amp[ii, kk, aa, cc]
                                    )
                    v[ii, aa] = 0.5 * ssum
            U = float(np.sum(bvec * v))
            roots.append(
                {
                    "cis_ha": omega,
                    "cis_ev": omega * _HA_TO_EV,
                    "U_ha": U,
                    "V_ha": V,
                    "corr_ha": U + V,
                    "cisd_ha": omega + U + V,
                    "cisd_ev": (omega + U + V) * _HA_TO_EV,
                }
            )
        out["roots"] = roots
        out["excitation_cis_ev"] = [r["cis_ev"] for r in roots]
        out["excitation_cisd_ev"] = [r["cisd_ev"] for r in roots]
        if hasattr(td, "converged"):
            out["td_converged"] = [bool(c) for c in td.converged]
    elif m in ("adc2", "adc2x"):
        # Singlet EE, with first-order doubles interactions for ADC(2)-x.
        import io
        import re

        import numpy as np
        from pyscf import adc as pyscf_adc

        if not mf.converged or not np.isfinite(e):
            raise RuntimeError("Invalid RHF reference")
        if args.nstates < 1:
            p.error("--nstates must be positive")
        myadc = pyscf_adc.ADC(mf)
        myadc.method = "adc(2)" if m == "adc2" else "adc(2)-x"
        myadc.method_type = "ee"
        myadc.conv_tol = min(args.conv_tol, 1e-10)
        myadc.stdout = log = io.StringIO()
        myadc.verbose = pyscf.lib.logger.INFO
        e_adc, vectors, _, _ = myadc.kernel(nroots=args.nstates)
        flags = re.findall(r"conv = (True|False)", log.getvalue())
        if (
            len(e_adc) != args.nstates
            or flags != ["True"] * args.nstates
            or not np.isfinite(e_adc).all()
            or not np.isfinite(vectors).all()
            or not np.isfinite(myadc.e_corr)
        ):
            raise RuntimeError(log.getvalue())
        out.update(
            nstates=args.nstates,
            adc_converged=True,
            adc_conv_tol=myadc.conv_tol,
            tol_residual=myadc.tol_residual,
        )
        out["e_corr_mp2_ha"] = float(myadc.e_corr)
        out["excitation_ha"] = [float(x) for x in e_adc]
        out["excitation_ev"] = [float(x) * _HA_TO_EV for x in e_adc]
        out["s1_ha"] = float(e_adc[0])
        out["s1_ev"] = float(e_adc[0]) * _HA_TO_EV
    elif m == "ccsd":
        # Closed-shell CCSD on the RHF reference (PySCF cc.CCSD).
        # Local import: other branches also re-bind `np`, so use a fresh name.
        import numpy as _np

        mycc = pyscf_cc.CCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        e_corr, t1, t2 = mycc.kernel()
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(e_corr)
        out["e_tot_ccsd_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(mycc.e_tot)
        out["ccsd_converged"] = bool(mycc.converged)
        t1a = _np.asarray(t1).ravel()
        t2a = _np.asarray(t2).ravel()
        out["t1_norm"] = float(_np.sqrt(t1a.dot(t1a)))
        out["t2_norm"] = float(_np.sqrt(t2a.dot(t2a)))
        if args.grad:
            g = mycc.nuc_grad_method().kernel()
            out["grad_ha_bohr"] = _np.asarray(g, dtype=float).tolist()
    elif m == "ccsd-t":
        # Closed-shell CCSD(T): CCSD + non-iterative (T) (PySCF cc.CCSD.ccsd_t).
        import numpy as _np

        if not mf.converged or mol.spin:
            raise ValueError("CCSD(T) requires converged closed-shell RHF")
        mycc = pyscf_cc.CCSD(mf, frozen=args.frozen or 0)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        mycc.conv_tol_normt = 1e-10
        mycc.max_cycle = 100
        e_corr_ccsd, t1, t2 = mycc.kernel()
        if not mycc.converged:
            raise ValueError("CCSD amplitudes did not converge")
        out.update(frozen=mycc.frozen, scf_cycles=mf.cycles, ccsd_cycles=mycc.cycles,
                   ccsd_tol=mycc.conv_tol, norm_tol=mycc.conv_tol_normt)
        e_t = float(mycc.ccsd_t())
        e_corr = float(e_corr_ccsd) + e_t
        out["e_hf_ha"] = float(e)
        out["e_corr_ccsd_ha"] = float(e_corr_ccsd)
        out["e_t_ha"] = e_t
        out["e_corr_ha"] = e_corr
        out["e_tot_ccsd_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(e) + e_corr
        out["ccsd_converged"] = bool(mycc.converged)
        t1a = _np.asarray(t1).ravel()
        t2a = _np.asarray(t2).ravel()
        out["t1_norm"] = float(_np.sqrt(t1a.dot(t1a)))
        out["t2_norm"] = float(_np.sqrt(t2a.dot(t2a)))
    elif m == "eom-ee-ccsd":
        # Singlet EOM-EE-CCSD on closed-shell CCSD (PySCF eomee_ccsd_singlet).
        import numpy as _np

        mycc = pyscf_cc.CCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        e_corr, _t1, _t2 = mycc.kernel()
        e_eom, _v = mycc.eomee_ccsd_singlet(nroots=args.nstates)
        e_eom = _np.atleast_1d(_np.asarray(e_eom, dtype=float))
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(e_corr)
        out["e_tot_ccsd_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(mycc.e_tot)
        out["ccsd_converged"] = bool(mycc.converged)
        out["omega_ha"] = e_eom.tolist()
        out["omega_ev"] = (e_eom * _HA_TO_EV).tolist()
        out["omega0_ev"] = float(e_eom[0] * _HA_TO_EV)
        out["nstates"] = int(args.nstates)
    elif m == "cc2":
        # Closed-shell CC2 (Christiansen 1995). Stock PySCF has no cc.CC2;
        # oracle is rccsd.RCCSD with cc2=True (same as rccsd_slow).
        # Runs after the RHF kernel: the amplitude object needs `mf`.
        import numpy as _np
        from pyscf.cc import rccsd as _rccsd

        mycc = _rccsd.RCCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        mycc.conv_tol_normt = min(args.conv_tol, 1e-10)
        if args.cc2_diis is not None:
            mycc.diis = args.cc2_diis
            mycc.diis_space = 8
            mycc.max_cycle = 100
        mycc.cc2 = True
        e_corr, t1, t2 = mycc.kernel()
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(e_corr)
        out["e_tot_cc2_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(mycc.e_tot)
        out.update(rhf_cycles=mf.cycles, rhf_tol=mf.conv_tol, rhf_tol_grad=mf.conv_tol_grad,
                   rhf_max_cycle=mf.max_cycle, rhf_diis_space=mf.diis_space, rhf_guess=mf.init_guess,
                   cc2_cycles=mycc.cycles, cc2_diis=mycc.diis, cc2_diis_space=mycc.diis_space,
                   cc2_max_cycle=mycc.max_cycle, cc2_tol=mycc.conv_tol, cc2_norm_tol=mycc.conv_tol_normt)
        out["cc2_converged"] = bool(mycc.converged)
        t1a = _np.asarray(t1).ravel()
        t2a = _np.asarray(t2).ravel()
        out["t1_norm"] = float(_np.sqrt(t1a.dot(t1a)))
        out["t2_norm"] = float(_np.sqrt(t2a.dot(t2a)))
        out["oracle"] = "pyscf_cc_rccsd_cc2"
    elif m == "eom-cc2":
        # Singlet EOM-CC2: RCCSD(cc2=True) + eomee_ccsd_singlet (full EE
        # Jacobian at CC2 amplitudes — stock PySCF has no top-level EOMCC2).
        import numpy as _np
        from pyscf.cc import rccsd as _rccsd

        mycc = _rccsd.RCCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        mycc.conv_tol_normt = min(args.conv_tol, 1e-10)
        mycc.cc2 = True
        e_corr, _t1, _t2 = mycc.kernel()
        e_eom, _v = mycc.eomee_ccsd_singlet(nroots=args.nstates)
        e_eom = _np.atleast_1d(_np.asarray(e_eom, dtype=float))
        out["e_hf_ha"] = float(e)
        out["e_corr_ha"] = float(e_corr)
        out["e_tot_cc2_ha"] = float(mycc.e_tot)
        out["e_tot_ha"] = float(mycc.e_tot)
        out["cc2_converged"] = bool(mycc.converged)
        out["omega_ha"] = e_eom.tolist()
        out["omega_ev"] = (e_eom * _HA_TO_EV).tolist()
        out["omega0_ev"] = float(e_eom[0] * _HA_TO_EV)
        out["nstates"] = int(args.nstates)
        out["oracle"] = "pyscf_rccsd_cc2_eomee_singlet"
    elif m in ("eom-ip-ccsd", "eom-ea-ccsd"):
        import numpy as np
        from pyscf.cc import eom_rccsd
        from scipy.linalg import eig

        channel = m.split("-")[1]
        mycc = pyscf_cc.CCSD(mf)
        mycc.conv_tol = min(args.conv_tol, 1e-10)
        mycc.conv_tol_normt = 1e-11
        mycc.max_cycle = 300
        mycc.kernel()
        solver = (eom_rccsd.EOMIP if channel == "ip" else eom_rccsd.EOMEA)(mycc)
        imds = solver.make_imds()
        energies, vectors = solver.kernel(nroots=args.nstates, imds=imds)
        energies = np.atleast_1d(energies)
        vectors = np.atleast_2d(vectors)

        def residual(w, x):
            x = x / np.linalg.norm(x)
            return float(np.linalg.norm(solver.matvec(x, imds) - w * x))

        order = np.argsort(energies)
        out.update(
            iterative_ha=energies[order].tolist(),
            iterative_residual_ha=[residual(energies[i], vectors[i]) for i in order],
            iterative_converged=np.atleast_1d(solver.converged)[order].tolist(),
        )
        # Independent lowest-root selection for small decks, including ties.
        size = solver.vector_size()
        if size <= 512:
            jac = np.column_stack([solver.matvec(x, imds) for x in np.eye(size)])
            values, right = eig(jac)
            real = np.flatnonzero(abs(values.imag) < 1e-12)
            order = real[np.argsort(values.real[real])[:args.nstates]]
            energies, vectors = values.real, right.real.T
        roots = energies[order]
        norms = [residual(energies[i], vectors[i]) for i in order]
        out.update(
            e_hf_ha=float(e), e_corr_ha=float(mycc.e_corr),
            e_tot_ha=float(mycc.e_tot), e_tot_ccsd_ha=float(mycc.e_tot),
            rhf_converged=bool(mf.converged), ccsd_converged=bool(mycc.converged),
            rhf_cycles=mf.cycles, ccsd_cycles=mycc.cycles,
            eom_converged=len(roots) == args.nstates and max(norms) <= 1e-9,
            nstates=args.nstates, actual_count=len(roots), residual_norm_ha=norms,
            dense=bool(size <= 512), angstrom="; ".join(mol.atom.strip().splitlines()),
        )
        for key in (channel, "omega"):
            out[key + "_ha"] = roots.tolist()
            out[key + "_ev"] = (roots * _HA_TO_EV).tolist()
            out[key + "0_ev"] = float(roots[0] * _HA_TO_EV)
    elif m in ("ip-adc2", "ea-adc2"):
        # Strict ADC(2) charged excitations. PySCF reports convergence only in the log.
        import io
        import re

        import numpy as np
        from pyscf import adc as pyscf_adc

        myadc = pyscf_adc.ADC(mf)
        myadc.method = "adc(2)"
        myadc.method_type = "ip" if m == "ip-adc2" else "ea"
        myadc.compute_properties = True
        myadc.approx_trans_moments = False
        if not mf.converged or not np.isfinite(e):
            raise RuntimeError("Invalid RHF reference")
        if args.ncvs is not None:
            if not 1 <= args.ncvs <= np.count_nonzero(mf.mo_occ):
                p.error("--ncvs must be between 1 and the occupied orbital count")
            myadc.ncvs = args.ncvs
        myadc.conv_tol = myadc.tol_residual = 1e-12
        myadc.stdout = log = io.StringIO()
        myadc.verbose = pyscf.lib.logger.INFO
        roots = args.ip_space if args.ip_space is not None else args.nstates
        if not 1 <= args.nstates <= roots:
            p.error("require 1 <= nstates <= IP solve size")
        e_adc, vectors, strengths, _ = myadc.kernel(nroots=roots)
        flags = re.findall(r"conv = (True|False)", log.getvalue())
        if (
            len(e_adc) != roots
            or flags != ["True"] * roots
            or not np.isfinite(e_adc).all()
            or not np.isfinite(vectors).all()
            or not np.isfinite(myadc.e_corr)
        ):
            raise RuntimeError(log.getvalue())
        order = np.argsort(e_adc)[: args.nstates]
        e_adc = e_adc[order]
        out.update(nstates=args.nstates, adc_converged=True)
        out["e_corr_mp2_ha"] = float(myadc.e_corr)
        if m == "ip-adc2":
            out.update(ip_space=roots, ncvs=args.ncvs)
            if args.ncvs:
                # PySCF normalizes the IP vectors in get_properties.
                out["core_weights"] = (abs(vectors[: args.ncvs, order]) ** 2).tolist()
            out["ip_ha"] = [float(x) for x in e_adc]
            out["ip_ev"] = [float(x) * _HA_TO_EV for x in e_adc]
            out["ip1_ha"] = float(e_adc[0])
            out["ip1_ev"] = float(e_adc[0]) * _HA_TO_EV
        else:
            if np.shape(strengths) != (roots,) or not np.isfinite(strengths).all():
                raise RuntimeError("Invalid EA-ADC(2) pole strengths")
            out.update(
                adc_conv_tol=myadc.conv_tol,
                adc_tol_residual=myadc.tol_residual,
                approx_trans_moments=myadc.approx_trans_moments,
                ea_ha=e_adc.tolist(),
                ea_ev=(e_adc * _HA_TO_EV).tolist(),
                ea0_ha=float(e_adc[0]),
                ea0_ev=float(e_adc[0]) * _HA_TO_EV,
                spec_factor=strengths[order].tolist(),
            )
    elif m == "fci":
        from math import comb

        import numpy as np
        from pyscf import ao2mo
        from pyscf.fci import direct_spin1

        if args.spin or not mf.converged:
            raise ValueError("FCI requires a converged closed-shell RHF reference")
        coeff = mf.mo_coeff
        norb = coeff.shape[1]
        sector = mol.nelec
        shape = tuple(comb(norb, n) for n in sector)
        if norb > 14 or shape[0] * shape[1] > 2000:
            raise ValueError("FCI pin exceeds 14 orbitals or 2000 determinants")
        h1 = coeff.T @ mf.get_hcore() @ coeff
        eri = ao2mo.kernel(mol, coeff)
        solver = direct_spin1.FCISolver(mol)
        solver.conv_tol = 1e-12
        solver.conv_tol_residual = 1e-11
        solver.davidson_only = args.davidson
        solver.pspace_size = 0 if args.davidson else shape[0] * shape[1]
        nuclear = mol.energy_nuc()
        total, ci = solver.kernel(h1, eri, norb, sector, ecore=nuclear)
        if not solver.converged or ci.shape != shape:
            raise RuntimeError("FCI failed to converge in the complete sector")
        packed = direct_spin1.absorb_h1e(h1, eri, norb, sector, 0.5)
        hc = direct_spin1.contract_2e(packed, ci, norb, sector)
        norm = np.linalg.norm(ci)
        residual = np.linalg.norm(hc - (total - nuclear) * ci) / norm
        traces = [float(dm.trace()) for dm in direct_spin1.make_rdm1s(ci, norb, sector)]
        if not (
            residual <= 1e-10
            and abs(norm - 1) <= 1e-10
            and np.allclose(traces, sector, atol=1e-10, rtol=0)
        ):
            raise RuntimeError(f"Invalid CI state: {norm=}, {residual=}, {traces=}")
        out.update(
            norb=norb,
            sector=sector,
            shape=ci.shape,
            dimension=ci.size,
            norm=float(norm),
            spin_traces=traces,
            residual_ha=float(residual),
            fci_converged=bool(solver.converged),
            davidson=args.davidson,
            e_fci_ha=float(total),
            e_corr_ha=float(total - e),
        )
    elif m == "casci":
        # Closed-shell CASCI on the RHF reference (PySCF mcscf.CASCI).
        from pyscf import mcscf

        ncas = int(args.ncas)
        nelecas = int(args.nelecas)
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.kernel()
        out["e_hf_ha"] = float(e)
        out["ncas"] = ncas
        out["nelecas"] = nelecas
        out["e_casci_ha"] = float(mc.e_tot)
        out["e_tot_ha"] = float(mc.e_tot)
        out["e_corr_ha"] = float(mc.e_tot) - float(e)
        out["e_cas_ha"] = float(mc.e_cas)
    elif m == "casscf":
        # Closed-shell CASSCF on the RHF reference (PySCF mcscf.CASSCF).
        from pyscf import mcscf

        ncas = int(args.ncas)
        nelecas = int(args.nelecas)
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = float(args.conv_tol)
        e_mc = mc.kernel()[0]
        out["e_hf_ha"] = float(e)
        out["ncas"] = ncas
        out["nelecas"] = nelecas
        out["ncore"] = int(mc.ncore)
        out["e_casscf_ha"] = float(e_mc)
        out["e_tot_ha"] = float(e_mc)
        out["e_corr_ha"] = float(e_mc) - float(e)
        out["casscf_converged"] = bool(mc.converged)
        out["e_cas_ha"] = float(mc.e_cas)
    elif m == "nevpt2":
        # Strongly contracted NEVPT2 on CASSCF (PySCF mrpt.NEVPT).
        from pyscf import mcscf, mrpt

        ncas = int(args.ncas)
        nelecas = int(args.nelecas)
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = float(args.conv_tol)
        e_mc = mc.kernel()[0]
        nev = mrpt.NEVPT(mc)
        e_pt2 = float(nev.kernel())
        nmo = int(mc.mo_coeff.shape[1])
        ncore = int(mc.ncore)
        out["e_hf_ha"] = float(e)
        out["ncas"] = ncas
        out["nelecas"] = nelecas
        out["ncore"] = ncore
        out["nvirt"] = nmo - ncore - ncas
        out["e_casscf_ha"] = float(e_mc)
        out["e_corr_ha"] = e_pt2  # PT2 vs CASSCF (PySCF NEVPT.e_corr)
        out["e_tot_ha"] = float(e_mc) + e_pt2
        out["e_corr_vs_hf_ha"] = float(e_mc) + e_pt2 - float(e)
        out["casscf_converged"] = bool(mc.converged)
        out["nevpt2_converged"] = bool(nev.converged)
    elif m == "b2plyp":
        # Double-hybrid total energy: E_KS + a_c * E_MP2 on the KS orbitals.
        m2 = mp.MP2(mf).run()
        a_c = 0.27
        e_corr_pt2 = a_c * float(m2.e_corr)
        out["e_ks_ha"] = float(e)
        out["e_corr_mp2_ha"] = float(m2.e_corr)
        out["e_corr_ss_ha"] = float(m2.e_corr_ss)
        out["e_corr_os_ha"] = float(m2.e_corr_os)
        out["e_corr_pt2_ha"] = e_corr_pt2
        out["e_corr_ha"] = e_corr_pt2
        out["e_tot_ha"] = float(e) + e_corr_pt2
        out["a_c"] = a_c
        out["a_x"] = 0.53

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("converged", True) else 1


if __name__ == "__main__":
    sys.exit(main())
