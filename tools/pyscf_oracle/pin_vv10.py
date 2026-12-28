"""Print molecular WB97M and WB97M-V reference energies and potential probes."""

import json
from pathlib import Path

import pyscf
from pyscf import dft, gto

atoms = json.loads(
    (Path(__file__).parent / "pins/gaussian_complete_water.json").read_text()
)["geometry"]
for charge in (0, 1):
    m = gto.M(
        atom=atoms,
        unit="Bohr",
        basis="def2-tzvppd",
        cart=False,
        charge=charge,
        spin=charge,
        verbose=0,
    )
    for enabled in (False, True):
        f = (dft.UKS if charge else dft.RKS)(m)
        f.xc = "wb97m-v"
        f.nlc = "" if enabled else 0
        f.disp = None
        f.small_rho_cutoff = 0
        f.conv_tol, f.conv_tol_grad, f.max_cycle = 1e-12, 1e-8, 200
        f.grids.level, f.grids.alignment = 3, 1
        f.grids.build(sort_grids=False)
        f.nlcgrids = f.grids
        assert bool(f.do_nlc()) == enabled
        e = f.kernel()
        assert f.converged
        dm = f.make_rdm1()
        if charge:
            dm = dm.sum(axis=0)
        ni = dft.numint.NumInt()
        en = 0.0
        probes = []
        if enabled:
            _, en, v = ni.nr_nlc_vxc(m, f.nlcgrids, f.xc, dm)
            probes = [float(v[0, 0]), float((v * dm).sum())]
        print(
            json.dumps(
                dict(
                    pyscf=pyscf.__version__,
                    libxc=dft.libxc.libxc_version(),
                    charge=charge,
                    nlc=enabled,
                    coeff=str(ni.nlc_coeff(f.xc)),
                    points=len(f.grids.weights),
                    cycles=f.cycles,
                    total_Ha=float(e),
                    nlc_Ha=float(en),
                    potential_probes=probes,
                )
            ),
            flush=True,
        )
