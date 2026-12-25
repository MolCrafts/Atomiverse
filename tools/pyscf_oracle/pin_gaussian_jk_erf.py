#!/usr/bin/env python3
"""Offline direct spherical spin J/K oracle; no SCF or molecular ERI tensor."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.scf import hf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basis', default='def2-tzvppd')
    p.add_argument('--molecules', nargs='+', default=['H2O', 'H2O+'], choices=['H2O', 'H2O+'])
    p.add_argument('--omega', type=float, default=0.3)
    p.add_argument('--include-zero-beta', action='store_true')
    p.add_argument('--nonsymmetric', action='store_true',
                   help='independent signed AO matrices; use PySCF hermi=0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--libcint-source', type=Path,
                   default=Path('/root/data/dft-loop/oracle-src/libcint-v6.2.0'),
                   help='libcint v6.2.0 source used for provenance hashes')
    a = p.parse_args()
    if not np.isfinite(a.omega) or a.omega <= 0:
        p.error('omega must be finite and positive')
    lib.num_threads(1)
    atoms = [('O', (0., 0., 0.)), ('H', (1.41, 1.09, -.22)), ('H', (-1.28, 1.13, .62))]
    lines = ['// Offline PySCF hf.get_jk; C-order spherical matrices, Hartree.', '#pragma once', '#include <vector>', 'namespace gaussian_jk_erf_pins {', 'struct Case { const char* name; int charge, n; double omega; std::vector<double> pa, pb, j, ka, kb, la, lb; };', 'inline const std::vector<Case> cases = {']
    if a.nonsymmetric:
        lines[0]="// PySCF 2.15.1 pyscf/scf/hf.py get_jk (Apache-2.0), offline hermi=0 pins."
        lines=[line.replace("gaussian_jk_erf_pins", "gaussian_jk_erf_nonsymmetric_pins") for line in lines]
    records = []
    def array(x):
        return '{' + ','.join(format(float(v), '.17g') for v in x.ravel()) + '}'
    panel = [(name, False) for name in a.molecules]
    if "H2O" in a.molecules and not a.nonsymmetric:
        panel.append(("H2O", True))
    for name, restricted in panel:
        charge = int(name.endswith('+'))
        mol = gto.M(atom=atoms, unit='Bohr', basis=a.basis, charge=charge, spin=charge, cart=False, verbose=0)
        # Fixed positive semidefinite AO densities, normalized by Tr(P S).
        # Independent spin shapes populate off-diagonal and diffuse AO entries.
        i = np.arange(mol.nao)[:, None] + 1
        t = np.arange(5)[None, :] + 1
        s = mol.intor_symmetric('int1e_ovlp')
        def density(phase, electrons):
            c = np.sin(i * t * .173 + phase) / np.sqrt(mol.nao)
            d = c @ c.T
            return d * (electrons / np.einsum('ij,ji', d, s))
        pa, pb = density(.2, 5), density(.9, 5-charge)
        if restricted:
            pb = pa.copy()
        if a.nonsymmetric:
            j = np.arange(mol.nao)[None, :] + 1
            pa = np.sin(.31*i+.73*j)/mol.nao
            pb = np.cos(.57*i-.19*j)/mol.nao
        for zero in ([False, True] if a.include_zero_beta and not restricted else [False]):
            beta = np.zeros_like(pb) if zero else pb
            j, _ = hf.get_jk(mol, pa+beta, hermi=0 if a.nonsymmetric else 1, with_k=False)
            _, k = hf.get_jk(mol, np.array([pa, beta]), hermi=0 if a.nonsymmetric else 1, with_j=False)
            _, lr = hf.get_jk(mol, np.array([pa, beta]), hermi=0 if a.nonsymmetric else 1, with_j=False, omega=a.omega)
            label = name + ('-restricted' if restricted else '-zero-beta' if zero else '')
            if a.nonsymmetric:
                label += "-nonsymmetric"
            values = [pa, beta, j, *k, *lr]
            lines.append('{"%s",%d,%d,%.17g,%s},' % (label, charge, mol.nao, a.omega, ','.join(map(array, values))))
            records.append(dict(name=label, charge=charge, spin=charge, atoms_bohr=atoms, basis=mol._basis, ao_labels=mol.ao_labels(), ao_loc=mol.ao_loc_nr().tolist(), density_electrons=[float(np.einsum('ij,ji', d, s)) for d in (pa,beta)]))
    lines += ['};', '}']
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text('\n'.join(lines)+'\n')
    root = Path(pyscf.__file__).parent
    sources = [Path(__file__), Path(hf.__file__), root/'scf/_vhf.py', root/'lib/vhf/nr_direct.c', root/'lib/vhf/nr_direct_dot.c']
    sources += [a.libcint_source / 'src' / name for name in
                ('cint2e.c', 'g2e.c', 'rys_roots.c', 'cart2sph.c')]
    missing = [str(f) for f in sources if not f.is_file()]
    if missing:
        p.error('required oracle sources missing: ' + ', '.join(missing))
    sources += sorted(root.rglob('*.so'))
    metadata = dict(pyscf=pyscf.__version__, command=sys.argv, omega=a.omega, units='Hartree; geometry Bohr; omega Bohr^-1', order='PySCF real spherical, C-order matrices', hermi=0 if a.nonsymmetric else 1, density_recipe=('Pa_ij=sin(.31*(i+1)+.73*(j+1))/nao; Pb_ij=cos(.57*(i+1)-.19*(j+1))/nao' if a.nonsymmetric else 'c_it=sin((i+1)*(t+1)*.173+phase)/sqrt(nao); P=c c^T normalized by Tr(P S); phases .2/.9; restricted control copies alpha to beta'), cases=records, sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources if f.exists()}, output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest())
    a.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')

if __name__ == '__main__':
    main()
