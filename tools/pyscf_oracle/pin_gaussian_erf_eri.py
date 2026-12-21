#!/usr/bin/env python3
"""Offline def2-TZVPPD shell-quartet oracle; never forms a molecular ERI tensor.

Manifest per molecule: most-contracted and most-diffuse shells for each l,
all 35 angular multisets through f, ssss/pppp/dddd/ffff, spdf and its eight ERI permutations, and off-center
quartets. All components are stored in C order (last shell fastest).
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import math
import sys
import urllib.request
import numpy as np
import pyscf
from pyscf import gto, lib
from pin_def2_tzvppd import CASES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basis', default='def2-tzvppd', choices=['def2-tzvppd'])
    p.add_argument('--molecules', nargs='+', default=['H2O', 'CH3I'], choices=['H2O', 'CH3I'])
    p.add_argument('--omega', nargs='+', type=float, default=[0., .3])
    p.add_argument('--representations', nargs='+', default=['cart', 'sph'], choices=['cart', 'sph'])
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    assert pyscf.__version__ == '2.15.1'
    lib.num_threads(1)
    lines = ['// Generated offline by tools/pyscf_oracle/pin_gaussian_erf_eri.py',
             '// Bohr, Hartree; libcint Cartesian order; spherical real m=-l..l (p=x,y,z).',
             '// Coefficients include libcint radial normalization and s/p angular factors.',
             '#pragma once', '#include <vector>', 'namespace gaussian_erf_pins {',
             'struct Shell { int l; double xyz[3]; std::vector<double> alpha, coeff; };',
             'struct Pin { const char* molecule; int sh[4]; double omega; bool spherical; std::vector<double> values; };']
    sources = {}
    for filename in ['g2e.c', 'cint2e.c', 'rys_roots.c', 'cart2sph.c']:
        url = 'https://raw.githubusercontent.com/sunqm/libcint/v6.2.0/src/' + filename
        sources[url] = hashlib.sha256(urllib.request.urlopen(url).read()).hexdigest()
    shells, pins, metadata = [], [], {}
    def vals(v):
        v = list(np.asarray(v).ravel())
        return '{' + ',\n'.join(','.join(repr(float(x)) for x in v[i:i+4]) for i in range(0, len(v), 4)) + '}'
    for name in a.molecules:
        _, atoms, _ = CASES[0 if name == 'H2O' else 2]
        basis = {s: gto.basis.load(a.basis, s) for s, _ in atoms}
        ecp = {s: row for s in basis if (row := gto.basis.load_ecp(a.basis, s))}
        mol = gto.M(atom=atoms, unit='Bohr', basis=basis, ecp=ecp, verbose=0)
        offset = len(shells)
        manifest = []
        for sh in range(mol.nbas):
            assert mol.bas_nctr(sh) == 1
            l, n = mol.bas_angular(sh), mol.bas_nprim(sh)
            ptr = mol._bas[sh, gto.PTR_COEFF]
            coeff = mol._env[ptr:ptr+n].copy()
            coeff *= math.sqrt((1 if l == 0 else 3)/(4*math.pi)) if l < 2 else 1
            shells.append('{%d,%s,%s,%s}' % (l, vals(mol.atom_coord(mol.bas_atom(sh))), vals(mol.bas_exp(sh)), vals(coeff)))
        groups = [[s for s in range(mol.nbas) if mol.bas_angular(s) == l] for l in range(4)]
        tight = [max(g, key=lambda s: (mol.bas_nprim(s), max(mol.bas_exp(s)))) for g in groups]
        diffuse = [min(g, key=lambda s: min(mol.bas_exp(s))) for g in groups]
        for t, d in zip(tight, diffuse):
            manifest.extend([(t,t,t,t), (d,d,d,d), (t,d,t,d)])
        # Every unordered angular multiset through f, including one-p fast
        # paths and 5/6-root mixed d/f cases. Rotate the centers when possible.
        for angular in itertools.combinations_with_replacement(range(4), 4):
            quartet = []
            for axis, l in enumerate(angular):
                candidates = [s for s in groups[l] if mol.bas_atom(s) == axis % len(atoms)]
                quartet.append(candidates[-1] if candidates else tight[l])
            manifest.append(tuple(quartet))
        q = tuple(tight)
        for pair in [q, (q[2],q[3],q[0],q[1])]:
            for x,y in [pair[:2], pair[1::-1]]:
                for z,w in [pair[2:], pair[:1:-1]]:
                    manifest.append((x,y,z,w))
        manifest += [tuple(diffuse), (tight[3],diffuse[2],tight[1],diffuse[0])]
        # Explicit off-center quartets, including four distinct nuclei where
        # available, and a two-center ffff block (C/I) for nonzero Boys x.
        for l, group in enumerate(groups):
            for atom in range(len(atoms)):
                other = [s for s in group if mol.bas_atom(s) == atom]
                if other:
                    r = min(other, key=lambda s: min(mol.bas_exp(s)))
                    manifest.append((tight[l], r, diffuse[l], r))
        off = []
        for l, atom in enumerate([1, 2, 0, len(atoms)-1]):
            candidates = [s for s in groups[l] if mol.bas_atom(s) == atom]
            off.append(candidates[-1] if candidates else diffuse[l])
        manifest.append(tuple(off))
        manifest = list(dict.fromkeys(manifest))
        metadata[name] = dict(atoms_bohr=atoms, basis=basis, ecp=ecp, bas=mol._bas.tolist(), env=mol._env.tolist(), quartets=manifest)
        for q in manifest:
            for omega in a.omega:
                assert omega >= 0
                with mol.with_range_coulomb(omega):
                    for rep in a.representations:
                        block = mol.intor_by_shell('int2e_'+rep, q)
                        pins.append('{"%s",{%s},%r,%s,%s}' % (name, ','.join(str(s+offset) for s in q), omega, str(rep == 'sph').lower(), vals(block)))
    lines += ['inline const std::vector<Shell> shells = {' + ',\n'.join(shells) + '};', 'inline const std::vector<Pin> pins = {' + ',\n'.join(pins) + '};', '}']
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text('\n'.join(lines)+'\n')
    root = Path(pyscf.__file__).parent
    paths = [Path(__file__), Path(__file__).with_name('pin_def2_tzvppd.py'), root/'gto/mole.py', root/'gto/moleintor.py', root/'lib/deps/include/cint.h'] + list(root.rglob('libcint.so')) + list(root.rglob('libcgto.so'))
    metadata['provenance'] = dict(command=sys.argv, units='Bohr; Hartree', ordering='C-order; libcint cartesian; real spherical m=-l..l with p=x,y,z', normalization='libcint radial env coefficients; multiply s by sqrt(1/(4*pi)), p by sqrt(3/(4*pi)); no d/f angular factor for cartesian', omega_zero='Full Coulomb, not the mathematical zero-erf limit', pyscf=pyscf.__version__, numpy=np.__version__, hashes={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}, upstream_tag='v6.2.0', binary_source_identity='Version matched; exact build source identity unavailable from installed wheel.')
    metadata['provenance']['upstream_sha256'] = sources
    a.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')

if __name__ == '__main__':
    main()
