#!/usr/bin/env python3
"""Offline derivative-2/f-shell grid fixture; no SCF solve or live test oracle."""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto, lib


def main(output=None):
    lib.num_threads(1)
    out = Path(output) if output is not None else Path(__file__).parent / 'pins' / 'gaussian_grid_derivatives'
    out.parent.mkdir(parents=True, exist_ok=True)
    coords = np.array([[.32, -.41, .73], [1.2, .8, -.4], [-.7, .2, .5],
                       [2., -1., .8], [8., -7., 9.], [-14., 12., 11.],
                       [.9, -.6, 1.1]])
    header = ['// Generated offline by pin_gaussian_grid_derivatives.py.',
              '#pragma once', 'namespace gaussian_grid_derivative_pins {']
    def emit(name, a):
        v = np.asarray(a).ravel()
        header.append('inline constexpr double ' + name + '[] = {')
        for i in range(0, len(v), 4):
            header.append('    ' + ', '.join(repr(float(x)) for x in v[i:i+4]) + ',')
        header.append('};')
    emit('coords', coords)
    sources = [Path(inspect.getfile(dft.numint)),
               Path(inspect.getfile(gto)).parent.parent / 'lib/gto/deriv2.c',
               Path(inspect.getfile(gto)).parent.parent / 'lib/gto/grid_ao_drv.c']
    meta = dict(pyscf_version=pyscf.__version__, numpy_version=np.__version__,
                basis='def2-tzvppd', convention='spherical; AO deriv=2: value x y z xx xy xz yy yz zz',
                coordinates=coords.tolist(), units='Bohr; derivatives with respect to grid coordinates',
                density='deterministic symmetric off-diagonal matrices; no SCF',
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, cases=[])
    for z, symbol in [(35, 'Br'), (53, 'I')]:
        mol = gto.M(atom=[(symbol, (.2, -.3, .4))], unit='Bohr', basis='def2-tzvppd',
                    ecp='def2-svp' if z == 53 else {}, spin=1, verbose=0)
        assert max(mol.bas_angular(i) for i in range(mol.nbas)) == 3
        ao = dft.numint.eval_ao(mol, coords, deriv=2)
        n = mol.nao
        u = np.sin(np.arange(n) + .7)
        a = np.diag(np.linspace(-.2, .3, n)) + .013*np.outer(u, u)
        b = -.37*a + np.diag(np.linspace(.01, .04, n))
        dm = np.array([a, b])
        rho = np.array([dft.numint.eval_rho(mol, ao, p, xctype='MGGA', hermi=1, with_lapl=False) for p in dm])
        emit(f'ao{z}', ao.transpose(0, 2, 1))
        emit(f'dm{z}', dm)
        emit(f'rho{z}', rho)
        meta['cases'].append(dict(Z=z, nao=n, ao_labels=mol.ao_labels(),
                                  basis_sha256=hashlib.sha256(json.dumps(mol._basis, sort_keys=True).encode()).hexdigest()))
    header += ['struct Case { int z, n; const double *ao, *dm, *rho; };',
               'inline constexpr Case cases[] = {']
    for c in meta['cases']:
        z = c['Z']
        header.append(f'    {{{z}, {c["nao"]}, ao{z}, dm{z}, rho{z}}},')
    header += ['};', '}']
    out.with_suffix('.h').write_text('\n'.join(header) + '\n')
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
