#!/usr/bin/env python3
"""Offline complete SPICE 85856655/0 raw grid and moving response.

PySCF 2.15.1 dft/gen_grid.py, radi.py, grad/rks.py and LebedevGrid.py
(Apache-2.0) supply all numerical values through pin_spice_grid.pin_molecule.
The immutable small pins remain unchanged. Output is parent/radial/retained
ATV Lebedev order (the checked angular permutation); no points are removed.
Raw fixture: gzip little-endian f64 [point,5] (xyz,W,signed volume).
Response fixture: gzip little-endian i64 [point,natm,3], rounded at 1e-13
Bohr^2 (nominal 5e-14 rounding plus binary64 roundoff; gate remains 1e-10).
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import numpy as np
import pyscf
from pyscf import gto
from pyscf.dft import radi
from pin_spice_grid import pin_molecule
from pin_spice_grid_sequence import native_to_pyscf

ROOT = Path(__file__).resolve().parents[2]
SCALE = 10**13


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,required=True)
    args=p.parse_args()
    if pyscf.__version__ != "2.15.1" or not radi.ATOM_SPECIFIC_TREUTLER_GRIDS:
        raise ValueError("requires PySCF 2.15.1 with element-specific Treutler grids")
    source=ROOT/'tools/pyscf_oracle/inputs/wb97m_d3bj_cuda_spice.json'
    record=json.loads(source.read_text())['cases'][0]
    assert record['name']=='spice_85856655_0'
    geometry=[[gto.mole._symbol(z),xyz] for z,xyz in zip(record['atomic_numbers'],record['positions_bohr'])]
    target=ROOT/'tools/pyscf_oracle/inputs/spice_grid_large.json'
    target.write_text(json.dumps({'spice-85856655-0':geometry},indent=2)+'\n')
    prefix=ROOT/'tools/pyscf_oracle/pins/spice_grid_large'
    paths=[prefix.with_suffix('.raw.bin.gz'),prefix.with_suffix('.response.bin.gz')]
    max_rounding=0
    with tempfile.TemporaryFile(dir=args.scratch) as f:
        counts=pin_molecule(f,geometry,3,1e-30)
        f.seek(0)
        natm=struct.unpack('<I',f.read(4))[0]
        f.read(natm*28)
        # gzip mtime=0 makes offline regeneration deterministic.
        with paths[0].open('wb') as fraw,paths[1].open('wb') as fresponse:
            with gzip.GzipFile(filename='',mode='wb',fileobj=fraw,mtime=0,compresslevel=6) as raw, \
                 gzip.GzipFile(filename='',mode='wb',fileobj=fresponse,mtime=0,compresslevel=6) as response:
                for parent in range(natm):
                    ns=struct.unpack('<I',f.read(4))[0]
                    for shell in range(ns):
                        n=struct.unpack('<I',f.read(4))[0]
                        rows=np.frombuffer(f.read(n*(5+natm*3)*8),dtype='<f8').reshape(n,-1)
                        rows=rows[native_to_pyscf(n)]
                        raw.write(rows[:,:5].astype('<f8').tobytes())
                        rounded=np.rint(rows[:,5:]*SCALE).astype('<i8')
                        max_rounding=max(max_rounding,float(np.max(abs(rounded/SCALE-rows[:,5:]))))
                        response.write(rounded.tobytes())
        assert not f.read(1)
    assert max_rounding <= 1e-13
    root=Path(pyscf.__file__).parent
    sources=['dft/gen_grid.py','dft/radi.py','grad/rks.py','dft/LebedevGrid.py','data/radii.py','lib/dft/grid_basis.c']
    metadata=dict(system='spice-85856655-0',pyscf_version=pyscf.__version__,natom=natm,
        geometry_source=str(source.relative_to(ROOT)),geometry_source_sha256=digest(source),
        geometry_file=str(target.relative_to(ROOT)),geometry_sha256=digest(target),
        geometry_provenance='SPICE 2.0.1 HDF5 group 85856655 conformer 0; complete 50 atoms, Bohr',
        order='parent, ascending radial shell, existing ATV Lebedev table sequence',
        raw_format='gzip little-endian f64 [point,5]: xyz,W,signed volume',
        response_format='gzip little-endian i64 [point,atom,xyz] / response_scale',
        response_scale=SCALE,max_response_rounding_bohr2=max_rounding,
        source_sha256={name:digest(root/name) for name in sources},
        settings=json.loads((ROOT/'tests/cpu/scf/data/spice_grid_pyscf_2_15_1.bin.json').read_text())['settings'],
        **counts,files={path.name:digest(path) for path in paths})
    prefix.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__': main()
