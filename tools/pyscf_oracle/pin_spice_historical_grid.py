#!/usr/bin/env python3
"""Offline historical-grid transplant/response audit, with zero SCF solves.

Uses Psi4 cubature.cc transplants in spice_historical_controls.py and calls
PySCF 2.15.1 gen_grid.get_partition/grad.rks.grids_response_becke directly
(Apache-2.0). Finite differences remain measurements, never tail bounds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pin_spice_reference_settings import make_mol
from spice_historical_controls import (BS_RADII, historical_radial,
                                       historical_partition, sha256)
from qualify_spice_reference_subset import difference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).parent
    parser.add_argument('--pins',type=Path,default=root/'pins/spice_reference_subset.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from pyscf.dft import gen_grid, radi
    from pyscf.grad import rks
    pins=json.loads(args.pins.read_text())
    import pyscf
    site=Path(pyscf.__file__).parent
    result=dict(schema_version=1,pins_sha256=sha256(args.pins),generator_sha256=sha256(__file__),
        molecule_builder_sha256=sha256(root/'pin_spice_reference_settings.py'),
        pyscf_version=pyscf.__version__, pyscf_source_sha256={
            name:sha256(site/name) for name in ('dft/gen_grid.py','dft/radi.py','grad/rks.py')},
        controls_sha256=sha256(root/'spice_historical_controls.py'),
        native_evaluation=False,scf_solves=0,historical_angular_orientation='pending',
        derivative_remainder_bound=None,records=[])
    for record in pins['records']:
        mol=make_mol(record,record['spice']['conformations']['value'])
        grids=gen_grid.Grids(mol)
        grids.atom_grid=(75,302)
        grids.prune=None
        grids.radi_method=historical_radial
        grids.atomic_radii=BS_RADII
        grids.radii_adjust=radi.treutler_atomic_radii_adjust
        grids.becke_scheme=gen_grid.original_becke
        table=grids.gen_atomic_grids(mol,grids.atom_grid,grids.radi_method,grids.level,grids.prune)
        coords,weights=gen_grid.get_partition(mol,table,grids.radii_adjust,grids.atomic_radii,
                                              grids.becke_scheme,concat=False)
        responses=list(rks.grids_response_becke(grids))
        nuclei=mol.atom_coords()
        row=dict(source_group=record['source_group'],conformer_index=record['conformer_index'],parents=[])
        for parent,(points,w) in enumerate(zip(coords,weights)):
            local,vol=table[mol.atom_symbol(parent)]
            expected=vol*historical_partition(record['atomic_numbers'],nuclei,points)[parent]
            grpoints,grweights,derivatives=responses[parent]
            if difference(points,grpoints) != 0:
                raise ValueError('Energy/gradient grid coordinate mismatch')
            eligible=np.flatnonzero((np.linalg.norm(local,axis=1)>.5)&
                                    (np.linalg.norm(local,axis=1)<3.)&(np.abs(w)>1e-10))
            sample=eligible[np.linspace(0,len(eligible)-1,24,dtype=int)]
            p=points[sample]
            v=vol[sample]
            steps=[]
            for step in (2e-5,1e-5):
                finite=np.zeros_like(derivatives[:,:,sample])
                for atom in range(mol.natm):
                    for axis in range(3):
                        plus,minus=nuclei.copy(),nuclei.copy()
                        plus[atom,axis]+=step
                        minus[atom,axis]-=step
                        pp,pm=p.copy(),p.copy()
                        if atom==parent:
                            pp[:,axis]+=step
                            pm[:,axis]-=step
                        wp=v*historical_partition(record['atomic_numbers'],plus,pp)[parent]
                        wm=v*historical_partition(record['atomic_numbers'],minus,pm)[parent]
                        finite[atom,axis]=(wp-wm)/(2*step)
                residual=finite-derivatives[:,:,sample]
                steps.append(dict(step_bohr=step,signed_residual=residual.tolist(),
                                  component_max_abs=np.max(np.abs(residual),axis=2).tolist()))
            row['parents'].append(dict(parent=parent,sample_indices=sample.tolist(),
                historical_vs_energy_weight_max_abs=difference(expected,w),
                energy_vs_response_weight_max_abs=difference(w,grweights),
                analytic_response=derivatives[:,:,sample].tolist(),finite_differences=steps))
        result['records'].append(row)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(records=len(result['records']),scf_solves=0,
        maximum_partition_weight_difference=max(p['historical_vs_energy_weight_max_abs']
            for r in result['records'] for p in r['parents']),
        maximum_moving_weight_fd_difference=max(np.max(p['finite_differences'][1]['component_max_abs'])
            for r in result['records'] for p in r['parents'])),indent=2))


if __name__=='__main__':
    main()
