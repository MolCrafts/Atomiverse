#!/usr/bin/env python3
"""Offline independent sensitivity measurements, never inferred SPICE tolerances.

Solve body transplants pin_spice_reference_subset.pin (PySCF 2.15.1
rks.get_veff, grad.rks.get_vxc_full_response, df.df_jk.density_fit and
scf.hf dip/quad contractions). No native ATV output enters this study.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pin_spice_reference_subset import raw_quadrupole
from qualify_spice_reference_subset import difference, QUANTITIES
from spice_historical_controls import sha256
from spice_production import atomic_json

BASE = dict(conv_tol=1e-11, conv_tol_grad=1e-7, direct_scf_tol=1e-13,
            atom_grid=None, auxbasis=None)
PANELS = {
    'baseline': BASE,
    'tight': dict(BASE, conv_tol=1e-13, conv_tol_grad=1e-9, direct_scf_tol=1e-15),
}
for radial, angular in ((75, 302), (99, 590), (150, 974)):
    PANELS[f'unpruned-{radial}-{angular}'] = dict(PANELS['tight'], atom_grid=[radial, angular])
# Explicit historical auxiliary name: never let PySCF choose a different default.
PANELS['df-universal'] = dict(PANELS['unpruned-99-590'], auxbasis='def2-universal-jkfit')
PANELS['df-refined'] = dict(PANELS['unpruned-99-590'], auxbasis='def2-qzvpp-jkfit')


def component_difference(left, right):
    """Signed lane response; reject broadcasting and nonfinite inputs."""
    difference(left, right)
    return (np.asarray(right) - np.asarray(left)).tolist()


def paired_response(rounded, recovered):
    return {q: component_difference(rounded[key], recovered[key])
            for q, (_, key, _) in QUANTITIES.items()}


def convergence_envelope(responses):
    """Finite-sample envelope, explicitly NOT a certified infinite-grid bound."""
    if not responses:
        raise ValueError('Empty sensitivity panel')
    result = {}
    for quantity in QUANTITIES:
        values = [np.asarray(row[quantity]) for row in responses]
        for value in values:
            difference(values[0], value)
        result[quantity] = np.max(np.abs(values), axis=0).tolist()
    return result


def solve(record, xyz, settings):
    import pyscf
    from pyscf import dft, gto
    from pyscf.dft import gen_grid, radi
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    z = record['atomic_numbers']
    xyz = np.asarray(xyz)
    symbols = [gto.mole._symbol(x) for x in z]
    basis = dict.fromkeys(sorted(set(symbols)), 'def2-tzvppd')
    ecp = {s: name for s, name in basis.items() if gto.charge(s) > 36}
    mol = gto.M(atom=list(zip(symbols, xyz)), unit='Bohr', basis=basis,
                ecp=ecp, cart=False, charge=0, spin=0, verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlc = False
    mf.disp = None  # Explicit two-body correction below, exactly once.
    if settings['auxbasis'] is not None:
        mf = mf.density_fit(auxbasis=settings['auxbasis'], only_dfj=False)
    mf.conv_tol = settings['conv_tol']
    mf.conv_tol_grad = settings['conv_tol_grad']
    mf.direct_scf_tol = settings['direct_scf_tol']
    mf.max_cycle = 200
    mf.small_rho_cutoff = 0
    mf.grids.level = 3
    if settings['atom_grid'] is not None:
        mf.grids.atom_grid = tuple(settings['atom_grid'])
    mf.grids.radi_method = radi.treutler_ahlrichs
    mf.grids.prune = gen_grid.nwchem_prune if settings['atom_grid'] is None else None
    mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
    mf.grids.atomic_radii = radi.BRAGG_RADII
    mf.grids.becke_scheme = gen_grid.original_becke
    mf.grids.alignment = 1
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF not converged: {record["source_group"]}/{record["conformer_index"]}')
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    if settings['auxbasis'] is not None:
        gradient.auxbasis_response = True
    grad = gradient.kernel()
    dispersion = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    dm = mf.make_rdm1()
    with mol.with_common_orig((0., 0., 0.)):
        rr = mol.intor_symmetric('int1e_rr', comp=9).reshape(3, 3, -1)
    raw = raw_quadrupole(mol.atom_charges(), xyz, rr, dm)
    dispersion_energy = float(np.asarray(dispersion['energy']).item())
    total_gradient = grad + dispersion['gradient']
    return {'pyscf_version': pyscf.__version__, 'basis_map': basis, 'ecp_map': ecp,
            'nao': mol.nao, 'nelectron': mol.nelectron, 'converged': bool(mf.converged),
            'cycles': mf.cycles, 'scf_energy': float(energy),
            'dispersion_energy': dispersion_energy,
            'total_energy': float(energy + dispersion_energy),
            'gradient': total_gradient.tolist(), 'forces': (-total_gradient).tolist(),
            'scf_dipole': mf.dip_moment(dm=dm, unit='AU', origin=(0., 0., 0.), verbose=0).tolist(),
            'scf_quadrupole_raw': raw.tolist(),
            'scf_quadrupole_traceless_diagnostic': mf.quad_moment(dm=dm, unit='AU', origin=(0., 0., 0.), verbose=0).tolist()}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).parent
    parser.add_argument('--pins', type=Path, default=root / 'pins/spice_reference_subset.json')
    parser.add_argument('--provenance', type=Path, default=root / 'pins/spice_reference_provenance.json')
    parser.add_argument('--panels', nargs='+', choices=tuple(PANELS), default=list(PANELS))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    provenance = json.loads(args.provenance.read_text())
    if provenance['pins_sha256'] != sha256(args.pins):
        raise ValueError('Provenance does not identify pins')
    identities = lambda rows: [(r['source_group'], r['conformer_index']) for r in rows]
    if len(pins['records']) != 14 or identities(pins['records']) != identities(provenance['records']):
        raise ValueError('Expected all 14 matched records in original order')
    import pyscf
    from pyscf import dft
    site = Path(pyscf.__file__).parent
    sources = ['dft/rks.py', 'dft/radi.py', 'dft/gen_grid.py', 'grad/rks.py',
               'df/df_jk.py', 'df/grad/rks.py', 'scf/hf.py', 'dispersion/dftd3.py']
    result = dict(schema_version=1, spice_acceptance='pending', spice_acceptance_bounds=None,
                  input_sha256=dict(pins=sha256(args.pins), provenance=sha256(args.provenance),
                                    generator=sha256(__file__)),
                  pyscf_version=pyscf.__version__, libxc_version=dft.libxc.__version__,
                  source_sha256={name: sha256(site / name) for name in sources},
                  panels={p: PANELS[p] for p in args.panels}, records=[],
                  pending_evidence=['finite-grid tails and radial/partition equivalence',
                                    'historical DF screening and auxiliary-basis equivalence',
                                    'historical XC/ECP/dispersion implementation uncertainty'])
    partial = args.output.with_suffix('.partial.json')
    for record, archive in zip(pins['records'], provenance['records']):
        if len(archive['matches']) != 1:
            raise ValueError('Ambiguous archive match')
        match = archive['matches'][0]
        rounded = record['spice']['conformations']['value']
        recovered = np.asarray(match['molecule']['geometry']).reshape(-1, 3).tolist()
        if difference(np.asarray(recovered) - rounded,
                      match['geometry_rounding_displacement_bohr']) != 0:
            raise ValueError('Changed geometry displacement')
        row = dict(source_group=record['source_group'], conformer_index=record['conformer_index'],
                   panels={})
        result['records'].append(row)
        for panel in args.panels:
            entry = dict(settings=PANELS[panel], status='pending', geometries={})
            row['panels'][panel] = entry
            for label, xyz in (('rounded', rounded), ('recovered', recovered)):
                try:
                    entry['geometries'][label] = solve(record, xyz, PANELS[panel])
                except RuntimeError as error:
                    entry['status'] = 'nonconverged'
                    entry['error'] = str(error)
                    break
            else:
                entry['status'] = 'converged'
                entry['geometry_response'] = paired_response(
                    entry['geometries']['rounded'], entry['geometries']['recovered'])
            atomic_json(partial, result)
            print(f"{row['source_group']}:{row['conformer_index']} {panel} {entry['status']}", flush=True)
    partial.replace(args.output)


if __name__ == '__main__':
    main()
