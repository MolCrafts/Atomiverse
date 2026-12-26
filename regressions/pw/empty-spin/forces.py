"""Replay one polarized MP1 QE deck through Python forces and a frozen-band witness."""

import json
import subprocess
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, PW

from check import check_blocks, error, read_case


def compare(binary, source):
    pin, deck, controls, geometry = read_case(source)
    nat, mesh, bands, cutoff, width, model, kind = controls.split()
    n = int(nat)
    if kind != 'mp' or int(bands) != 4:
        raise ValueError('expected four MP1 bands per spin')
    coordinates = np.fromstring(geometry, sep=' ').reshape(n + 3, 3)
    frame = molpy.Frame()
    frame.meta['units_style'] = 'electronic'
    frame.box = molpy.Box(molpy.core.Cell.matrix(coordinates[:3].T.tolist()))
    atoms = molpy.Block()
    for key, values in zip('xyz', coordinates[3:].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert('mass', np.full(n, 1.008))
    atoms.insert('atomic_number', np.ones(n, dtype=np.uint32))
    frame['atoms'] = atoms
    pw = PW(potentials=[GthPseudopotential(1, 'GTH-PBE-q1')],
            ecut_ry=float(cutoff), k_mesh=int(mesh),
            xc={'pbe': 'PBE', 'pbesol': 'PBEsol'}[model])
    pw.spin_polarized = True
    pw.multiplicity = n + 1
    pw.smearing = 'methfessel_paxton'
    pw.mp_order = 1
    pw.extra_bands = int(bands) - (n + 1) // 2
    pw.degauss = float(width)
    pw.fft_grid = pin['fft']
    pw.mix_beta = .35
    pw.max_iter = 250
    pw.tol = 1e-9
    # core/unit_constants.h, eV/Å to Ha/Bohr
    forces = np.asarray(pw.forces(frame)).flatten() / 27.211386245988 / 1.8897261245650618
    result = pw.last_result
    run = subprocess.run([binary, 'bands'], input=controls + geometry, text=True,
                         stdout=subprocess.PIPE, check=True)
    lines = run.stdout.splitlines()
    blocks = [line.split()[1:] for line in lines if line.startswith('BLOCK ')]
    beta, occ_error, qe_empty, signs = check_blocks(pin, deck, kind, blocks)
    witness, = [line for line in lines if line.startswith('ANALYTIC ')]
    energy, moment, empty, *components = map(float, witness.split()[1:])
    if error([energy, *components], [result.energy_ha, *forces]) > 1e-9:
        raise ValueError('Python and frozen force witness differ')
    alpha_qe, beta_qe = pin['populations']
    spin_error = error([moment, result.magnetization], [alpha_qe - beta_qe] * 2)
    energy_error = abs(result.energy_ha - pin['energy_ha'])
    force_error = error(forces, np.ravel(pin['forces_ha_bohr']))
    passed = (result.converged and abs(result.n_elec_occ - n) <= 1e-7
              and energy_error <= 1e-5 and force_error <= 1e-4 and spin_error <= 1e-4
              and occ_error <= 1e-4 and signs and bool(empty) == qe_empty and beta * beta_qe > 0)
    return dict(case=pin['case'], engine=pin['engine'], passed=bool(passed),
                converged=result.converged, iterations=result.iterations,
                energy_ha=result.energy_ha, forces_ha_bohr=forces.tolist(),
                electrons=result.n_elec_occ, magnetization=result.magnetization,
                energy_error_ha=energy_error, force_error_ha_bohr=force_error,
                spin_error=spin_error, occupation_error=occ_error, signs=signs,
                beta=beta, qe_beta=beta_qe)


if __name__ == '__main__':
    record = compare(sys.argv[1], Path(sys.argv[2]))
    print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(not record['passed'])
