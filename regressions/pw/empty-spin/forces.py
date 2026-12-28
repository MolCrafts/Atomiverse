"""Replay one polarized MP1 QE deck through Python forces and a frozen-band witness."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from replay import check_occupations, final_errors, final_passed, hydrogen_cell

from check import check_blocks, error, read_pin


def compare(binary, source):
    pin, controls, geometry, gamma = read_pin(source)
    n = len(pin['forces_ha_bohr'])
    if controls[5] not in ('mp', 'gaussian') or controls[1] != 4:
        raise ValueError('expected four smeared bands per spin')
    rows = np.fromstring(geometry, sep=' ').reshape(-1, 3)
    pw, frame = hydrogen_cell(rows[:3], rows[3:], *controls)
    data = ' '.join(map(str, (n, *controls))) + '\n' + geometry
    # core/unit_constants.h, eV/Å to Ha/Bohr
    forces = np.asarray(pw.forces(frame)).flatten() / 27.211386245988 / 1.8897261245650618
    result = pw.last_result
    final = final_errors(result, pin, controls[1])
    scf_signs, scf_error = check_occupations(result, pin, controls[1], controls[5])
    run = subprocess.run([binary, 'bands'], input=data, text=True,
                         stdout=subprocess.PIPE, check=True)
    lines = run.stdout.splitlines()
    blocks = [line.split()[1:] for line in lines if line.startswith('BLOCK ')]
    (beta, beta_qe, population_ok, _, _, qe_empty,
     occ_error, signs) = check_blocks(pin, controls, gamma, blocks)
    residual, = [float(line.split()[1]) for line in lines if line.startswith('RESIDUAL ')]
    witness, = [line for line in lines if line.startswith('ANALYTIC ')]
    energy, moment, empty, *components = map(float, witness.split()[1:])
    if error([energy, *components], [result.energy_ha, *forces]) > 1e-9:
        raise ValueError('Python and frozen force witness differ')
    alpha_qe, beta_qe = pin['populations']
    spin_error = error([moment, result.magnetization], [alpha_qe - beta_qe] * 2)
    energy_error = abs(result.energy_ha - pin['energy_ha'])
    force_error = error(forces, np.ravel(pin['forces_ha_bohr']))
    passed = (final_passed(final) and result.converged and abs(result.n_elec_occ - n) <= 1e-7
              and energy_error <= 1e-5 and force_error <= 1e-4 and spin_error <= 1e-4
              and scf_signs and scf_error <= 1e-4 and abs(result.n_dn - beta_qe) <= 1e-4
              and occ_error <= 1e-4 and signs and bool(empty) == qe_empty
              and population_ok and residual <= 1e-10)
    return dict(case=pin['case'], engine=pin['engine'], passed=bool(passed),
                converged=result.converged, iterations=result.iterations,
                energy_ha=result.energy_ha, forces_ha_bohr=forces.tolist(),
                electrons=result.n_elec_occ, magnetization=result.magnetization,
                energy_error_ha=energy_error, force_error_ha_bohr=force_error,
                spin_error=spin_error, occupation_error=occ_error, signs=signs,
                scf_beta=result.n_dn, scf_occupation_error=scf_error, scf_signs=scf_signs,
                residual_ha=residual, beta=beta, qe_beta=beta_qe, **final)


if __name__ == '__main__':
    record = compare(sys.argv[1], Path(sys.argv[2]))
    print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(not record['passed'])
