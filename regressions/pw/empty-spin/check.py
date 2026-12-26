"""Compare public and combined derivative requests with a validated QE capture."""

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path


def read_case(source):
    pin = json.loads(source.read_text())
    name = pin['case']
    deck = source.with_name('input.in').read_text()
    if hashlib.sha256(deck.encode()).hexdigest() != pin['input_sha256']:
        raise ValueError('input changed since capture')
    atoms = len(pin['forces_ha_bohr'])
    mesh = {1: 1, 8: 2}[len(pin['states'])]
    bands = len(pin['states'][0]['occupations']) // 2
    cutoff = re.search(r'ecutwfc=([\d.]+)', deck)[1]
    filling = re.search(r"smearing='([^']+)'", deck)
    kind = filling[1] if filling else 'fixed'
    width = re.search(r'degauss=([\d.]+)', deck)[1] if filling else 0
    cell, positions = deck.split('CELL_PARAMETERS angstrom\n')[1].split('ATOMIC_POSITIONS angstrom\n')
    geometry = cell + positions.split('K_POINTS')[0].replace('H ', '')
    controls = f'{atoms} {mesh} {bands} {cutoff} {width} {name.split("-")[0]} {kind}\n'
    if pin['fft'] != [72, 72, 72] or pin['populations'][0] <= pin['populations'][1] + 1e-4:
        raise ValueError('unexpected FFT grid or collapsed spin')
    return pin, deck, controls, geometry


def error(actual, expected):
    differences = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
    if not all(map(math.isfinite, differences)):
        raise ValueError('nonfinite comparison')
    return max(differences)


def check_blocks(pin, deck, kind, blocks):
    bands = len(pin['states'][0]['occupations']) // 2
    coverage = {(int(block[0]), int(block[1])) for block in blocks}
    required = {(k, spin) for k in range(len(pin['states'])) for spin in (0, 1)}
    if len(blocks) != len(required) or coverage != required:
        raise ValueError('incomplete band sweep')
    qe_empty = all(f == 0 for state in pin['states'] for f in state['occupations'][bands:])
    signs_match = True
    beta = 0.
    occupation_error = 0.
    for index, spin, weight, kx, ky, kz, npw, *occupations in blocks:
        state = pin['states'][int(index)]
        if error(map(float, [weight, kx, ky, kz]), [state['weight'], *state['crystal']]) > 1e-12:
            raise ValueError('k point or weight mismatch')
        # QE stores only one of each +/-G pair at actual Gamma.
        count = 2 * state['npw'] - 1 if 'K_POINTS gamma' in deck else state['npw']
        if int(npw) != count:
            raise ValueError('wavefunction basis mismatch')
        expected = state['occupations'][int(spin)*bands:(int(spin)+1)*bands]
        if not occupations and kind == 'fixed' and spin == '1':
            occupations = [0.] * bands
        occupations = list(map(float, occupations))
        occupation_error = max(occupation_error, error(occupations, expected))
        signs_match &= all(a * b > 0 for a, b in zip(occupations, expected, strict=True) if b != 0)
        if spin == '1':
            beta += float(weight) * math.fsum(occupations)
    return beta, occupation_error, qe_empty, signs_match


def compare(binary, source, output):
    pin, deck, controls, geometry = read_case(source)
    name = pin['case']
    kind = controls.split()[-1]
    runs = []
    for mode in ('compare', 'fd'):
        run = subprocess.run([binary, mode], input=controls + geometry, capture_output=True, text=True, check=False)
        runs.append(run.stdout)
        if run.returncode:
            break
    stdout = ''.join(runs)
    (output / f'{name}.log').write_text(stdout + run.stderr)
    result = {'case': name, 'passed': False, 'exit': run.returncode}
    if run.returncode:
        result['error'] = run.stderr[-250:]
        return result
    rows = {label: [] for label in ('STRESS', 'FORCES', 'ANALYTIC', 'FD', 'BLOCK')}
    for line in stdout.splitlines():
        label, _, fields = line.partition(' ')
        if label in rows:
            rows[label].append(fields.split())

    def row(label):
        fields, = rows[label]
        return list(map(float, fields))

    stress_energy, *public_stress = row('STRESS')
    force_energy, *public_forces = row('FORCES')
    values = row('ANALYTIC')
    energy, magnetization, empty = values[:3]
    forces, stress = values[3:-6], values[-6:]
    samples = [list(map(float, fields)) for fields in rows['FD']]
    blocks = rows['BLOCK']
    if [sample[0] for sample in samples] != [2e-5, 1e-5]:
        raise ValueError('incomplete deformation sweep')
    beta, occupation_error, qe_empty, _ = check_blocks(pin, deck, kind, blocks)
    if error([stress_energy, force_energy, *public_forces, *public_stress],
             [energy, energy, *forces, *stress]) > 1e-9:
        raise ValueError('public and combined derivatives differ')
    qe_beta = pin['populations'][1]
    if kind == 'mp':
        population_ok = beta < 0 and qe_beta < 0
    elif kind == 'fermi-dirac':
        population_ok = beta > 0 and qe_beta > 0
    else:
        population_ok = beta == qe_beta == 0
    result.update(beta=beta, qe_beta=qe_beta, population_ok=population_ok,
                  analytic=True, energy_ha=abs(energy - pin['energy_ha']),
                  force_ha_bohr=error(forces, (v for row in pin['forces_ha_bohr'] for v in row)),
                  stress_ev_ang3=error(stress, pin['stress_voigt_ev_ang3']),
                  fd_ev_ang3=[error(stress, sample[1:]) for sample in samples],
                  occupation_error=occupation_error, empty=bool(empty),
                  spin_error=abs(magnetization - (pin['populations'][0] - pin['populations'][1])))
    result['passed'] = (all(map(math.isfinite, values)) and result['energy_ha'] <= 1e-5
                        and result['force_ha_bohr'] <= 1e-4 and result['stress_ev_ang3'] <= 2e-3
                        and max(result['fd_ev_ang3']) <= 2e-3 and result['spin_error'] <= 1e-4
                        and population_ok and occupation_error <= 1e-4 and bool(empty) == qe_empty)
    return result


if __name__ == '__main__':
    record = compare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(not record['passed'])
