"""Compare public and combined derivative requests with a validated QE capture."""

import hashlib
import json
import math
import re
import subprocess
import sys
from itertools import product
from pathlib import Path


def read_pin(source):
    pin = json.loads(source.read_text())
    name = pin['case']
    deck = source.with_name('input.in').read_text()
    if hashlib.sha256(deck.encode()).hexdigest() != pin['input_sha256']:
        raise ValueError('input changed since capture')
    atoms = len(pin['forces_ha_bohr'])
    mesh = {1: 1, 8: 2}[len(pin['states'])]
    # Both supported meshes are unshifted, last axis fastest.
    certified = source.resolve().parent.parent.name == 'certified'
    ordered = []
    for point in product(range(mesh), repeat=3):
        state, = (row for row in pin['states']
                  if all(abs(math.remainder(x - i / mesh, 1.)) <= 1e-12
                         for x, i in zip(row['crystal'], point, strict=True)))
        if abs(state['weight'] - 1 / mesh**3) > 1e-12:
            raise ValueError('incorrect mesh weight')
        if certified:
            levels = state.get('eigenvalues_ha')
            if (not isinstance(levels, list) or len(levels) != len(state['occupations'])
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in levels)):
                raise ValueError(f'{name} at {point} requires one finite eigenvalue per occupation')
        ordered.append(state)
    pin['states'] = ordered
    bands = len(pin['states'][0]['occupations']) // 2
    cutoff = re.search(r'ecutwfc=([\d.]+)', deck)[1]
    filling = re.search(r"smearing='([^']+)'", deck)
    kind = filling[1] if filling else 'fixed'
    width = re.search(r'degauss=([\d.]+)', deck)[1] if filling else 0
    cell, positions = deck.split('CELL_PARAMETERS angstrom\n')[1].split('ATOMIC_POSITIONS angstrom\n')
    geometry = cell + positions.split('K_POINTS')[0].replace('H ', '')
    # Five vectors collapse the triplet or change the revPBE state on strain.
    depth = 3 if name in ('pbe-mp-pair-mesh-0.04', 'revpbe-mp-atom-mesh-0.025') else 5
    controls = (mesh, bands, float(cutoff), float(width), name.split('-')[0], kind, depth)
    if pin['fft'] != [72, 72, 72] or pin['populations'][0] <= pin['populations'][1] + 1e-4:
        raise ValueError('unexpected FFT grid or collapsed spin')
    return pin, controls, geometry, 'K_POINTS gamma' in deck


def error(actual, expected):
    differences = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
    if not all(map(math.isfinite, differences)):
        raise ValueError('nonfinite comparison')
    return max(differences)


def check_blocks(pin, controls, gamma, blocks):
    mesh, bands, _, _, _, kind, _ = controls
    coverage = {(int(block[0]), int(block[1])) for block in blocks}
    required = {(k, spin) for k in range(mesh**3) for spin in (0, 1)}
    if len(blocks) != len(required) or coverage != required:
        raise ValueError('incomplete band sweep')
    beta = 0.
    minority = []
    signs = True
    occupation_error = 0.
    for index, spin, weight, kx, ky, kz, npw, *occupations in blocks:
        state = pin['states'][int(index)]
        if (abs(float(weight) - state['weight']) > 1e-12
                or any(abs(math.remainder(float(x) - y, 1.)) > 1e-12
                       for x, y in zip((kx, ky, kz), state['crystal'], strict=True))):
            raise ValueError('k point or weight mismatch')
        # QE stores only one of each +/-G pair at actual Gamma.
        count = 2 * state['npw'] - 1 if gamma else state['npw']
        if int(npw) != count:
            raise ValueError('wavefunction basis mismatch')
        expected = state['occupations'][int(spin)*bands:(int(spin)+1)*bands]
        if not occupations and kind == 'fixed' and spin == '1':
            occupations = [0.] * bands
        occupations = list(map(float, occupations))
        occupation_error = max(occupation_error, error(occupations, expected))
        signs &= all((a < 0) == (b < 0) and (a > 0) == (b > 0)
                     for a, b in zip(occupations, expected, strict=True))
        if spin == '1':
            minority.extend(occupations)
            beta += float(weight) * math.fsum(occupations)
    qe_beta = pin['populations'][1]
    qe_minority = [f for state in pin['states'] for f in state['occupations'][bands:]]
    qe_empty = all(f == 0 for f in qe_minority)
    population_ok = ((beta < 0) == (qe_beta < 0) and (beta > 0) == (qe_beta > 0))
    return beta, qe_beta, population_ok, minority, qe_minority, qe_empty, occupation_error, signs


def compare(binary, source):
    pin, controls, geometry, gamma = read_pin(source)
    name = pin['case']
    mesh, bands, _, _, model, kind, depth = controls
    data = ' '.join(map(str, (len(pin['forces_ha_bohr']), *controls))) + '\n' + geometry
    numerical = model != 'lsda' and kind == 'mp'
    witness = 'NUMERICAL' if numerical else 'ANALYTIC'
    runs = []
    for mode in ('numerical' if numerical else 'compare', 'fd'):
        run = subprocess.run([binary, mode], input=data, capture_output=True, text=True, check=False)
        runs.append(run.stdout)
        if run.returncode:
            break
    stdout = ''.join(runs)
    result = {'case': name, 'engine': pin['engine'], 'depth': depth,
              'passed': False, 'exit': run.returncode}
    if run.returncode:
        result['error'] = run.stderr[-250:]
        return result
    rows = {label: [] for label in ('STRESS', 'FORCES', witness, 'RESIDUAL', 'FD', 'BLOCK')}
    for line in stdout.splitlines():
        label, _, fields = line.partition(' ')
        if label in rows:
            rows[label].append(fields.split())

    def row(label):
        fields, = rows[label]
        return list(map(float, fields))

    stress_energy, *public_stress = row('STRESS')
    force_energy, *public_forces = row('FORCES')
    values = row(witness)
    residual, = row('RESIDUAL')
    energy, magnetization, empty = values[:3]
    forces, stress = values[3:-6], values[-6:]
    samples = [list(map(float, fields)) for fields in rows['FD']]
    blocks = rows['BLOCK']
    if error([stress_energy, force_energy, *public_forces, *public_stress],
             [energy, energy, *forces, *stress]) > 1e-9:
        raise ValueError('public and combined derivatives differ')
    if [sample[0] for sample in samples] != [2e-5, 1e-5]:
        raise ValueError('incomplete deformation sweep')
    (beta, qe_beta, population_ok, minority, qe_minority, qe_empty,
     occupation_error, _) = check_blocks(pin, controls, gamma, blocks)
    result.update(beta=beta, qe_beta=qe_beta, population_ok=population_ok,
                  positive=max(minority) > 0, negative=min(minority) < 0,
                  qe_positive=max(qe_minority) > 0, qe_negative=min(qe_minority) < 0,
                  residual_ha=residual, analytic=not numerical, energy_ha=abs(energy - pin['energy_ha']),
                  force_ha_bohr=error(forces, (v for row in pin['forces_ha_bohr'] for v in row)),
                  stress_ev_ang3=error(stress, pin['stress_voigt_ev_ang3']),
                  fd_ev_ang3=[error(stress, sample[1:]) for sample in samples],
                  occupation_error=occupation_error, empty=bool(empty),
                  spin_error=abs(magnetization - (pin['populations'][0] - pin['populations'][1])))
    result['passed'] = (all(map(math.isfinite, values)) and result['energy_ha'] <= 1e-5
                        and result['force_ha_bohr'] <= 1e-4 and result['stress_ev_ang3'] <= 2e-3
                        and max(result['fd_ev_ang3']) <= 2e-3 and result['spin_error'] <= 1e-4
                        and residual <= 1e-10 and population_ok and occupation_error <= 1e-4
                        and bool(empty) == qe_empty and result['positive'] == result['qe_positive']
                        and result['negative'] == result['qe_negative'])
    return result


if __name__ == '__main__':
    record = compare(sys.argv[1], Path(sys.argv[2]))
    print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(not record['passed'])
