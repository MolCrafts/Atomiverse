"""Compare one combined derivative request with a validated QE capture."""

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys


def compare(binary, source, output):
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
    run = subprocess.run([binary], input=controls + geometry, capture_output=True, text=True)
    (output / f'{name}.log').write_text(run.stdout + run.stderr)
    result = dict(case=name, passed=False, exit=run.returncode)
    if run.returncode:
        result['error'] = run.stderr[-250:]
        return result
    lines = run.stdout.splitlines()
    values, = [list(map(float, line.split()[1:])) for line in lines if line.startswith('ANALYTIC ')]
    energy, magnetization, empty = values[:3]
    forces, stress = values[3:-6], values[-6:]
    samples = [list(map(float, line.split()[1:])) for line in lines if line.startswith('FD ')]
    blocks = [line.split()[1:] for line in lines if line.startswith('BLOCK ')]
    if len(samples) != 2 or len(blocks) != 2 * mesh**3:
        raise ValueError('incomplete deformation or band sweep')
    def error(actual, expected):
        return max(abs(left - right) for left, right in zip(actual, expected, strict=True))
    occupation_error = 0.
    for index, spin, weight, *occupations in blocks:
        state = pin['states'][int(index)]
        if abs(float(weight) - state['weight']) > 1e-12:
            raise ValueError('k weight mismatch')
        expected = state['occupations'][int(spin)*bands:(int(spin)+1)*bands]
        if not occupations and kind == 'fixed' and spin == '1':
            occupations = [0.] * bands
        occupation_error = max(occupation_error, error(map(float, occupations), expected))
    result.update(analytic=True, energy_ha=abs(energy - pin['energy_ha']),
                  force_ha_bohr=error(forces, sum(pin['forces_ha_bohr'], [])),
                  stress_ev_ang3=error(stress, pin['stress_voigt_ev_ang3']),
                  fd_ev_ang3=[error(stress, sample[1:]) for sample in samples],
                  occupation_error=occupation_error, empty=bool(empty),
                  spin_error=abs(magnetization - (pin['populations'][0] - pin['populations'][1])))
    result['passed'] = (all(map(math.isfinite, values)) and result['energy_ha'] <= 1e-5
                        and result['force_ha_bohr'] <= 1e-4 and result['stress_ev_ang3'] <= 2e-3
                        and max(result['fd_ev_ang3']) <= 2e-3 and result['spin_error'] <= 1e-4
                        and occupation_error <= 1e-4 and bool(empty) == (pin['populations'][1] == 0))
    return result


if __name__ == '__main__':
    record = compare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(record, allow_nan=False), flush=True)
    sys.exit(not record['passed'])
