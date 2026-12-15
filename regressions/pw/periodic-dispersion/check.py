"""Run from the source root with the standalone public PW consumer."""

import json
import math
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).parent
source = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'pins.jsonl'
pins = [json.loads(line) for line in source.read_text().splitlines()]
if {pin['case'] for pin in pins} != {deck.stem for deck in (root / 'qe-inputs').glob('*.in')}:
    raise ValueError('Incomplete QE pin set')
observed = {}
errors = {}
failed = False
for pin in sorted(pins, key=lambda item: (not item['case'].endswith('-off'), item['case'].endswith('-atm'))):
    name = pin['case']
    deck = (root / 'qe-inputs' / (name + '.in')).read_text()
    cell, sites = deck.split('CELL_PARAMETERS angstrom')[1].split('ATOMIC_POSITIONS angstrom')
    sites = sites.split('K_POINTS')[0].strip()
    count = len(sites.splitlines())
    version = 3 if 'version=3' in deck else 4 if 'version=4' in deck else 0
    atm = int('threebody=.true.' in deck)
    start = time.perf_counter()
    result = subprocess.run([sys.argv[1]], text=True, stdout=subprocess.PIPE, check=True,
                            input=f'{count} {version} {atm}\n{cell}\n{sites}\n')
    seconds = time.perf_counter() - start
    t_s = float(result.stdout.split("PW_SECONDS ")[1].splitlines()[0])
    values = list(map(float, result.stdout.split('PW_D3 ')[1].splitlines()[0].split()))
    reference = [pin['energy_ha'], *pin['forces_ha_bohr'], *pin['stress_ev_a3']]
    if len(values) != 7 + count * 3 or len(reference) != len(values) or not all(map(math.isfinite, values)):
        raise ValueError(name)
    errors[name] = [actual - expected for actual, expected in zip(values, reference)]
    observed[name] = values
    def maxima(vector):
        return [abs(vector[0]), max(map(abs, vector[1:-6])), max(map(abs, vector[-6:]))]
    total = maxima(errors[name])
    failed |= any(error > limit for error, limit in zip(total, [1e-5, 1e-4, 2e-3]))
    deltas = {}
    if version:
        for base in {name.split('-')[0] + '-off', name.removesuffix('-atm')} - {name}:
            delta = maxima([actual - other for actual, other in zip(errors[name], errors[base])])
            deltas[base] = delta
            failed |= abs(values[0] - observed[base][0]) < 1e-9
            failed |= any(error > limit for error, limit in zip(delta, [1e-7, 1e-6, 2e-5]))
    print(json.dumps(dict(case=name, executable=sys.argv[1], seconds=seconds, t_s=t_s, values=values, qe_seconds=pin['seconds'],
                          total_errors=total, correction_errors=deltas)), flush=True)
sys.exit(int(failed))
