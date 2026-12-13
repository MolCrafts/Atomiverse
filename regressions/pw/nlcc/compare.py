"""Compare native results with a fresh capture.py output directory."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time

binary, folder = map(Path, sys.argv[1:])
backend = 'cuda' if binary.name.endswith('_cuda') else 'cpu'
pins = json.loads((folder / 'reference.json').read_text())['cases']
limits = dict(energy_ha=1e-5, forces_ha_bohr=1e-4, stress_ev_ang3=2e-3,
              electrons=1e-8, moment=1e-8)
results = {}
passed = True
for spin in ['rks', 'uks']:
    for mode in ['off', 'on']:
        name = f'{spin}-{mode}'
        start = time.perf_counter()
        process = subprocess.run([binary, spin, folder / name / f'Si-{mode}.upf'],
                                 stdout=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - start
        if process.returncode:
            print(process.stdout, file=sys.stderr)
            passed = False
            continue
        actual = json.loads(process.stdout.strip().splitlines()[-1])
        results[name] = actual
        errors = {}
        for key, limit in limits.items():
            vector = key in ('forces_ha_bohr', 'stress_ev_ang3')
            values = actual[key] if vector else [actual[key]]
            expected = pins[name][key] if vector else [pins[name][key]]
            if len(values) != (6 if vector else 1) or len(expected) != len(values):
                raise ValueError(key)
            errors[key] = max(abs(left - right) for left, right in zip(values, expected))
            passed &= errors[key] <= limit and all(map(math.isfinite, values + expected))
        print(json.dumps(dict(case=name, backend=backend, t_s=elapsed, native=actual,
                              max_errors=errors), allow_nan=False), flush=True)
    for source, data in [('qe', pins), (backend, results)]:
        if not all(f'{spin}-{mode}' in data for mode in ['on', 'off']):
            continue
        on, off = data[spin + '-on'], data[spin + '-off']
        delta = {key: [left - right for left, right in zip(on[key], off[key])]
                 for key in ('forces_ha_bohr', 'stress_ev_ang3')}
        passed &= all(max(map(abs, values)) > limits[key] for key, values in delta.items())
        delta['energy_ha'] = on['energy_ha'] - off['energy_ha']
        print(json.dumps(dict(source=source, spin=spin, on_minus_off=delta)), flush=True)
sys.exit(0 if passed else 1)
