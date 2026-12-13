"""Compare fresh CPU, CUDA and live QE H3 runs; time no diagnostic builds."""

import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from measure import errors, measure_deck


def read_native(output):
    record = json.loads(output[output.rindex('{"energy_ha":'):])
    json.dumps(record, allow_nan=False)
    if not (record['converged'] and 0 < record['iterations'] <= 250
            and 0 <= record['residual'] < 1e-9 and abs(record['electrons'] - 3) <= 1e-8):
        raise ValueError(record)
    return record


def comparison(reference, seconds, name):
    if seconds <= reference:
        return f'{reference / seconds:.2f}x faster than {name}'
    return f'{seconds / reference:.2f}x slower than {name}'


def main(build):
    case = Path(__file__).resolve().parent
    fixed = {}
    for state in ('plus-xx', 'minus-xx'):
        output = subprocess.check_output(
            [build / 'mp_fixed', case / state / 'h3.in', 'scf'], text=True,
            env=dict(os.environ, MP_FIXED_REFERENCE=str(case / 'reference/h3.in')))
        fixed[state] = read_native(output)['energy_ha']
    derivative = -(fixed['plus-xx'] - fixed['minus-xx']) * 27.211386245988 / (.004 * 4.2 * 4 * 3.8)
    executables = {backend: build / f'mp_{backend}' for backend in ('cpu', 'cuda')}
    for state in ('reference', 'plus-xx', 'minus-xx'):
        times = {'cpu': [], 'cuda': [], 'qe': []}
        samples = []
        for repeat in range(3):
            outputs, oracle = measure_deck(case, state, repeat, executables, times)
            native = {backend: read_native(output) for backend, output in outputs.items()}
            json.dumps(oracle, allow_nan=False)
            delta = {backend: errors(row, oracle) for backend, row in native.items()}
            delta['cuda_cpu'] = errors(native['cuda'], native['cpu'])
            samples.append(dict(native=native, qe=oracle, errors=delta))
            for differences in delta.values():
                if any(value > limit for value, limit in zip(differences, (1e-5, 1e-4, 2e-3))):
                    raise ValueError((state, differences))
            if state == 'reference' and abs(native['cuda']['stress_ev_ang3'][0] - derivative) > 2e-3:
                raise ValueError(('fixed-basis derivative', derivative))
        seconds = {key: median(samples) for key, samples in times.items()}
        print(json.dumps(dict(state=state, samples=samples,
                              fixed_fd_xx=derivative, samples_s=times, t_s=seconds,
                              cpu=comparison(seconds['qe'], seconds['cpu'], 'QE'),
                              cuda_qe=comparison(seconds['qe'], seconds['cuda'], 'QE'),
                              cuda=comparison(seconds['cpu'], seconds['cuda'], 'CPU')),
                         allow_nan=False), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
