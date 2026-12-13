"""Compare fresh CPU, CUDA and live QE H3 runs; time no diagnostic builds."""

import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys

from measure import errors, timed
from pin import pin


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
    for state in ('reference', 'plus-xx', 'minus-xx'):
        times = {'cpu': [], 'cuda': [], 'qe': []}
        for repeat in range(3):
            work = Path.cwd() / f'{state}-{repeat}'
            work.mkdir()
            shutil.copy(case / state / 'h3.in', work)
            shutil.copy(case / 'H_GTH_PBE_q1.gth', work)
            native = {}
            for backend in ('cpu', 'cuda'):
                output = work / f'{backend}.out'
                times[backend].append(timed([build / f'mp_{backend}', 'h3.in', 'all'], work, output))
                native[backend] = read_native(output.read_text())
            times['qe'].append(timed(['/usr/local/bin/pw.x', '-in', 'h3.in'], work, work / 'qe.out'))
            oracle = pin(work)
            json.dumps(oracle, allow_nan=False)
            delta = {backend: errors(row, oracle) for backend, row in native.items()}
            delta['cuda_cpu'] = errors(native['cuda'], native['cpu'])
            for differences in delta.values():
                if any(value > limit for value, limit in zip(differences, (1e-5, 1e-4, 2e-3))):
                    raise ValueError((state, differences))
            if state == 'reference' and abs(native['cuda']['stress_ev_ang3'][0] - derivative) > 2e-3:
                raise ValueError(('fixed-basis derivative', derivative))
        seconds = {key: median(samples) for key, samples in times.items()}
        print(json.dumps(dict(state=state, native=native, qe=oracle, errors=delta,
                              fixed_fd_xx=derivative, samples_s=times, t_s=seconds,
                              cpu=comparison(seconds['qe'], seconds['cpu'], 'QE'),
                              cuda=comparison(seconds['cpu'], seconds['cuda'], 'CPU')),
                         allow_nan=False), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
