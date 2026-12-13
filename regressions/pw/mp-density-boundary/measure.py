"""Fresh-process E + forces + stress comparisons on the three H3 decks."""

import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter

from pin import pin


def comparison(reference, seconds, name):
    if seconds <= reference:
        return f'{reference / seconds:.2f}x faster than {name}'
    return f'{seconds / reference:.2f}x slower than {name}'


def stress_xx(plus, minus):
    return -(plus - minus) * 27.211386245988 / (.004 * 4.2 * 4 * 3.8)


def read_native(output):
    record = json.loads(output[output.rindex('{"energy_ha":'):])
    json.dumps(record, allow_nan=False)
    return record


def timed(command, cwd, output):
    with output.open('w') as stream:
        start = perf_counter()
        subprocess.run(command, cwd=cwd, stdout=stream, check=True)
        return perf_counter() - start


def measure_deck(case, state, repeat, executables, times):
    work = Path.cwd() / f'{state}-{repeat}'
    work.mkdir()
    shutil.copy(case / state / 'h3.in', work)
    shutil.copy(case / 'H_GTH_PBE_q1.gth', work)
    outputs = {}
    for backend, executable in executables.items():
        output = work / f'{backend}.out'
        times[backend].append(timed([executable, 'h3.in', 'all'], work, output))
        outputs[backend] = output.read_text()
    times['qe'].append(timed(['/usr/local/bin/pw.x', '-in', 'h3.in'], work, work / 'qe.out'))
    return outputs, pin(work)


def errors(native, oracle):
    differences = [abs(native['energy_ha'] - oracle['energy_ha'])]
    for field, size in [('forces_ha_bohr', 9), ('stress_ev_ang3', 6)]:
        if len(native[field]) != size or len(oracle[field]) != size:
            raise ValueError(field)
        differences.append(max(abs(left - right) for left, right in zip(native[field], oracle[field])))
    return differences


def main(case, executable):
    energies = {}
    diagnostics = json.loads(Path('diagnostics.json').read_text())
    json.dumps(diagnostics, allow_nan=False)
    baseline = diagnostics['baseline']
    passed = (not baseline['converged'] and baseline['iterations'] == 250
              and baseline['alpha_7844_crossings'] > 0 and baseline['residual'] > 1e-9)
    for state in ('reference', 'plus-xx', 'minus-xx', 'fixed-plus-xx', 'fixed-minus-xx'):
        row = diagnostics[state]
        passed &= (row['converged'] and 0 < row['iterations'] <= 250
                   and 0 <= row['residual'] <= 1e-9 and row['ritz_max'] <= 1e-10
                   and abs(row['electrons'] - 3) < 1e-8
                   and len(row['occupations']) == 2
                   and all(low < 0 for low, high in row['occupations'])
                   and any(high > 1 for low, high in row['occupations']))
    for state in ('reference', 'plus-xx', 'minus-xx'):
        times = {'native': [], 'qe': []}
        samples = []
        for repeat in range(3):
            outputs, oracle = measure_deck(case, state, repeat, {'native': executable}, times)
            native = read_native(outputs['native'])
            json.dumps(oracle, allow_nan=False)
            delta = errors(native, oracle)
            samples.append(dict(native=native, qe=oracle, errors=delta))
            passed &= (native['converged'] and 0 < native['iterations'] <= 250
                       and 0 <= native['residual'] <= 1e-9
                       and abs(native['electrons'] - 3) < 1e-8
                       and all(value <= limit for value, limit in zip(delta, (1e-5, 1e-4, 2e-3))))
            energies[state] = native['energy_ha']
            if state == 'reference':
                stress = native['stress_ev_ang3'][0]
                passed &= abs(diagnostics['fixed_fd_xx'] - stress) <= 2e-3
        print(json.dumps(dict(state=state, samples=samples, cpu_seconds=times['native'],
                              qe_seconds=times['qe'], cpu_median=median(times['native']),
                              qe_median=median(times['qe']), comparison=comparison(median(times['qe']), median(times['native']), 'QE')),
                         allow_nan=False), flush=True)
    derivative = stress_xx(energies['plus-xx'], energies['minus-xx'])
    fixed = diagnostics['fixed_fd_xx']
    passed &= math.isfinite(fixed) and abs(fixed - stress) <= 2e-3
    print(json.dumps(dict(native_fd_xx=derivative, fixed_fd_xx=fixed,
                          stress_xx=stress, passed=passed), allow_nan=False))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
