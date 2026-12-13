"""Check complete observables and signed core-on minus core-off changes."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import time


LIMITS = dict(energy_ha=1e-5, forces_ha_bohr=1e-4, stress_ev_ang3=2e-3)


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def values(case, key):
    vector = key != 'energy_ha'
    data = case[key] if vector else [case[key]]
    if len(data) != (6 if vector else 1) or not all(map(math.isfinite, data)):
        raise ValueError(key)
    return data


def difference(left, right):
    return {key: [first - second for first, second in zip(values(left, key), values(right, key))]
            for key in LIMITS}


def compare(results, reference, pair):
    passed = True
    for spin in ('rks', 'uks'):
        for mode in ('off', 'on'):
            name = f'{spin}-{mode}'
            actual, expected = results[name], reference[name]
            residual = difference(actual, expected)
            errors = {key: max(map(abs, data)) for key, data in residual.items()}
            passed &= all(errors[key] <= limit for key, limit in LIMITS.items())
            for key in ('integrated', 'electrons', 'moment'):
                target = expected['electrons' if key == 'integrated' and key not in expected else key]
                errors[key] = abs(actual[key] - target)
                passed &= errors[key] <= 1e-8
            emit(pair=pair, case=name, residual=residual, max_errors=errors)
        delta, oracle = [difference(data[spin + '-on'], data[spin + '-off'])
                         for data in (results, reference)]
        residual = {}
        for key, limit in LIMITS.items():
            residual[key] = [left - right for left, right in zip(delta[key], oracle[key])]
            passed &= max(map(abs, residual[key])) <= 2 * limit
            passed &= min(max(map(abs, data[key])) for data in (delta, oracle)) > limit
        emit(pair=pair, spin=spin, on_minus_off=delta, reference_delta=oracle,
             delta_residual=residual)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    backend = 'cuda' if args.binary.name.endswith('_cuda') else 'cpu'
    pins = json.loads((args.folder / 'reference.json').read_text())['cases']
    cpu_path = args.folder / 'cpu.json'
    cpu = json.loads(cpu_path.read_text()) if backend == 'cuda' else None
    samples = [{} for _ in range(args.repeat)]
    if not samples:
        parser.error('repeat must be positive')
    for name in ('rks-off', 'rks-on', 'uks-off', 'uks-on'):
        spin, mode = name.split('-')
        command = [args.binary.resolve(), spin, args.folder / name / f'Si-{mode}.upf']
        times = []
        for sample in samples:
            start = time.perf_counter()
            process = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            times.append(time.perf_counter() - start)
            sample[name] = json.loads(process.stdout.strip().splitlines()[-1])
        emit(case=name, backend=backend, wall_s=times, median_s=statistics.median(times),
             native=[sample[name] for sample in samples])
    passed = True
    for sample in samples:
        passed &= compare(sample, pins, backend + '-qe')
        if cpu is not None:
            passed &= compare(sample, cpu, 'cuda-cpu')
    if passed:
        (args.folder / f'{backend}.json').write_text(json.dumps(samples[0]) + '\n')
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
