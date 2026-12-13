"""Run whole observables in fresh processes on one rank, with no cached SCF."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
parser = root.parents[2] / 'tools/qe_oracle/inputs/pw-nc-f-projectors/pin.py'
bench = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
backends = ('cpu', 'cuda') if '--cuda' in sys.argv[3:] else ('cpu',)
limits = dict(energy=1e-5, forces=1e-4, stress=2e-3)
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def difference(first, second):
    return {key: [left - right for left, right in zip(first[key], second[key], strict=True)]
            for key in limits}


def sample(variant, label):
    work = out / label / variant
    (work / 'scratch').mkdir(parents=True)
    for name in ('qe.in', 'Si.upf'):
        shutil.copy(root / variant / name, work / name)
    results = {}
    seconds = {}
    commands = {'qe': ['/usr/local/bin/pw.x', '-in', 'qe.in']}
    for backend in backends:
        commands[backend] = [bench, '--backend', backend, '--input', 'qe.in']
    for code, command in commands.items():
        log = work / (code + '.out')
        with log.open('w') as stream:
            start = time.perf_counter()
            subprocess.run(command, cwd=work, stdout=stream, check=True)
            seconds[code] = time.perf_counter() - start
        if code == 'qe':
            subprocess.run([sys.executable, parser, '--input', 'qe.in', '--upf', 'Si.upf',
                            '--output', log, '--json', 'qe.json'], cwd=work, check=True)
            result = json.loads((work / 'qe.json').read_text())
        else:
            result = json.loads(next(line for line in log.read_text().splitlines()
                                     if line.startswith('{"energy"')))
        results[code] = dict(energy=[result['energy']], forces=result['forces'], stress=result['stress'])
    speed = {}
    for backend in backends:
        ratio = seconds['qe'] / seconds[backend]
        speed[backend] = (f'{ratio:.2f}x faster than QE' if ratio >= 1
                          else f'{1/ratio:.2f}x slower than QE')
    return compare(variant, label, results, seconds=seconds, speed=speed)


def compare(variant, label, results, **metadata):
    error = {backend: difference(results[backend], results['qe']) for backend in backends}
    if 'cuda' in results:
        error['cuda_vs_cpu'] = difference(results['cuda'], results['cpu'])
    passed = all(abs(value) <= limits[key] for diff in error.values()
                 for key in limits for value in diff[key])
    row = dict(variant=variant, sample=label, ranks=1, threads=1, passed=passed,
               error=error, **results, **metadata)
    print(json.dumps(row, allow_nan=False), flush=True)
    return row


rows = []
for label in ('cold', 'warm'):
    for mesh in ('gamma', 'full222'):
        active = sample(mesh + '-f', label)
        control = sample(mesh + '-no-f', label)
        delta = {code: difference(active[code], control[code]) for code in (*backends, 'qe')}
        if (abs(delta['qe']['energy'][0]) <= limits['energy']
                or max(map(abs, delta['qe']['forces'])) <= 1e-5
                or max(map(abs, delta['qe']['stress'][3:])) <= 1e-5):
            raise ValueError('insensitive QE f-channel fixture')
        rows.extend([active, control, compare(mesh + '-difference', label, delta)])
(out / 'comparison.json').write_text(json.dumps(rows, indent=2) + '\n')
sys.exit(not all(row['passed'] for row in rows))
