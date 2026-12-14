"""Run isolated QE and native processes; gate every component and control."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parents[2] / 'tools/qe_oracle'))
from pin_nc_upf_v1 import pin

LIMITS = (1e-5,) + (1e-4,) * 6 + (2e-3,) * 6


def vector(data):
    values = [data['energy'], *data['forces'], *data['stress']]
    if (len(data['forces']) != 6 or len(data['stress']) != 6
            or not all(map(math.isfinite, values))):
        raise ValueError('missing or nonfinite result')
    return values


def difference(left, right):
    return [first - second for first, second in zip(left, right, strict=True)]


def compare(name, left, right):
    errors = difference(left, right)
    failures = [index for index, (error, limit) in enumerate(zip(errors, LIMITS, strict=True))
                if abs(error) > limit]
    print(json.dumps(dict(comparison=name, errors=errors, failed=failures)), flush=True)
    return not failures


def timed(command, work, output):
    with (work / output).open('w') as stream:
        start = time.perf_counter()
        subprocess.run(command, cwd=work, stdout=stream, check=True)
        return time.perf_counter() - start


def run(args, repeat):
    passed = True
    results = {}
    pins = {}
    v1_times = {mesh: {} for mesh in ('gamma', 'k222')}
    folder = args.output.resolve() / str(repeat)
    for mesh, encoding, variant in itertools.product(('gamma', 'k222'), ('v1', 'xml'),
                                                     ('coupled', 'diagonal')):
        name = f'{mesh}-{encoding}-{variant}'
        work = folder / name
        (work / 'scratch').mkdir(parents=True)
        deck = work / 'input.in'
        upf = work / 'Si.upf'
        shutil.copyfile(CASE / f'{mesh}.in', deck)
        shutil.copyfile(CASE / f'Si-{encoding}-{variant}.upf', upf)
        seconds = timed(['/usr/local/bin/pw.x', '-in', 'input.in'], work, 'pw.out')
        oracle = pin(deck, upf, work / 'pw.out')
        pins[name] = oracle
        (work / 'qe.json').write_text(json.dumps(oracle, indent=2) + '\n')
        results[name] = {'qe': vector(oracle)}
        times = {'qe': seconds}
        for backend in ('cpu', 'cuda'):
            binary = getattr(args, backend)
            if not binary:
                continue
            output = backend + '.out'
            times[backend] = timed([binary.resolve(), 'Si.upf', '1' if mesh == 'gamma' else '2'],
                                   work, output)
            records = [line for line in (work / output).read_text().splitlines()
                       if line.startswith('{')]
            if len(records) != 1:
                raise ValueError('expected one result in ' + str(work / output))
            values = vector(json.loads(records[0]))
            for reference, expected in results[name].items():
                passed &= compare(f'{name}:{backend}-{reference}', values, expected)
            results[name][backend] = values
        if encoding == 'v1' and variant == 'coupled':
            v1_times[mesh] = times
        print(json.dumps(dict(case=name, repeat=repeat, seconds=times,
                              sha256=oracle['sha256'])), flush=True)
    if args.cpu:
        totals = {backend: sum(sample[backend] for sample in v1_times.values())
                  for backend in v1_times['gamma']}
        comparisons = {}
        for candidate, reference in [('cpu', 'qe'), ('cuda', 'qe'), ('cuda', 'cpu')]:
            if candidate in totals:
                ratio = totals[reference] / totals[candidate]
                speed = (f'{ratio:.2f}x faster than' if ratio >= 1
                         else f'{1 / ratio:.2f}x slower than')
                comparisons[candidate + '-' + reference] = f'{speed} {reference}'
        print(json.dumps(dict(repeat=repeat, coupled_v1_seconds=totals,
                              speed=comparisons)), flush=True)
    (folder / 'pins.json').write_text(json.dumps(pins, indent=2) + '\n')
    for mesh in ('gamma', 'k222'):
        for variant in ('coupled', 'diagonal'):
            passed &= compare(f'{mesh}-{variant}:QE encodings', results[f'{mesh}-v1-{variant}']['qe'],
                              results[f'{mesh}-xml-{variant}']['qe'])
        for encoding in ('v1', 'xml'):
            prefix = f'{mesh}-{encoding}'
            coupled = results[prefix + '-coupled']
            diagonal = results[prefix + '-diagonal']
            control = difference(coupled['qe'], diagonal['qe'])
            print(json.dumps(dict(control=prefix, delta=control)), flush=True)
            if any(max(map(abs, control[start:end])) <= LIMITS[start]
                   for start, end in [(0, 1), (1, 7), (7, 13)]):
                raise ValueError('insensitive control: ' + prefix)
            for backend in coupled.keys() - {'qe'}:
                passed &= compare(f'{prefix}:{backend} delta',
                                  difference(coupled[backend], diagonal[backend]), control)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu', type=Path, nargs='?')
    parser.add_argument('output', type=Path)
    parser.add_argument('--cuda', type=Path)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1 or (args.cuda and not args.cpu):
        parser.error('require positive repeats and CPU for CUDA')
    print(json.dumps(dict(ranks=1, omp=os.environ['OMP_NUM_THREADS'],
                          blas=os.environ['OPENBLAS_NUM_THREADS'])), flush=True)
    for repeat in range(args.repeats):
        if not run(args, repeat):
            sys.exit(1)
