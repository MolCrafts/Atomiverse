"""Capture QE 7.6 scalar Si NLCC pins in isolated scratch directories."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(text, spin, core):
    if not re.search(r'Program PWSCF v\.7\.6\b', text) or 'JOB DONE.' not in text:
        raise ValueError('wrong version or incomplete QE run')
    if 'convergence has been achieved' not in text or 'convergence NOT achieved' in text:
        raise ValueError('SCF failed')
    label = 'Pseudo is Norm-conserving' + (' + core correction' if core else '')
    if label + ', Zval' not in text:
        raise ValueError('wrong core control')
    entropy = re.findall(r'smearing contrib\. \(-TS\)\s*=\s*(\S+)\s+Ry', text)
    if bool(entropy) == spin or (entropy and not float(entropy[-1]) < 0):
        raise ValueError('wrong occupation treatment')
    electrons = float(re.search(r'number of electrons\s*=\s*([\d.]+)', text)[1])
    moments = re.findall(r'total magnetization\s*=\s*([-+\d.]+)', text)
    if electrons != 8 or bool(moments) != spin or (spin and float(moments[-1]) != 2):
        raise ValueError('wrong valence or magnetization')
    energy = re.findall(r'!\s+total energy\s*=\s*(\S+)\s+Ry', text)[-1]
    block = text.rsplit('Forces acting on atoms', 1)[1].split('The non-local')[0]
    forces = re.findall(r'atom\s+(\d+)\s+type\s+1\s+force\s*=\s*(\S+)\s+(\S+)\s+(\S+)', block)
    if [row[0] for row in forces] != ['1', '2']:
        raise ValueError('incomplete force block')
    rows = re.split(r'total\s+stress\s+\(Ry/bohr\*\*3\).*?\n', text)[-1].splitlines()[:3]
    tensor = [[float(value) / 2 for value in row.split()[:3]] for row in rows]
    if len(tensor) != 3 or any(len(row) != 3 for row in tensor) or list(map(list, zip(*tensor))) != tensor:
        raise ValueError('invalid stress')
    return dict(energy_ha=float(energy) / 2, electrons=electrons,
                minus_ts_ha=float(entropy[-1]) / 2 if entropy else 0,
                moment=float(moments[-1]) if spin else 0,
                forces_ha_bohr=[float(value) / 2 for row in forces for value in row[1:]],
                stress_ev_ang3=[tensor[first][second] * 27.211386245988 / 0.529177210903**3
                                for first, second in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    source = (args.cases / 'Si.upf').read_bytes()
    control, count = re.subn(rb'<PP_NLCC\b.*?</PP_NLCC>\s*\n', b'', source, flags=re.S)
    if count != 1 or source.count(b'core_correction="T"') != 1:
        raise ValueError('unexpected UPF')
    control = control.replace(b'core_correction="T"', b'core_correction="F"')
    pins = {}
    for mode, data in [('on', source), ('off', control)]:
        for spin in ['rks', 'uks']:
            name = f'{spin}-{mode}'
            folder = args.out / name
            folder.mkdir()
            deck = folder / (name + '.in')
            shutil.copyfile(args.cases / deck.name, deck)
            potential = folder / f'Si-{mode}.upf'
            potential.write_bytes(data)
            stdout, stderr = folder / 'stdout.txt', folder / 'stderr.txt'
            with stdout.open('wb') as output, stderr.open('wb') as errors:
                subprocess.run([args.binary.resolve(), '-in', deck.name], cwd=folder,
                               stdout=output, stderr=errors, check=True)
            pins[name] = parse(stdout.read_text(), spin == 'uks', mode == 'on')
            pins[name]['sha256'] = {path.name: digest(path) for path in (deck, potential, stdout, stderr)}
            print(json.dumps({name: pins[name]}, allow_nan=False), flush=True)
    record = dict(binary_sha256=digest(args.binary), script_sha256=digest(Path(__file__)), cases=pins)
    (args.out / 'reference.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
