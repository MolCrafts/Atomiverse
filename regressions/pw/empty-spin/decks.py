"""Expand the owned triplet deck into isolated QE inputs."""

import sys
from itertools import product
from pathlib import Path

options = sys.argv[2:]
base = Path(__file__).with_name('empty-spin.in').read_text()
mesh = 'K_POINTS crystal\n8\n' + '\n'.join(
    f'{first} {second} {third} 0.125' for first, second, third in product((0, .5), repeat=3)
)
crystal_gamma = 'K_POINTS crystal\n1\n0 0 0 1'
lsda = 'SLA+VWN+NOGX+NOGC'
for model in ('lsda', 'pbe', 'pbesol', 'revpbe', 'rpbe'):
    deck = base.replace(lsda, lsda if model == 'lsda' else model)
    cases = {'gamma': deck, 'mesh': deck.replace('K_POINTS gamma', mesh),
             'short': deck.replace('2.8 1.9 1.6', '2.1 1.6 1.3')}
    compact = (deck.replace('4.2 0.0 0.0', '3.1 0.0 0.0').replace('0.3 4.0', '0.3 2.9')
               .replace('0.1 3.8', '0.1 2.7').replace('2.8 1.9 1.6', '2.5 1.9 1.6')
               .replace('6.0, ecutrho=24.0', '8.7, ecutrho=34.8'))
    cases['compact'] = compact
    cases['compact-mesh'] = compact.replace('K_POINTS gamma', mesh)
    if model in ('lsda', 'pbe'):
        header, geometry = deck.split('CELL_PARAMETERS angstrom\n')
        cases['rotated'] = header + 'CELL_PARAMETERS angstrom\n' + '\n'.join(
            ' '.join(fields[:-3] + fields[-1:] + fields[-3:-1]) if len(fields) in (3, 4) else line
            for line in geometry.splitlines() for fields in [line.split()]
        ) + '\n'
    widths = (.002, .025, .03, .04) if model == 'lsda' else (.002, .04)
    if model in ('pbe', 'pbesol'):
        widths = (.002, .025, .04)
    fillings = [('mp', width) for width in widths]
    if model in ('lsda', 'pbe'):
        fillings.extend([('gaussian', .002), ('gaussian', .08), ('fermi-dirac', .02)])
    for kind, width in fillings:
        smeared = deck.replace(
            "occupations='fixed', tot_magnetization=2, nbnd=2,",
            f"occupations='smearing', smearing='{kind}', degauss={width}, "
            "starting_magnetization(1)=1.0, nbnd=4,",
        )
        atom = smeared.replace('nat=2', 'nat=1').replace('H 2.8 1.9 1.6\n', '')
        for geometry, source in [('pair', smeared), ('atom', atom)]:
            if kind == 'mp':
                gamma, full = (f'mp-{geometry}-{k}-{width}' for k in ('gamma', 'mesh'))
            else:
                gamma = ('atom-' if geometry == 'atom' else '') + f'{kind}-{width}'
                full = gamma + '-mesh'
            cases[gamma] = source
            cases[full] = source.replace('K_POINTS gamma', mesh)
    for label, text in cases.items():
        if '--stable' in options:
            text = text.replace("4.2 0.0 0.0", "4.21 0.0 0.0")
        if ('--explicit' in options or '--crystal' in options) and label not in ('gamma', 'short', 'rotated'):
            continue
        if '--explicit' in options:
            text = text.replace("occupations='fixed', tot_magnetization=2",
                                "occupations='from_input', starting_magnetization(1)=1.0")
            text += 'OCCUPATIONS\n1 1\n0 0\n'
            label += '-explicit'
        elif '--crystal' in options:
            text = text.replace('K_POINTS gamma', crystal_gamma)
            text = text.replace('&ELECTRONS', "&ELECTRONS\n startingpot='file',")
            label += '-crystal'
        elif '--seed' in options:
            if model == 'lsda' or label not in ('gamma', 'mesh', 'rotated'):
                continue
            text = text.replace('&ELECTRONS', "&ELECTRONS\n startingpot='file',")
            label += '-seed'
        elif '--stable' in options and model == 'lsda' and label == 'gamma':
            # The packed Gamma solver varies in the last printed H2 force digits.
            text = text.replace('K_POINTS gamma', crystal_gamma)
        (Path(sys.argv[1]) / f'{model}-{label}.in').write_text(text)
