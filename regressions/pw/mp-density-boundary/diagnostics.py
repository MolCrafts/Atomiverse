"""Summarize instrumented SCFs separately from the clean wall-clock runs."""

import json
import math
from pathlib import Path


def summarize(name):
    traces = {key: [] for key in ('rho', 'res', 'ritz', 'occ')}
    for line in Path(name + '.trace').read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in traces:
            traces[fields[0]].append(list(map(float, fields[1:])))
    output = Path(name + '.json').read_text()
    result = json.loads(output[output.rindex('{"energy_ha":'):])
    iterations = result['iterations']
    if not all(math.isfinite(value) for group in traces.values() for row in group for value in row):
        raise ValueError(f'Nonfinite diagnostic in {name}')
    for field, rows in traces.items():
        if len(rows) != iterations * (2 if field in ('ritz', 'occ') else 1):
            raise ValueError((name, field, len(rows), iterations))
    values = [row[3] for row in traces['rho'][-100:]]
    residuals = [row[0] for row in traces['res'][-100:]]
    result.pop('forces_ha_bohr')
    result.pop('stress_ev_ang3')
    result.update(grid=traces['rho'][0][:3], density_extrema=traces['rho'][-1][4:],
                  occupations=traces['occ'][-2:], ritz_max=max(traces['ritz'])[0],
                  last100_residual=[min(residuals), max(residuals)],
                  alpha_7844_range=[min(values), max(values)],
                  alpha_7844_crossings=sum(left * right < 0 for left, right in zip(values, values[1:])))
    return result


rows = {name: summarize(name) for name in ('baseline', 'reference', 'plus-xx', 'minus-xx',
                                           'fixed-plus-xx', 'fixed-minus-xx')}
rows['fixed_fd_xx'] = -(rows['fixed-plus-xx']['energy_ha'] - rows['fixed-minus-xx']['energy_ha']) * 27.211386245988 / (.004 * 4.2 * 4 * 3.8)
sections = dict.fromkeys(('xc', 'h_fft', 'davidson', 'epilogue'), 0.)
for line in Path('profile.trace').read_text().splitlines():
    if line.startswith('profile '):
        _, section, seconds = line.split()
        sections[section] += float(seconds)
rows['profile_seconds'] = sections
print(json.dumps(rows, indent=2, allow_nan=False))
