#!/usr/bin/env python3
"""Report fixed-replay/native component errors and independent stored-SPICE residuals.

No PySCF imports, network, external programs or SCF solves.
Missing native results remain incomplete; HDF5 residuals are never a gate.
"""
import argparse
import hashlib
import json
from pathlib import Path

from spice_production import atomic_json, production_report

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'inputs/spice_production_replay.json')
    parser.add_argument('--reference', type=Path, default=ROOT/'pins/spice_production_replay.json')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = dict(manifest=args.manifest, reference=args.reference, replay=args.replay, native=args.native)
    inputs = {name: path.read_bytes() for name, path in paths.items() if path}
    result = production_report(**{name: json.loads(data) for name, data in inputs.items()})
    result['input_sha256'] = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    if 'failed' in (result['oracle_replay'], result['native_acceptance']):
        raise SystemExit(1)
    if args.native and result['native_acceptance'] != 'passed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
