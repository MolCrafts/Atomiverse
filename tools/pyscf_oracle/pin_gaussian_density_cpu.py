#!/usr/bin/env python3
"""Frozen-input replay of unmodified PySCF 2.15.1 make_rdm1.

Source: PySCF Developers, scf/hf.py:879 and scf/uhf.py:191, Apache-2.0.
Inputs are the immutable gaussian-density-cuda 37d01b9ac oracle, never a
native result. No eigensolve, SCF, renormalization or coefficient repair.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pyscf
from pyscf import lib, scf

ROOT = Path(__file__).resolve().parent
FROZEN_SHA256 = '054643dbe5f0bd1b432d33aeee134a12de5a9a817d93f904916540ebffba83f5'
SOURCE_HASHES = {'hf.py': '2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738',
                 'uhf.py': 'c915f61e849ec9fa6b44e8e12ec9d22782b1ec6370eb6903477836fd3a238ce9'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records(path):
    """Read strict little-endian ATVDEN01 records; retain every raw C/f byte."""
    data = path.read_bytes()
    if sha(data) != FROZEN_SHA256:
        raise ValueError('frozen input SHA-256 mismatch')
    offset = 8
    if data[:offset] != b'ATVDEN01':
        raise ValueError('density fixture magic')

    def uint():
        nonlocal offset
        x, = struct.unpack_from('<I', data, offset)
        offset += 4
        return x

    def array(n, m=None):
        nonlocal offset
        size = n if m is None else n*m
        raw = data[offset:offset+size*8]
        if len(raw) != size*8:
            raise ValueError('truncated density fixture')
        offset += size*8
        x = np.frombuffer(raw, dtype='<f8').copy()
        return x if m is None else x.reshape((n, m), order='F')

    rows = []
    for _ in range(uint()):
        length = uint()
        name = data[offset:offset+length].decode()
        offset += length
        n, ma, mb = uint(), uint(), uint()
        ca, fa, cb, fb = array(n, ma), array(ma), array(n, mb), array(mb)
        pins = [array(n, n) for _ in range(3)]
        rows.append((name, ca, fa, cb, fb, pins))
    if offset != len(data):
        raise ValueError('density fixture trailing bytes')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen-input', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT/'pins/gaussian_density_cpu.bin')
    p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    if pyscf.__version__ != '2.15.1':
        raise ValueError('requires PySCF 2.15.1')
    source_hashes = {}
    for module in (scf.hf, scf.uhf):
        source = Path(module.__file__)
        digest = sha(source.read_bytes())
        if digest != SOURCE_HASHES[source.name]:
            raise ValueError('PySCF source hash mismatch: '+str(source))
        source_hashes['pyscf/scf/'+source.name] = digest
    lib.num_threads(a.threads)
    rows = records(a.frozen_input)
    metadata = json.loads(a.frozen_input.with_suffix('.json').read_text())
    raw_hashes = []
    with a.output.open('wb') as out:
        out.write(b'ATVDEN01'+struct.pack('<I', len(rows)))
        for name, ca, fa, cb, fb, old in rows:
            pa, pb = scf.uhf.make_rdm1((ca, cb), (fa, fb))
            np.testing.assert_allclose(scf.hf.make_rdm1(ca, 2*fa), 2*pa, rtol=0, atol=1e-12)
            new = [pa, pb, pa+pb]
            for x, expected in zip(new, old):
                np.testing.assert_array_equal(x, expected)
            encoded = name.encode()
            out.write(struct.pack('<I', len(encoded))+encoded)
            out.write(struct.pack('<III', ca.shape[0], ca.shape[1], cb.shape[1]))
            hashes = {}
            for key, x in zip(('ca', 'fa', 'cb', 'fb', 'pa', 'pb', 'total'), (ca, fa, cb, fb, *new)):
                raw = np.asarray(x, dtype='<f8', order='F').tobytes(order='F')
                out.write(raw)
                hashes[key] = sha(raw)
            raw_hashes.append(dict(name=name, sha256=hashes))
    if sha(a.output.read_bytes()) != FROZEN_SHA256:
        raise ValueError('replay changed frozen bytes')
    metadata.update(frozen_input_sha256=FROZEN_SHA256,
                    frozen_input_source='dft/gaussian-density-cuda@37d01b9ac:tools/pyscf_oracle/pins/gaussian_density.bin',
                    replay='unmodified hf/uhf.make_rdm1; every raw C/f and output byte unchanged',
                    source_sha256={**source_hashes, Path(__file__).name: sha(Path(__file__).read_bytes())},
                    raw_hashes=raw_hashes, threads=a.threads)
    a.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(dict(records=len(rows), binary_sha256=FROZEN_SHA256, raw_inputs_unchanged=True)))


if __name__ == '__main__':
    main()
