#!/usr/bin/env python3
"""Losslessly materialize the unchanged, checked-in seven-system CDIIS panel.

No oracle or native calculation runs here. zstd only decodes retained bytes.
"""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PINS = Path(__file__).resolve().parent / 'pins'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def unpack(output):
    output = Path(output)
    meta = json.loads((PINS / 'gaussian_cdiis_full.json').read_text())
    storage = meta['storage']
    if output.exists():
        if digest(output) != storage['uncompressed_sha256']:
            raise ValueError('existing output differs from frozen CDIIS panel')
        return output
    parts = []
    for part in storage['parts']:
        path = PINS / part['file']
        if path.stat().st_size != part['bytes'] or digest(path) != part['sha256']:
            raise ValueError('frozen CDIIS chunk changed: ' + path.name)
        parts.append(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with temporary.open('wb') as stream:
            if shutil.which('zstd'):
                with subprocess.Popen(['zstd', '-d', '-q', '-c'], stdin=subprocess.PIPE, stdout=stream) as decoder:
                    for path in parts:
                        with path.open('rb') as source:
                            shutil.copyfileobj(source, decoder.stdin)
                    decoder.stdin.close()
                    if decoder.wait():
                        raise RuntimeError('zstd decode failed')
            else:
                # Minimal CUDA images supply libzstd without its CLI. Both
                # decoders consume the same verified chunks and raw hash.
                packed = b''.join(path.read_bytes() for path in parts)
                library = ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
                library.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
                library.ZSTD_decompress.restype = ctypes.c_size_t
                raw = ctypes.create_string_buffer(storage['uncompressed_bytes'])
                size = library.ZSTD_decompress(raw, len(raw), ctypes.c_char_p(packed), len(packed))
                if size != storage['uncompressed_bytes']:
                    raise RuntimeError('libzstd decode failed: ' + str(size))
                stream.write(raw)
        if temporary.stat().st_size != storage['uncompressed_bytes'] or digest(temporary) != storage['uncompressed_sha256']:
            raise ValueError('decoded frozen CDIIS panel changed')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(unpack(args.output))
