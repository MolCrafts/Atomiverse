"""Print the catalogue's seven periodic QE 7.6 references as JSON Lines."""

import argparse
import json
import os

from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.pw_python import bulk_silicon, catalogue, deck_settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bulk", action="store_true", help="Pin only displaced diamond Si16"
    )
    for row, system in [bulk_silicon()] if parser.parse_args().bulk else catalogue():
        settings = deck_settings(row, system)
        (participant,) = (p for p in row.participants if p.id == "qe.cpu")
        record = oracle_adapter(
            row, system, participant, int(os.environ["OMP_NUM_THREADS"])
        )()
        metadata = record["metadata"]
        del metadata["binary_path"]
        if metadata["engine_version"] != "7.6" or any(
            metadata[key] != settings[key] for key in ("bands", "fft_grid")
        ):
            raise ValueError(f"{row.id}: unexpected QE version, bands or grid")
        print(
            json.dumps(dict(case=row.id, settings=settings, **record), allow_nan=False),
            flush=True,
        )
