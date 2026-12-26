"""Print the catalogue's seven periodic QE 7.6 references as JSON Lines."""

import json
import os

from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.periodic.pw_python import catalogue, deck_settings


if __name__ == "__main__":
    for row, system in catalogue():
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
