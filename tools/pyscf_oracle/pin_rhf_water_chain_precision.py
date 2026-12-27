"""Collect independent PySCF gradient observations without publishing pins."""

import json
import multiprocessing
import os
from itertools import product

from pin_rhf_water_chain import arguments, run_case
from pyscf import lib


def observe(task):
    settings, line, threads, mode = task
    lib.num_threads(threads)
    settings.mode = mode
    try:
        return run_case(settings, line)
    except Exception as error:
        return dict(**json.loads(line), threads=threads, mode=mode, error=repr(error))


if __name__ == "__main__":
    args = arguments()
    cases = args.inputs.read_text().splitlines()
    tasks = product([args], cases, [1, 8], ["direct", "cached"])
    with (
        multiprocessing.get_context("spawn").Pool(
            int(os.environ.get("PIN_WORKERS", 1)), maxtasksperchild=1
        ) as pool,
        args.out.open("x") as output,
    ):
        for result in pool.imap_unordered(observe, tasks):
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
