"""Public molpy Frame participant for the GPW spectral comparison."""

import time

import molpy
import numpy as np
from atomiverse import gpw

from benchmarks.periodic.gpw_spectra import inputs


def run_python(case, pin, backend):
    start = time.perf_counter()
    model, kind, atoms, cell, settings, samples, levels = inputs(case, pin)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.ortho(cell)
    block = molpy.Block()
    block.insert("atomic_number", np.full(len(atoms), kind[0], dtype=np.uint32))
    for name, column in zip(
        ("mass", "x", "y", "z"), zip(*atoms, strict=True), strict=True
    ):
        block.insert(name, np.array(column, dtype=float))
    frame["atoms"] = block
    xc, cutoff, tol, max_iter = model
    method = gpw.GpwDft(
        [gpw.Kind(*kind)], cutoff, xc, tol=tol, max_iter=max_iter, **settings
    )
    method.build(frame)
    if samples:
        spectrum = gpw.Bands()
        spectrum.n_bands = levels
        spectrum.set_diamond_path(samples)
    else:
        spectrum = gpw.Dos()
        spectrum.n_bins = 400
        spectrum.use_method_k_list = True
    result = spectrum.compute(method, frame)
    mesh = method.last_result
    if not result.scf_converged:
        raise RuntimeError(f"{case} SCF did not converge")
    edges = [result.e_vbm_ha, result.e_cbm_ha]
    records = {
        "ATV_EDGES": [edges],
        "ATV_QUADRATURE": [
            [w, *k] for w, k in zip(mesh.k_weights, mesh.k_frac, strict=True)
        ],
    }
    if samples:
        edges.extend([result.vbm_k, result.cbm_k, result.vbm_band, result.cbm_band])
        records["ATV_BANDS"] = [
            [
                result.energy_ha,
                result.e_fermi_ha,
                result.gap_ha,
                result.vbm_k,
                result.cbm_k,
            ]
        ]
        points, alpha, beta = (
            result.kfrac,
            result.eigenvalues_ha,
            result.eigenvalues_beta_ha,
        )
    else:
        summary = [
            result.scf_energy_ha,
            result.e_fermi_ha,
            result.gap_ha,
            result.n_elec_to_vbm,
        ]
        columns = [result.energy_ha, result.dos]
        if result.nspin == 2:
            for channel in (result.dos_alpha, result.dos_beta):
                summary.append(
                    gpw.integrate_dos_to(result.energy_ha, channel, result.e_vbm_ha)
                )
                columns.append(channel)
        records["ATV_DOS"] = [summary]
        if len(mesh.k_weights) == 2 and mesh.fixed_rks_columns:
            records["ATV_OCCUPIED"] = [[n] for n in mesh.fixed_rks_columns]
        records["ATV_BIN"] = list(zip(*columns, strict=True))
        points, alpha, beta = mesh.k_frac, mesh.eps_k, mesh.eps_k_beta
    channels = [alpha, beta] if result.nspin == 2 else [alpha]
    records["ATV_PATH" if samples else "ATV_MESH"] = [
        [spin, *point, *bands]
        for point, *pair in zip(points, *channels, strict=True)
        for spin, bands in enumerate(pair, 1)
    ]
    return {
        "case": case,
        "backend": backend,
        "seconds": time.perf_counter() - start,
        "iterations": mesh.iters,
        "records": records,
    }
