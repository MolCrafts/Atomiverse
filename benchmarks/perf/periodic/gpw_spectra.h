#pragma once

#include "atomiverse/cpu/gpw/bands_dos.h"

#include <iomanip>
#include <iostream>

namespace {

// Both public compute calls own their SCF. Read the mesh from that very solve.
template <class Bands, class Dos, class Method>
void measure_spectrum(Method& method, ATV::cpu::Frame& frame, int samples,
                      int levels) {
    std::cout << std::setprecision(17);
    auto emit = [](const char* label, const auto& points, const auto& alpha,
                   const auto& beta) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            for (int spin = 1; spin <= (beta.empty() ? 1 : 2); ++spin) {
                std::cout << label << ' ' << spin;
                for (double coordinate : points[i])
                    std::cout << ' ' << coordinate;
                for (double energy : (spin == 1 ? alpha : beta).at(i))
                    std::cout << ' ' << energy;
                std::cout << '\n';
            }
        }
    };
    if (samples) {
        Bands bands;
        bands.n_bands = levels;
        bands.set_diamond_path(samples);
        const auto r = bands.compute(method, frame);
        if (!r.scf_converged)
            throw std::runtime_error("Band SCF did not converge");
        std::cout << "ATV_BANDS " << r.energy_ha << ' ' << r.e_fermi_ha << ' '
                  << r.gap_ha << ' ' << r.vbm_k << ' ' << r.cbm_k << '\n';
        std::cout << "ATV_EDGES " << r.e_vbm_ha << ' ' << r.e_cbm_ha << ' '
                  << r.vbm_k << ' ' << r.cbm_k << ' ' << r.vbm_band << ' '
                  << r.cbm_band << '\n';
        emit("ATV_PATH", r.kfrac, r.eigenvalues_ha, r.eigenvalues_beta_ha);
    } else {
        Dos dos;
        dos.use_method_k_list = true;
        dos.n_bins = 400;
        const auto r = dos.compute(method, frame);
        if (!r.scf_converged)
            throw std::runtime_error("DOS SCF did not converge");
        std::cout << "ATV_DOS " << r.scf_energy_ha << ' ' << r.e_fermi_ha << ' '
                  << r.gap_ha << ' ' << r.n_elec_to_vbm;
        if (r.nspin == 2) {
            for (const auto* channel : {&r.dos_alpha, &r.dos_beta})
                std::cout << ' '
                          << ATV::cpu::gpw::integrate_dos_to(
                                 r.energy_ha, *channel, r.e_vbm_ha);
        }
        std::cout << '\n';
        for (std::size_t i = 0; i < r.energy_ha.size(); ++i) {
            std::cout << "ATV_BIN " << r.energy_ha[i] << ' ' << r.dos.at(i);
            if (r.nspin == 2)
                std::cout << ' ' << r.dos_alpha.at(i) << ' '
                          << r.dos_beta.at(i);
            std::cout << '\n';
        }
        std::cout << "ATV_EDGES " << r.e_vbm_ha << ' ' << r.e_cbm_ha << '\n';
        const auto& scf = method.last_result();
        if (scf.k_weights.size() == 2)
            for (auto count : scf.fixed_rks_columns())
                std::cout << "ATV_OCCUPIED " << count << '\n';
        emit("ATV_MESH", scf.k_frac, scf.eps_k, scf.eps_k_beta);
    }
    const auto& mesh = method.last_result();
    std::cout << "SCF_ITERATIONS " << mesh.iters << '\n';
    for (std::size_t i = 0; i < mesh.k_weights.size(); ++i) {
        std::cout << "ATV_QUADRATURE " << mesh.k_weights[i];
        for (double coordinate : mesh.k_frac.at(i))
            std::cout << ' ' << coordinate;
        std::cout << '\n';
    }
}
} // namespace
