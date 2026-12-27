/// @file benchmarks/perf/pw/pz81.h
/// @brief Replicate the skew QE PZ81 decks in the first two lattice directions.
#pragma once

#include "../harness/perf.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace atv_perf {

template <class Method>
void pz81_derivatives(Session& s) {
    using namespace ATV;
    const bool spin = s.variant() == "h3";
    const int n = s.size(2);
    if (n < 1 || n > 8)
        throw UsageError("PW replication must be in [1,8]");
    const int copies = n * n;
    const int atoms = spin ? 3 : 2;
    const int electrons = copies * (spin ? 3 : 6);
    constexpr double al[][3] = {{.35, .42, .65}, {2.32, 1.93, 1.76}};
    constexpr double h[][3] = {
        {1.2, 1.1, 1}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}};
    cpu::Frame frame(copies * atoms);
    Mat3 cell{};
    cell(0, 0) = 4.2 * n;
    cell(0, 1) = .3 * n;
    cell(1, 1) = 4 * n;
    cell(0, 2) = .2;
    cell(1, 2) = .1;
    cell(2, 2) = 3.8;
    frame.box.set_cell(cell);
    for (int c = 0; c < copies; ++c)
        for (int j = 0; j < atoms; ++j) {
            int i = c * atoms + j;
            const double* r = spin ? h[j] : al[j];
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = spin ? 1 : 13;
            frame.span(kAtom_mass)[i] = spin ? 1.008 : 26.9815385;
            frame.span(kAtom_x)[i] = r[0] + 4.2 * (c / n) + .3 * (c % n);
            frame.span(kAtom_y)[i] = r[1] + 4 * (c % n);
            frame.span(kAtom_z)[i] = r[2];
        }
    const auto path = source_path("tests/data/pw/Al_pz_nc.upf");
    const double tolerance = s.param_number("tol", 1e-9);
    double energy = 0, population = 0, moment = 0;
    int iterations = 0;
    auto sample = [&] {
        std::shared_ptr<const electronic::NormConservingPotential> nc;
        if (spin)
            nc = std::make_shared<cpu::pw::GthPseudopotential>(
                molrs::Element::H, "GTH-PBE-q1");
        else
            nc = std::make_shared<cpu::pw::UpfPseudopotential>(path);
        Method method{{nc}, spin ? 6. : 16., 1, cpu::xc::XCType::PZ81};
        method.fft_grid = {72 * n, 72 * n, 72};
        method.spin_polarized = spin;
        method.multiplicity = spin ? copies + 1 : 1;
        method.smearing = electronic::Smearing::fermi_dirac;
        method.degauss = .02;
        method.extra_bands = copies * (spin ? 3 : 5);
        method.mix_beta = .35;
        method.max_iter = spin ? 250 : 200;
        method.tol = tolerance;
        const auto& result = method.forces(frame);
        if (!result.converged || !std::isfinite(result.energy_ha))
            throw std::runtime_error("PZ81 force SCF failed");
        energy = result.energy_ha;
        population = result.n_elec_occ;
        moment = result.magnetization;
        iterations = result.iterations;
        auto stress = method.stress(frame);
        if (!method.last_result().converged
            || !std::all_of(stress.begin(), stress.end(),
                            [](double x) { return std::isfinite(x); }))
            throw std::runtime_error("PZ81 stress SCF failed");
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("bands_per_channel", copies * (spin ? 5 : 8), "count");
    s.metric("force_iterations", iterations, "count");
    s.metric("energy", energy, "Ha");
    s.metric("magnetization", moment, "electrons");
    s.check_invariant("population", population - electrons, 1e-8, "electrons",
                      "NC valence charge per replicated cell");
    if (copies == 1)
        s.check_oracle("energy", energy, spin ? -1.428805885 : -3.93508309,
                       1e-5, 0, "Ha",
                       "QE 7.6 regressions/pw/pz81/REFERENCE.md");
}
} // namespace atv_perf
