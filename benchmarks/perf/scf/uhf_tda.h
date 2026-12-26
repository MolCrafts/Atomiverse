#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "water_chain.h"

namespace atv_perf::uhf_tda {

inline ATV::cpu::Frame geometry(std::string_view variant) {
    using namespace ATV;
    if (variant == "cold")
        return water_chain::make(1);
    if (variant != "h32")
        throw std::invalid_argument("expected cold or h32");
    cpu::Frame frame(32);
    for (int i = 0; i < 32; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = 3. * (i / 2);
        frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = i % 2 * (i < 2 ? 1.10 : 0.74);
    }
    frame.box = cpu::Box::cubic(70.);
    return frame;
}

inline void require_spectrum(const ATV::cpu::scf::ExcitedStatesResult& r,
                             std::size_t roots) {
    const auto finite = [](double x) { return std::isfinite(x); };
    const auto& e = r.energy_ev;
    const auto& f = r.oscillator_strength;
    const auto& mu = r.transition_dipole_au;
    if (e.empty() || e.size() != roots || f.size() != roots
        || mu.shape()[0] != roots || mu.shape()[1] != 3
        || !std::all_of(e.begin(), e.end(), finite) || e.front() <= 0.
        || !std::is_sorted(e.begin(), e.end())
        || !std::all_of(f.begin(), f.end(), finite)
        || !std::all_of(mu.begin(), mu.end(), finite))
        throw std::runtime_error("invalid UHF-TDA spectrum");
}

template <class Solve>
void measure(Session& s, Solve solve) {
    const auto prototype = geometry(s.variant());
    const bool chain = s.variant() == "h32";
    const int alpha = chain ? 16 : 5;
    const int beta = alpha - 1;
    const int roots = chain ? 511 : 22;
    // Close roots mix to first order in the orbital error divided by
    // their separation. Energy convergence alone misses strength transfer.
    const double tol = chain ? 1e-13 : 1e-12;
    double energy = 0.;
    int iterations = 0;
    ATV::cpu::scf::ExcitedStatesResult result;
    auto sample = [&] {
        auto frame = prototype;
        std::tie(energy, iterations, result) =
            solve(frame, alpha, beta, tol, roots);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    require_spectrum(result, roots);
    s.metric("scf_iterations", iterations, "iterations");
    s.metric("scf_tol", tol, "Ha");
    s.metric("roots", result.energy_ev.size(), "states");
    const auto source =
        chain ? "PySCF 2.15.1 regressions/scf/tddft/uhf-tda-h32.json"
              : "PySCF 2.15.1 regressions/scf/tddft/uhf-tda-water.json";
    s.check_oracle("uhf", energy,
                   chain ? -17.329263351082034 : -74.65589871362087, 1e-6, 0.,
                   "Ha", source);
    s.check_oracle("first_root", result.energy_ev.front(),
                   (chain ? 0.10829984283489257 : 0.08638101598126702)
                       * ATV::units::kHartreeInEv,
                   1e-4, 0., "eV", source);
    if (chain) {
        s.check_oracle("last_root", result.energy_ev.back(),
                       1.724611932340799 * ATV::units::kHartreeInEv, 1e-4, 0.,
                       "eV", source);
        const auto& f = result.oscillator_strength;
        s.check_oracle("total_strength",
                       std::accumulate(f.begin(), f.end(), 0.),
                       17.20340541436371, 1e-3, 0., "1", source);
    }
}
} // namespace atv_perf::uhf_tda
