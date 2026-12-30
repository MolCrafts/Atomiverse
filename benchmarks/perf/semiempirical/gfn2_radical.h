#pragma once
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <cmath>
#include <numeric>

namespace atv_perf
{
inline ATV::cpu::Frame alkyl(int n)
{
    using namespace ATV;
    // Planar zigzag backbone with one terminal H omitted, C_n H_(2n+1).
    cpu::Frame frame(3 * n + 1);
    frame.box = cpu::Box::cubic(4. * n + 30.);
    auto atom = [&](int i, int number, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = number == 6 ? 12.011 : 1.008;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    };
    for (int i = 0; i < n; ++i)
    {
        const double sign = i % 2 ? -1. : 1.;
        const double x = 1.26 * i;
        const double y = 0.445 * sign;
        atom(3 * i, 6, x, y, 0.);
        atom(3 * i + 1, 1, x, y + 0.63 * sign, 0.89);
        atom(3 * i + 2, 1, x, y + 0.63 * sign, -0.89);
        if (i == n - 1)
            atom(3 * n, 1, x + 0.89, y - 0.63 * sign, 0.);
    }
    return frame;
}

inline void radical_forces(Session& s, ATV::cpu::Frame frame, double scale)
{
    using namespace ATV;
    cpu::semiempirical::GFN2 model{0, 2, cpu::semiempirical::DftbBoundary::cluster, scale};
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("residual", model.last_scc_residual(), model.tol(), "a.u.", "Maximum SCC residual");
    const auto& q = model.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.)), 1e-8, "e", "Neutral doublet");
}
} // namespace atv_perf
