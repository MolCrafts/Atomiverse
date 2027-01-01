#pragma once

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include <cmath>

namespace atv_perf
{
// Planar all-trans C(2p)H(2p+2), p double bonds, lengths in angstrom.
inline void set_polyene(ATV::cpu::Frame& frame)
{
    using namespace ATV;
    const int pairs = (frame.nlocal() - 2) / 4;
    frame.box = cpu::Box::cubic(10. * pairs + 20.);
    int row = 0;
    auto atom = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[row] = z;
        frame.span(kAtom_tag)[row] = row + 1;
        frame.span(kAtom_x)[row] = x;
        frame.span(kAtom_y)[row] = y;
        frame.span(kAtom_z)[row] = 0;
        ++row;
    };
    const double cos30 = std::sqrt(0.75);
    double x = 0;
    double y = 0;
    for (int i = 0; i < 2 * pairs; ++i)
    {
        const double sign = i % 2 == 0 ? 1. : -1.;
        atom(6, x, y);
        atom(1, x, y - sign * 1.09);
        if (i == 0 || i == 2 * pairs - 1)
            atom(1, x - sign * cos30 * 1.09, y + sign * 0.545);
        const double r = i % 2 == 0 ? 1.34 : 1.46;
        x += cos30 * r;
        y += sign * 0.5 * r;
    }
}

inline void gfn1_polyene(Session& s)
{
    using namespace ATV;
    const int pairs = s.size(280);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN1 model{0, 1, 300};
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.metric("gap", model.last_homo_lumo_gap(), "eV");
    if (pairs == 120)
    {
        s.check_oracle("gap", model.last_homo_lumo_gap(), 1.18696675, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 C240H242, 300 K, --acc 0.0001 --iterations 500 --grad --json");
    }
    if (pairs == 280)
    {
        s.check_oracle("gap", model.last_homo_lumo_gap(), 1.18180116, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 C560H562, 300 K, --acc 0.0001 --iterations 500 --grad --json");
    }
    s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
    s.check_invariant("level_count",
                      std::abs(static_cast<double>(model.last_orbital_energies().size()) - (12. * pairs + 4.)), 0.,
                      "count", "One level per spatial orbital");
}
} // namespace atv_perf
