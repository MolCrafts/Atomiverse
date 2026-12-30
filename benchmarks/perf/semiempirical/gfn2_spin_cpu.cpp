#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <cmath>
#include <limits>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Neutral H–(Gly)n–OH doublet with one central Cα hydrogen removed.
ATV_PERF_CASE(s, {"semiempirical.gfn2-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Spin-polarized GFN2 radical forces, size in glycine residues",
                  {"polyglycine"},
                  0.03,
                  1e-5})
{
    const int residues = s.size(96);
    if (residues < 1 || residues > (std::numeric_limits<int>::max() - 5) / 19)
        throw UsageError("Choose a positive residue count fitting the AO dimension");
    cpu::Frame frame(7 * residues + 2);
    frame.box = cpu::Box::cubic(7.22 * residues + 32.);
    int i = 0;
    const auto atom = [&](int number, double mass, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = mass;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
        ++i;
    };
    // Alternate peptide planes and cap the NH2 and COOH termini.
    double direction = 1.;
    for (int r = 0; r < residues; ++r)
    {
        const double x = 3.61 * r;
        const double y = 0.70 * (r % 2);
        atom(7, 14.007, x, y, 0.);
        atom(1, 1.008, x - 0.04, y - 1.01 * direction, 0.);
        atom(6, 12.011, x + 1.20, y + 0.81 * direction, 0.);
        atom(1, 1.008, x + 1.18, y + 1.44 * direction, 0.89);
        if (r != residues / 2)
            atom(1, 1.008, x + 1.18, y + 1.44 * direction, -0.89);
        atom(6, 12.011, x + 2.48, y, 0.);
        atom(8, 15.999, x + 2.50, y - 1.23 * direction, 0.);
        direction = -direction;
    }
    atom(1, 1.008, -0.86, 0.51, 0.);
    atom(8, 15.999, 3.61 * residues, 0.70 * (residues % 2), 0.);
    atom(1, 1.008, 3.61 * residues + 0.82, 0.70 * (residues % 2) + 0.50 * direction, 0.);

    cpu::semiempirical::GFN2 model{0, 2, cpu::semiempirical::DftbBoundary::cluster, 1.};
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
} // namespace
