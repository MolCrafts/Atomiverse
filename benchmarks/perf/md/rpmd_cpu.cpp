/// @brief Translated argon beads in a sheared cell at 0.02071 atoms/Å³.
// atv_perf run --case md.rpmd-cpu --size 25 --param depth=5 --param beads=16 --threads 1 --warmup 3
// Python Rpmd.run(frame, 100), 16 × 3,125 atoms, 300 warm-up steps, best of three.
// Unshifted LJ, 1 fs, 120 K, 240 K initial velocities (NumPy default_rng seed 20261029).
// AMD EPYC 9655, one thread, load 98–144. Python 0.991 s, OpenMM 8.6.1 CPU
// RPMDIntegrator with thermostat off and periodic NonbondedForce 19.864 s.
// Native shifted LJ and OpenMM 8.6.1 CPU CustomNonbondedForce, same ring and CPU,
// one thread, load 114–203, best of five alternating intervals 1.050 s and 21.392 s.
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"
#include <limits>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.rpmd-cpu", Backend::cpu, Scope::warm_e2e, "Triclinic LJ ring", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    const double depth = s.param_number("depth", side);
    const double count = s.param_number("beads", 4);
    if (depth < 5 || depth > 1290 || depth != std::floor(depth))
        throw UsageError("choose an integer lattice depth in [5,1290]");
    if (count < 2 || 3 * count > std::numeric_limits<int>::max() || count != std::floor(count))
        throw UsageError("choose an integer bead count of at least two with 3 axes per bead fitting in int");
    const int p = static_cast<int>(count);
    auto frame = liquid::make_liquid(side, .02071, false, static_cast<int>(depth));
    auto shear = Mat3::diagonal(1., 1., 1.);
    shear(0, 1) = .15;
    shear(0, 2) = .05;
    shear(1, 2) = .1;
    frame.box = cpu::Box(shear * frame.box.cell());
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const Vec3 q = shear * Vec3{x[i], y[i], z[i]};
        x[i] = q[0];
        y[i] = q[1];
    }
    std::vector<cpu::Frame> beads(p, frame);
    for (int b = 0; b < p; ++b)
    {
        auto xb = beads[b].span(kAtom_x);
        for (int i = 0; i < frame.nlocal(); ++i)
            xb[i] += .01 * b;
    }
    cpu::path::Rpmd ring(p, liquid::kTemperature, .001, 0, liquid::kUnits);
    ring.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    ring.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, .3});
    ring.initialize(std::move(beads), true);
    const auto steps = s.steps(100);
    auto advance = [&] { ring.run(frame, steps); };
    ring.run(frame, 0);
    s.warmup(advance);
    const double initial = ring.total_energy();
    const double kinetic = ring.kinetic();
    s.measure(static_cast<double>(steps), "step", advance);
    s.check_invariant("nve_energy_change", (ring.total_energy() - initial) / kinetic, 2e-3, "fraction of E_kin",
                      "Velocity Verlet with exact free-ring rotations conserves the Hamiltonian to second order.");
    s.metric("beads", p, "count");
    s.metric("atoms", frame.nlocal(), "count");
}
} // namespace
