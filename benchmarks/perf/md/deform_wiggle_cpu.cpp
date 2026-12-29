/// @brief Velocity Verlet under sinusoidal extension of a liquid.
// atv_perf run --case md.deform-wiggle-cpu --size 36 --steps 100 --threads 1
// LJ liquid at density 0.8, shifted cutoff 2.5, skin 0.3, dt 0.002.
// LAMMPS 2025-07-22 fix nve and fix deform 1 x wiggle 0.1 0.2 remap x units box.
// AMD EPYC 9655, 46,656 atoms, one thread. After a 100-step warmup, best of
// five alternating cycles: native 0.697599 s, Python MD.run 0.780710 s, reference 2.26701 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/deform_wiggle.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.deform-wiggle-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "One cycle of sinusoidal extension of an LJ liquid",
                  {"lj"}})
{
    auto frame = component::liquid(s.size(36));
    const double edge = frame.box.length(0);
    const auto steps = s.steps(100);
    constexpr double dt = component::kLiquid.dt;
    cpu::md::DeformWiggle drive{0, 0.1, static_cast<double>(steps) * dt};
    cpu::md::MD md;
    component::mount<component::Cpu>(md, drive, dt);
    md.run(frame, 0);
    Timer timer(s, md, frame, steps);
    timer.warmup();
    timer.measure();
    s.check_invariant("edge", frame.box.length(0) - edge, 1e-12, "lj", "Edge returns after each cycle");
    s.metric("atoms", frame.nlocal(), "count");
}
} // namespace
} // namespace atv_perf
