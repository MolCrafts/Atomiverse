/// @brief Velocity Verlet with a rotating cube in a mobile Lennard-Jones liquid.
// atv_perf run --case md.fix-move-rotate-cpu --size 36 --steps 100 --threads 1
// AMD EPYC 9655, 46,656 unit masses at density 0.8, shifted LJ (epsilon = sigma = 1),
// cutoff 2.5, skin 0.3, dt 0.002. Rotate 512 about (1,2,2) with period 100.
// After 100 warm-up steps, best of five alternating 100-step calls on one thread:
// Python MD.run 0.660819 s, LAMMPS 22 Jul 2025 Update 4 (nve on mobile atoms,
// move rotate and setforce on rotor) 1.62721 s. Separate native timer 0.651565 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_move.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.fix-move-rotate-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Prescribed rotation of the central eight sites per dimension in an LJ liquid",
                  {"lj"}})
{
    const int side = s.size(36);
    auto frame = component::liquid(side);
    const int n = frame.nlocal();
    const double center = side * std::cbrt(1.0 / 0.8) / 2;
    const auto inside = [side](int k) { return k >= side / 2 - 4 && k < side / 2 + 4; };
    auto types = component::values(frame, kAtom_type);
    for (int i = 0; i < n; ++i)
        types[i] = inside(i % side) && inside(i / side % side) && inside(i / side / side) ? 1 : 2;

    const auto radii = [&] {
        std::vector<double> result(n);
        const auto tags = component::values(frame, kAtom_tag);
        const auto x = component::values(frame, kAtom_x);
        const auto y = component::values(frame, kAtom_y);
        const auto z = component::values(frame, kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            if (frame.span(kAtom_type)[i] == 1)
                result[tags[i]] = std::hypot(x[i] - center, y[i] - center, z[i] - center);
        }
        return result;
    };
    const auto initial = radii();
    cpu::md::FixMove move{{center, center, center}, {1, 2, 2}, 100, 1, component::kLiquid.dt};
    cpu::md::MD md;
    component::mount<component::Cpu>(md, move, component::kLiquid.dt);
    md.run(frame, 0);
    Timer timer(s, md, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0.0, "count", "Finite positions and velocities");
    const auto final_radii = radii();
    double error = 0;
    for (int i = 0; i < n; ++i)
        error = std::max(error, std::abs(initial[i] - final_radii[i]));
    s.check_invariant("radius", error, 1e-10, "lj", "The rotor preserves distances to the fixed center");
    s.metric("atoms", n, "count");
}
} // namespace
} // namespace atv_perf
