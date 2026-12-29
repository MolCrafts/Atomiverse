/// @brief Velocity Verlet with a rotating cube in a mobile Lennard-Jones liquid.
// atv_perf run --case md.fix-move-rotate-cpu --size 36 --steps 100 --threads 1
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
            if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i]))
                throw std::runtime_error("Nonfinite liquid position");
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
    const auto final_radii = radii();
    double error = 0;
    for (int i = 0; i < n; ++i)
        error = std::max(error, std::abs(initial[i] - final_radii[i]));
    s.check_invariant("radius", error, 1e-10, "lj", "The rotor preserves distances to the fixed center");
    s.metric("atoms", n, "count");
}
} // namespace
} // namespace atv_perf
