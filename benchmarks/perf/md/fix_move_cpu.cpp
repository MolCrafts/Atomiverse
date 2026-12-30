/// @brief Velocity Verlet in an LJ liquid with one driven plane.
// atv_perf run --case md.fix-move-cpu --size 36 --steps 100 --threads 1
// 46,656 atoms, density 0.8, shifted unit LJ cutoff 2.5, skin 0.3, dt 0.002.
// LAMMPS 2025-07-22: move linear 0.4 -0.2 0.1 units box and setforce 0 0 0
// on the first layer, nve elsewhere. Warm up 100 steps before each sample.
// Five alternating trials (--warmup 1 --repeats 1) on one AMD EPYC 9655
// thread, one-minute load 181–200. Best 100 steps: Python MD.run 0.895090 s,
// native 0.769970 s, LAMMPS run 100 pre no post no 1.737117 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.fix-move-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet with a plane at prescribed velocity in an LJ liquid",
                  {"lj"}})
{
    const int side = s.size(36);
    auto frame = component::typed_liquid(side);
    const int count = side * side;
    std::vector<std::array<double, 3>> origins(count);
    for (int i = 0; i < count; ++i)
    {
        frame.span(kAtom_type)[i] = 2;
        origins[frame.span(kAtom_tag)[i]] = {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]};
    }

    constexpr std::array velocity{0.4, -0.2, 0.1};
    cpu::md::FixMove move{velocity[0], velocity[1], velocity[2], 2};
    cpu::md::MD md;
    component::mount<component::Cpu>(md, move, component::kLiquid.dt);
    md.run(frame, 0);
    const auto steps = s.steps(100);
    Timer timer(s, md, frame, steps);
    BigInt elapsed = 0;
    timer.set_reset([&] { elapsed += steps; });
    timer.warmup();
    timer.measure();

    const double time = static_cast<double>(elapsed) * component::kLiquid.dt;
    const auto& state = std::as_const(frame);
    double path_error = 0;
    double velocity_error = 0;
    double force_error = 0;
    int found = 0;
    for (int i = 0; i < state.nlocal(); ++i)
    {
        const auto tag = state.span(kAtom_tag)[i];
        if (tag >= count)
            continue;
        ++found;
        const auto shift = cpu::internal::image_offset(state.box, state.span(kAtom_image), i);
        const std::array x{state.span(kAtom_x)[i], state.span(kAtom_y)[i], state.span(kAtom_z)[i]};
        const std::array v{state.span(kAtom_vx)[i], state.span(kAtom_vy)[i], state.span(kAtom_vz)[i]};
        const std::array f{state.span(kAtom_fx)[i], state.span(kAtom_fy)[i], state.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
        {
            path_error = std::max(path_error, std::abs(x[d] + shift[d] - origins.at(tag)[d] - time * velocity[d]));
            velocity_error = std::max(velocity_error, std::abs(v[d] - velocity[d]));
            force_error = std::max(force_error, std::abs(f[d]));
        }
    }
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0, "count", "Finite positions and velocities");
    s.check_invariant("driven", found - count, 0, "atoms", "All driven tags remain present");
    s.check_invariant("path", path_error, 1e-10, "lj", "Unwrapped positions follow the prescribed path");
    s.check_invariant("velocity", velocity_error, 1e-10, "lj", "The driven velocities stay fixed");
    s.check_invariant("force", force_error, 1e-10, "lj", "The projected forces vanish");
    s.metric("atoms", state.nlocal(), "count");
    s.metric("energy", state.meta.get(kEnergy), "lj");
}
} // namespace
} // namespace atv_perf
