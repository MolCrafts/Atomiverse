// atv_perf run --case sampling.rigid-molecule-cpu --size 23 --threads 1 --warmup 1 --repeats 5
// 48,668 sites in 24,334 dimers at density 0.8. Best 100-trial sample on
// AMD EPYC 9655 with one thread, 1.941 s (one-minute load 147 to 134).
// The rigid-transform and shifted 12-6 reference is analytic and has no runtime.
#include "../core/perf.h"
#include "../minimize/cell_lj.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.rigid-molecule-cpu", Backend::cpu, Scope::steady_loop, "NVT rigid LJ dimers", {"fcc"}})
{
    const int side = s.size(23);
    if (side < 4 || side > 812)
        throw UsageError("Use an FCC side between 4 and 812");
    auto initial = minimize::lj_frame(side);
    units::annotate(initial, "lj");
    initial.rebuild_tag_index(0, initial.nlocal());
    for (int i = 0; i < initial.nlocal(); i += 2)
        initial.add_bond(i + 1, i + 2, 0);
    auto length = [](const cpu::Frame& f, int i) {
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        double dx = x[i + 1] - x[i];
        double dy = y[i + 1] - y[i];
        double dz = z[i + 1] - z[i];
        f.box.min_image(dx, dy, dz);
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    constexpr int trials = 100;
    cpu::Frame frame(0);
    std::unique_ptr<cpu::mc::MC> chain;
    auto prepare = [&] {
        chain.reset();
        frame = initial;
        chain = std::make_unique<cpu::mc::MC>(1.25, 23);
        chain->set_units("lj");
        chain->set_mover(
            cpu::mc::MoveSelector{}.add(cpu::mc::RigidTranslateMove{.1}, 1).add(cpu::mc::RigidRotateMove{.2}, 1));
        chain->set_neighbor(cpu::NeighborList<>{2.5, .3, 1, 0, true});
        cpu::PairLJCut pair{1, 1, 2.5};
        pair.set_special_bonds(0, 0, 0);
        chain->set_evaluator(std::move(pair));
        chain->build();
        chain->run(frame, 0);
    };
    auto run = [&] { chain->run(frame, trials); };
    s.warmup([&] {
        prepare();
        run();
    });
    s.measure({.units = trials, .unit = "trial", .run = run, .reset = prepare, .subtract = {}, .recorded = {}});
    double error = 0;
    for (int i = 0; i < frame.nlocal(); i += 2)
        error = std::max(error, std::abs(length(frame, i) - length(initial, i)));
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("accepted", chain->accepts(), "count");
    s.check_invariant("attempts", chain->attempts(cpu::mc::Transaction::Verb::Displace) - trials, 0, "count",
                      "One whole molecule per trial");
    s.check_invariant("finite energy", std::isfinite(chain->current_energy()) ? 0 : 1, 0, "count",
                      "Committed LJ energy");
    s.check_invariant("bond length", error, 1e-10, "lj", "Rigid transformations preserve distance");
}
} // namespace
