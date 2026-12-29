/// @brief One neutral exchange species in a fixed Lennard-Jones host lattice.
#include <cmath>
#include <vector>

#include "../core/timer.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace
{
using namespace atv_perf;
using namespace ATV;

ATV_PERF_CASE(s, {"sampling.mixture-gcmc-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Guest insertion and deletion in a fixed host lattice",
                  {}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("Mixture GCMC needs a lattice side in [6,1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1.0 / 0.8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    const auto position = [spacing](int index) { return static_cast<StorageReal>((index + 0.5) * spacing); };
    for (int i = 0; i < n; ++i)
    {
        const bool guest = i % 5 == 0;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = guest ? 2 : 1;
        frame.span(kAtom_atomic_number)[i] = guest ? 2 : 18;
        frame.span(kAtom_mass)[i] = guest ? 1 : 4;
        frame.span(kAtom_x)[i] = position(i % side);
        frame.span(kAtom_y)[i] = position(i / side % side);
        frame.span(kAtom_z)[i] = position(i / side / side);
    }
    cpu::mc::MC chain{29u};
    chain.set_units("lj");
    const double lambda = units::lambda_thermal(1, 1, chain.units());
    chain.set_gcmc(1, std::log(0.16 * lambda * lambda * lambda), 1);
    chain.set_mover(cpu::mc::InsertDeleteMove{2, 2, 1, true});
    chain.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    chain.set_evaluator(cpu::PairLJCut{{{1, 1, 1, 1.1}, {2, 2, 0.25, 0.9}}, 2.5});
    chain.build();
    chain.run(frame, 0);
    Timer timer(s, chain, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    std::vector<bool> seen(n);
    int hosts = 0;
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (frame.span(kAtom_type)[row] != 1)
            continue;
        const auto tag = frame.span(kAtom_tag)[row];
        if (tag <= 0 || tag > n)
            throw std::runtime_error("Unexpected host tag");
        const int i = static_cast<int>(tag - 1);
        if (i % 5 == 0 || seen[i] || frame.span(kAtom_x)[row] != position(i % side) ||
            frame.span(kAtom_y)[row] != position(i / side % side) ||
            frame.span(kAtom_z)[row] != position(i / side / side))
            throw std::runtime_error("Host identity or position changed");
        seen[i] = true;
        ++hosts;
    }
    const int expected_hosts = n - (n + 4) / 5;
    s.check_invariant("hosts", hosts - expected_hosts, 0, "count", "All original hosts remain in place");
}
} // namespace
