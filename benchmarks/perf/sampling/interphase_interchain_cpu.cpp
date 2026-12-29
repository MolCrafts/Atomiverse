#include "../core/timer.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/interchain_bridge_move.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include <array>
#include <cmath>
#include <numbers>

namespace
{
using namespace atv_perf;
using namespace ATV;
// atv_perf run --case sampling.interphase-interchain-cpu --threads 1 --steps 100 --warmup 1 --repeats 5
// AMD EPYC 9655, 50,004 beads, one thread, best of five blocks of 100 trials after warm-up.
// Native 1.780 s, Python MC.run 1.766 s for the same deck. Analytic reference, no reference timing.
ATV_PERF_CASE(s, {"sampling.interphase-interchain-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Exchange matched polymer tails at density 0.8",
                  {"harmonic"}})
{
    const int pairs = s.size(4167);
    const int n = 12 * pairs;
    const int side = static_cast<int>(std::ceil(std::cbrt(pairs)));
    const double length = std::cbrt(n / .8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(length);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    const std::array<Vec3, 6> path = {
        Vec3{0, 0, 1}, {0, 0, 0},  {5. / 12, .909059342886309, 0}, {13. / 12, .60349317721024, -.679841800678349},
        {1.5, 0, 0},   {3.5, 0, 1}};
    for (int k = 0; k < pairs; ++k)
    {
        const int layer = k / side / side;
        const Vec3 center = Vec3{.5 + k % side, .5 + k / side % side, .5 + layer} * (length / side);
        const double c = std::cos(.37 * k);
        const double sn = std::sin(.37 * k);
        for (int i = 0; i < 12; ++i)
        {
            const int row = k * 12 + i;
            const auto p = path[i % 6] - Vec3{i >= 6 ? .3 : 0., 0, 0};
            auto r = center + Vec3{c * p.x() - sn * p.y(), sn * p.x() + c * p.y(), p.z()};
            frame.box.wrap_into(r.x(), r.y(), r.z(), nullptr);
            frame.span(kAtom_x)[row] = r.x();
            frame.span(kAtom_y)[row] = r.y();
            frame.span(kAtom_z)[row] = r.z();
            frame.span(kAtom_mass)[row] = 1;
            frame.span(kAtom_tag)[row] = row + 1;
            frame.span(cpu::kAtomGroupMask)[row] = i % 6 == 2 ? 1 : i % 6 == 3 ? 2 : 0;
        }
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 1; i <= n; i += 6)
    {
        for (int j = i; j < i + 5; ++j)
            frame.add_bond(j, j + 1, 0);
        for (int j = i; j < i + 4; ++j)
            frame.add_angle(j, j + 1, j + 2, 0);
    }
    const auto original = frame;
    cpu::mc::MC mc(1., 42);
    mc.set_units("lj");
    if (s.threads() > 0)
        mc.set_threads(s.threads());
    mc.set_neighbor(cpu::NeighborList<>{.5, .1});
    mc.set_mover(cpu::mc::InterchainBridgeMove{.5, std::numbers::pi / 2});
    mc.set_evaluator(cpu::BondHarmonic{{.5}, {0.}});
    mc.set_evaluator(cpu::AngleHarmonic{{1.}, {std::numbers::pi / 2}});
    mc.build();
    mc.run(frame, 0);
    Timer timer(s, mc, frame, s.steps(100));
    timer.warmup();
    const auto accepted = mc.accepts();
    const auto attempted = mc.attempts();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("accepted", mc.accepts() - accepted, "count");
    s.metric("attempted", mc.attempts() - attempted, "count");
    s.check_invariant("exchange", mc.accepts() > accepted && mc.changed_connectivity() ? 0 : 1, 0, "flag",
                      "At least one accepted exchange");
    s.check_invariant("energy", mc.current_energy() - frame.meta.get(kEnergy), 0, "lj",
                      "Frame and accepted energy agree");
    double drift = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 0; i < n; ++i)
        {
            if (i % 6 != 2 && i % 6 != 3)
                drift = std::max(drift, std::abs(frame.span(key)[i] - original.span(key)[i]));
        }
    }
    s.check_invariant("anchors", drift, 0, "lj", "Only P and Q move");
}
} // namespace
