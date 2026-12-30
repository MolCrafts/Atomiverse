#include "../core/timer.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/interchain_bridge_move.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace
{
using namespace atv_perf;
using namespace ATV;
// atv_perf run --case sampling.interphase-interchain-cpu --variant lj --threads 1 --steps 100 --warmup 1 --repeats 5
// AMD EPYC 9655, 50,688 beads, one busy thread, best of five warm 100-trial blocks.
// Native 2.116 s. Python MC.run(frame, 100) on the same deck 2.448 s before, 2.070 s after
// (alternating, one-minute load 134–164). Axial two-bridge v1 is a closed form with no timing.
ATV_PERF_CASE(s, {"sampling.interphase-interchain-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Exchange matched polymer tails at density 0.8",
                  {"lj", "harmonic"}})
{
    const bool lj = s.variant() == "lj";
    // LJ size counts complete layers of 24 by 16 matched chain pairs.
    const int size = s.size(lj ? 11 : 4167);
    const int per_layer = lj ? 24 * 16 : 1;
    if (size < (lj ? 2 : 1) || size > std::numeric_limits<int>::max() / (12 * per_layer))
        throw UsageError("Use at least two LJ layers or one harmonic pair within the bead index range");
    const int pairs = per_layer * size;
    const int n = 12 * pairs;
    const int side = static_cast<int>(std::ceil(std::cbrt(pairs)));
    const double length = std::cbrt(n / .8);
    cpu::Frame frame(n);
    const double spacing = std::cbrt(.5 / .8);
    frame.box = lj ? cpu::Box::orthorhombic(48 * spacing, 48 * spacing, 4 * size * spacing) : cpu::Box::cubic(length);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    const std::array<Vec3, 6> path = {
        Vec3{0, 0, 1}, {0, 0, 0},  {5. / 12, .909059342886309, 0}, {13. / 12, .60349317721024, -.679841800678349},
        {1.5, 0, 0},   {3.5, 0, 1}};
    // Two paths tile a 2 x 3 x 4 block of the FCC half-cell grid. Mirror
    // alternate blocks along x to keep even parity across the odd y stride.
    const std::array<Vec3, 12> sites = {Vec3{0, 0, 0}, {1, 0, 1}, {0, 0, 2}, {1, 0, 3}, {0, 1, 3}, {0, 1, 1},
                                        {0, 2, 0},     {1, 2, 1}, {0, 2, 2}, {1, 2, 3}, {1, 1, 2}, {1, 1, 0}};
    constexpr std::array<int, 6> masks{0, 0, 1, 2, 0, 0};
    for (int k = 0; k < pairs; ++k)
    {
        const int layer = lj ? k / per_layer : k / side / side;
        const Vec3 center = Vec3{.5 + k % side, .5 + k / side % side, .5 + layer} * (length / side);
        const double c = std::cos(.37 * k);
        const double sn = std::sin(.37 * k);
        for (int i = 0; i < 12; ++i)
        {
            const int row = k * 12 + i;
            Vec3 r;
            if (lj)
            {
                const int y = k / 24 % 16;
                r = sites[i];
                if (y % 2)
                    r.x() = 1 - r.x();
                r = (r + Vec3{.5 + 2 * (k % 24), .5 + 3 * y, .5 + 4 * layer}) * spacing;
                // Break exact lattice symmetries without close contacts.
                for (int d = 0; d < 3; ++d)
                    r[d] += .005 * std::sin(3. * row + d);
                frame.span(kAtom_type)[row] = 0;
            }
            else
            {
                const auto p = path[i % 6] - Vec3{i >= 6 ? .3 : 0., 0, 0};
                r = center + Vec3{c * p.x() - sn * p.y(), sn * p.x() + c * p.y(), p.z()};
                frame.box.wrap_into(r.x(), r.y(), r.z(), nullptr);
            }
            frame.span(kAtom_x)[row] = r.x();
            frame.span(kAtom_y)[row] = r.y();
            frame.span(kAtom_z)[row] = r.z();
            frame.span(kAtom_mass)[row] = 1;
            frame.span(kAtom_tag)[row] = row + 1;
            frame.span(cpu::kAtomGroupMask)[row] = masks[i % 6];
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
    mc.set_neighbor(cpu::NeighborList<>{lj ? 2.5 : .5, lj ? .3 : .1});
    mc.set_mover(cpu::mc::InterchainBridgeMove{lj ? 1.8 : .5, lj ? 1.4 : std::numbers::pi / 2});
    mc.set_evaluator(cpu::BondHarmonic{{.5}, {0.}});
    mc.set_evaluator(cpu::AngleHarmonic{{1.}, {std::numbers::pi / 2}});
    if (lj)
        mc.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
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
            if (masks[i % 6] == 0)
                drift = std::max(drift, std::abs(frame.span(key)[i] - original.span(key)[i]));
        }
    }
    s.check_invariant("anchors", drift, 0, "lj", "Only P and Q move");
}
} // namespace
