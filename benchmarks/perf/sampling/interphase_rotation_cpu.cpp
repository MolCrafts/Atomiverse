#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/units/frame.h"

#include <array>
#include <cmath>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.interphase-rotation-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "NVT concerted rotation of equal numbers of loops and ties",
                  {"polymer"}})
{
    // Tile two frozen slabs at z = (0.5, 1.5) and (4.5, 5.5) at number density 0.8.
    constexpr int nx = 125;
    constexpr int ny = 50;
    constexpr int strands = nx * ny;
    constexpr double dy = 5. / 6.;
    const std::array<Vec3, 8> loop{
        {{0, 0, 0}, {0, 0, 1}, {.125, 0, 2}, {0, 0, 3}, {0, dy, 3}, {-.125, dy, 2}, {0, dy, 1}, {0, dy, 0}}};
    // Offset the fifth bead laterally. A vertical central bond here leaves the tie closure unresolved.
    const std::array<Vec3, 8> tie{
        {{0, 0, 0}, {0, 0, 1}, {.125, 0, 2}, {0, dy, 2}, {.0625, dy, 3}, {-.125, 0, 3}, {0, 0, 4}, {0, 0, 5}}};
    cpu::Frame frame(8 * strands);
    frame.box = cpu::Box::orthorhombic(nx, 2 * dy * ny, 6);
    units::annotate(frame, "lj");
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int j = i / 8;
        const int k = i % 8;
        const int row = j / nx;
        const auto& point = (j % 2 ? tie : loop)[k];
        const bool upper = j % 4 == 2;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = point.x() + .5 + j % nx;
        frame.span(kAtom_y)[i] = point.y() + (.5 + 2 * row) * dy;
        frame.span(kAtom_z)[i] = upper ? 5.5 - point.z() : .5 + point.z();
        frame.span(cpu::kAtomGroupMask)[i] = k < 2 || k >= 6 ? (frame.span(kAtom_z)[i] < 3 ? 1 : 2) : 0;
    }
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (i % 8 != 7)
            frame.add_bond(i, i + 1, 0);
    }
    frame.build_special_list();
    const cpu::Frame initial(frame);
    const auto interactions = [](auto& driver) {
        driver.set_units("lj");
        // Keep the fresh evaluation in MC row order for the same pair summation order.
        cpu::NeighborList<> neighbors{2.5, .3};
        neighbors.forbid_row_reordering();
        driver.set_neighbor(std::move(neighbors));
        driver.set_evaluator(cpu::BondHarmonic{{.75}, {1.}});
        driver.set_evaluator(cpu::PairLJCut{1., .8, 2.5});
    };
    cpu::mc::MC chain(1., 191);
    interactions(chain);
    chain.set_mover(cpu::mc::InterphaseRotationMove{.35});
    chain.build();
    const auto steps = s.steps(200);
    chain.run(frame, 0);
    Timer timer(s, chain, frame, steps);
    timer.warmup();
    constexpr auto displace = cpu::mc::Transaction::Verb::Displace;
    const auto warmup_trials = chain.attempts();
    const auto warmup_proposals = chain.attempts(displace);
    const cpu::Frame sample_start(frame);
    timer.measure();
    double frozen = 0;
    double loop_motion = 0;
    double tie_motion = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const bool stem = initial.span(cpu::kAtomGroupMask)[i] != 0;
        const auto& origin = stem ? initial : sample_start;
        auto& distance = stem ? frozen : ((i / 8) % 2 ? tie_motion : loop_motion);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            distance = std::max(distance, std::abs(frame.span(key)[i] - origin.span(key)[i]));
        }
    }
    double bond_energy = 0;
    for (const auto* strand : {&loop, &tie})
    {
        for (std::size_t k = 1; k < strand->size(); ++k)
        {
            const double stretch = ((*strand)[k] - (*strand)[k - 1]).norm() - 1;
            bond_energy += (strands / 2.) * .75 * stretch * stretch;
        }
    }
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("trials", chain.attempts() - warmup_trials, "count");
    s.metric("proposals", chain.attempts(displace) - warmup_proposals, "count");
    s.check_invariant("loops", loop_motion > 0 ? 0 : 1, 0, "flag", "Loop beads moved during measurement");
    s.check_invariant("ties", tie_motion > 0 ? 0 : 1, 0, "flag", "Tie beads moved during measurement");
    s.check_invariant("stems", frozen, 0, "lj", "Frozen coordinates");
    s.check_invariant("bonds", frame.meta.get(kEnergyBond) - bond_energy, 1e-10, "lj", "Bond lengths are conserved");
    cpu::Frame fresh(frame);
    cpu::Evaluate evaluation;
    interactions(evaluation);
    evaluation.build();
    evaluation.run(fresh);
    s.check_cpu_twin("energy", chain.current_energy(), fresh.meta.get(kEnergy), 1e-10, 0., "lj",
                     "Harmonic and shifted LJ energy with a fresh neighbor list");
}
} // namespace
