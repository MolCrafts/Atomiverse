/// @brief Joint charge/LJ windows for a two-site neutral solute in a periodic liquid.
/// atv_perf run --case sampling.solvation-windows-cpu --threads 1 --warmup 1 --repeats 5
/// 50,653 sites, density 0.8, cutoff 2.5 sigma, skin 0.3 sigma.
/// Six charge and seven LJ grid points share (0, 1). Two frames per source give 24 snapshots.
/// At 300 K, compare each `energy_i_k` (snapshot i, target k) with the timed platform at 1e-8 relative error.
/// OpenMM 8.6.1.dev-b399af4 CPU misses this tolerance on all 288 totals. Its timing
/// is unqualified. The double-precision Reference platform supplies the accuracy checks.
#include "../core/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_solvation_windows.h"
#include "window_liquid.h"

#include <string>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.solvation-windows-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "All targets and both derivatives with source forces",
                  {"decouple"}})
{
    std::vector<std::array<double, 2>> targets;
    for (int i = 5; i >= 0; --i)
        targets.push_back({i / 5., 1});
    for (int i = 5; i >= 0; --i)
        targets.push_back({0, i / 6.});
    constexpr std::size_t per_source = 2;
    const auto snapshots = per_source * targets.size();
    std::vector<cpu::Frame> frames;
    frames.reserve(snapshots);
    const double sigma = window_liquid::spacing * std::cbrt(.8);
    const double cutoff = 2.5 * sigma;
    for (std::size_t id = 0; id < snapshots; ++id)
    {
        auto& frame = frames.emplace_back(window_liquid::n);
        window_liquid::fill(frame, static_cast<int>(id));
        frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        auto mask = frame.span(cpu::kAtomGroupMask);
        for (int i = 0; i < frame.nlocal(); ++i)
            mask[i] = i < 2 ? 1 : 2;
    }
    cpu::PairSolvationWindows pair(.5, sigma, sigma, cutoff, targets);
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{cutoff, .3 * sigma});
    eval.set_evaluator_ref(pair);
    eval.build();
    double decoupled = 0;
    double hard = 0;
    double partial = 0;
    std::vector<double> energy(snapshots * targets.size());
    auto sample = [&] {
        decoupled = 0;
        hard = 0;
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            pair.set_source(i / per_source);
            auto frame = frames[i];
            eval.run(frame);
            const auto& rows = pair.results();
            decoupled += std::abs(rows.back()[2]);
            hard += std::abs(rows.front()[2] - rows.front()[4] - rows.front()[5]);
            for (std::size_t k = 0; k < targets.size(); ++k)
                energy[i * targets.size() + k] = rows.at(k)[3];
            if (i == 0)
                partial = rows.front()[4];
        }
    };
    s.warmup(sample);
    s.measure(frames.size(), "snapshot", sample);
    for (std::size_t i = 0; i < snapshots; ++i)
    {
        for (std::size_t k = 0; k < targets.size(); ++k)
        {
            s.metric("energy_" + std::to_string(i) + "_" + std::to_string(k), energy[i * targets.size() + k],
                     "kcal/mol");
        }
    }
    s.check_invariant("snapshot_count", static_cast<double>(frames.size()) - 24, 0, "snapshot",
                      "Two distinct snapshots for each of twelve source states");
    s.check_invariant("decoupled", decoupled, 0, "kcal/mol", "Zero cross energy when both couplings vanish");
    s.check_invariant("hard", hard, 1e-10, "kcal/mol", "Both softening slopes vanish at unit coupling for p=2");
    s.check_oracle("initial_total_energy", energy.front(), -903050.9852351327, 0, 1e-8, "kcal/mol",
                   "OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce CutoffPeriodic, "
                   "first snapshot, both couplings 1, sum of fixed and cross getPotentialEnergy");
    s.check_oracle("initial_charge_derivative", partial, -2.482997016233176, 0, 1e-8, "kcal/mol",
                   "OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce CutoffPeriodic, solute x solvent, "
                   "first snapshot, both couplings 1, getEnergyParameterDerivatives");
}
} // namespace
