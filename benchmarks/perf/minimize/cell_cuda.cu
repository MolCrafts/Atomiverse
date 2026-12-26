#include "../harness/perf.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "cell_lj.h"

namespace {
namespace gpu = ATV::cuda;
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s,
              {"minimize.cell-cuda",
               Backend::cuda,
               Scope::warm_e2e,
               "Variable-cell relaxation of periodic LJ at reduced density 0.8",
               {"iso", "aniso", "joint"},
               0.03,
               1e-5}) {
    log_init(LogConfig{.level = spdlog::level::warn});
    const int side = s.size(23);
    const BigInt budget = s.steps(10);
    if (side * kFccA < 2 * (kLjCutoff + kLjSkin))
        throw UsageError("cell below twice cutoff + skin");
    gpu::minimizer::Minimize opt;
    opt.set_units("lj");
    constexpr double gain = 0.001;
    if (s.variant() == "aniso") {
        opt.set_optimizer(gpu::minimizer::AnisotropicCellRelax{0, gain});
        opt.add_criterion(gpu::StressConverged{0, 1e-10});
    } else {
        if (s.variant() == "joint") {
            gpu::minimizer::JointIsotropicRelax joint(0, 0.002);
            joint.alpha0 = gain;
            opt.set_optimizer(std::move(joint));
            opt.add_criterion(gpu::ForceConverged{});
        } else {
            opt.set_optimizer(gpu::minimizer::IsotropicCellRelax{0, gain});
        }
        opt.add_criterion(gpu::PressureConverged{0, 1e-10});
    }
    opt.set_evaluator(gpu::PairLJCut{1, 1, kLjCutoff}
                          .set_compute_stress(true)
                          .set_energy_shift(false));
    opt.set_neighbor(gpu::NeighborList{kLjCutoff, kLjSkin});
    opt.build();
    s.warmup([&] {
        auto frame = lj_frame(side);
        opt.run(frame, budget);
    });
    std::vector<cpu::Frame> frames;
    for (int k = 0; k < s.repeats(); ++k)
        frames.push_back(lj_frame(side));
    std::size_t next = 0;
    BigInt done = 0;
    s.measure(1, "run", [&] { done = opt.run(frames[next++], budget); });
    s.metric("atoms", frames.back().nlocal(), "count");
    s.metric("completed", done, "count");
    s.check_invariant("completed_budget", done - budget, 0, "count",
                      "bulk pressure remains outside tolerance");
}
} // namespace
