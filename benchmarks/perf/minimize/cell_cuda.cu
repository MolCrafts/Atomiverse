#include "../harness/perf.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "cell_lj.h"

namespace
{
namespace gpu = ATV::cuda;
using namespace ATV;
using namespace atv_perf::minimize;
using namespace atv_perf;

ATV_PERF_CASE(s, {"minimize.cell-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Variable-cell relaxation of periodic LJ at reduced density 0.8",
                  {"iso", "aniso", "joint"},
                  0.03,
                  1e-5})
{
    log_init(LogConfig{.level = spdlog::level::warn});
    const BigInt budget = s.steps(10);
    gpu::minimizer::Minimize opt;
    opt.set_units("lj");
    constexpr double gain = 0.001;
    if (s.variant() == "aniso")
    {
        opt.set_optimizer(gpu::minimizer::AnisotropicCellRelax{0, gain});
        opt.add_criterion(gpu::StressConverged{0, 1e-10});
    }
    else
    {
        if (s.variant() == "joint")
        {
            gpu::minimizer::JointIsotropicRelax joint(0, 0.002);
            joint.set_cell_step(gain);
            opt.set_optimizer(std::move(joint));
            opt.add_criterion(gpu::ForceConverged{});
        }
        else
        {
            opt.set_optimizer(gpu::minimizer::IsotropicCellRelax{0, gain});
        }
        opt.add_criterion(gpu::PressureConverged{0, 1e-10});
    }
    auto shifted = gpu::PairLJCut{1, 1, kLjCutoff};
    shifted.set_compute_stress(true);
    shifted.set_energy_shift(false);
    opt.set_evaluator(std::move(shifted));
    opt.set_neighbor(gpu::NeighborList{kLjCutoff, kLjSkin});
    opt.build();
    const auto done = measure_cell(s, [&](cpu::Frame& frame) { return opt.run(frame, budget); });
    s.check_invariant("completed_budget", done - budget, 0, "count", "bulk pressure remains outside tolerance");
}
} // namespace
