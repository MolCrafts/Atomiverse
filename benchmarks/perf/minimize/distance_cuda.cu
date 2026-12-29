#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "distance_lj.h"
namespace
{
namespace gpu = ATV::cuda;
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::minimize;
ATV_PERF_CASE(s, {"minimize.distance-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Projected descent on periodic LJ dimers or chains",
                  {"lj", "tree"},
                  0.03,
                  1e-5})
{
    gpu::minimizer::Minimize opt;
    opt.set_evaluator(gpu::PairLJCut{1, 1, kLjCutoff});
    opt.set_neighbor(gpu::NeighborList{kLjCutoff, kLjSkin});
    measure_distance<gpu::minimizer::ProjectedGradient, gpu::minimizer::DistanceConverged>(s, opt);
}

} // namespace
