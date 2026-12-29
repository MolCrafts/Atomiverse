#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "internal_coordinates.h"

namespace
{
namespace gpu = ATV::cuda;
using namespace ATV;
using namespace atv_perf::minimize;
using namespace atv_perf;

void interactions(gpu::minimizer::Minimize& driver)
{
    driver.set_neighbor(gpu::NeighborList{2.5, 0.3});
    auto scaled = gpu::PairLJCut{0.01, 1, 2.5};
    scaled.set_special_bonds(0, 0, 0);
    driver.set_evaluator(std::move(scaled));
    driver.set_evaluator(gpu::BondHarmonic{{5.}, {1.15}});
    driver.set_evaluator(gpu::AngleHarmonic{{1.}, {1.2}});
    driver.set_evaluator(gpu::DihedralFourier{{{{0.1, 3, 0}}}});
    driver.build();
}

ATV_PERF_CASE(s, {"minimize.internal_coordinates.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Wilson-coordinate iterations on periodic four-site chains",
                  {"chains"},
                  0.03,
                  1e-5})
{
    struct Sample
    {
        cpu::Frame frame;
        gpu::minimizer::InternalCoordinates optimizer;
        gpu::minimizer::Minimize driver;
        explicit Sample(cpu::Frame f) : frame(std::move(f))
        {
            driver.set_optimizer_ref(optimizer);
            driver.add_criterion(gpu::ForceConverged{0, 0, 0, 0, 0});
            interactions(driver);
        }
    };
    measure_chains<Sample>(s);
}
} // namespace
