#ifdef __CUDACC__
#include "../quadratic.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
namespace backend = ATV::cuda;
#else
#include "../quadratic_cpu.h"
#include "atomiverse/cpu/minimize/sd.h"
namespace backend = ATV::cpu;
#endif

int main() {
    replay_cases(
        [](ATV::cpu::Frame& f, const Case& c, int budget) {
            const double alpha =
                c.alpha
                / ATV::units::from_style("metal").velocity_impulse.scale();
#ifdef __CUDACC__
            backend::minimizer::SteepestDescent sd(alpha);
#else
            backend::minimizer::SteepestDescent sd(alpha, c.max_step);
#endif
            backend::minimizer::Minimize opt;
            opt.set_units("metal");
            opt.set_evaluator(Quadratic(c.spring));
            opt.set_optimizer_ref(sd);
            opt.build();
            return opt.run(f, budget);
        },
        {{"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
         {"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
         {"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
#ifndef __CUDACC__
         {"bounded", {1, 1, 1}, {6, 5, 5}, 1, 2, 0.25},
#endif
         {"uphill", {1, 1, 1}, {6, 5, 5}, 3, 2}});
}
