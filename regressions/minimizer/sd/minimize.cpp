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
            backend::minimizer::SteepestDescent sd(alpha, c.max_step);
            backend::minimizer::Minimize opt;
            opt.set_units("metal");
            opt.set_evaluator(Quadratic(c.spring));
            opt.set_optimizer_ref(sd);
            opt.build();
            const auto completed = opt.run(f, budget);
#ifdef __CUDACC__
            if (sd.trace().size() != static_cast<std::size_t>(completed))
                throw std::runtime_error(
                    "trace length disagrees with completed moves");
#endif
            return completed;
        },
        {{"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
         {"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
         {"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
         {"bounded", {1, 1, 1}, {6, 5, 5}, 1, 2, 0.25},
         {"uphill", {1, 1, 1}, {6, 5, 5}, 3, 2}});
#ifdef __CUDACC__
    for (int budget : {0, 32, 33, 100000}) {
        ATV::cpu::Frame frame(1);
        frame.box = ATV::cpu::Box::cubic(20);
        frame.span(ATV::kAtom_mass)[0] = 1;
        frame.span(ATV::kAtom_x)[0] = 6;
        frame.span(ATV::kAtom_y)[0] = frame.span(ATV::kAtom_z)[0] = 5;
        backend::minimizer::SteepestDescent sd(1, 1. / 32);
        backend::minimizer::Minimize opt;
        opt.set_units("lj");
        opt.set_evaluator(Quadratic({1, 1, 1}));
        opt.set_optimizer_ref(sd);
        opt.add_criterion(
            backend::ForceConverged{1e-10, 1e-10, 1e-10, 1e-10, 1e-12});
        opt.build();
        const auto count = opt.run(frame, budget);
        if (count != std::min(budget, 33) || opt.converged() != (budget >= 33)
            || sd.trace().size() != static_cast<std::size_t>(count)
            || (count && sd.trace().back().step != count - 1)
            || frame.span(ATV::kAtom_x)[0] != (budget ? 5 : 6))
            throw std::runtime_error(
                "incorrect stop or trace across chunk boundary");
    }
#endif
}
