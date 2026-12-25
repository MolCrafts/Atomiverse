#include "../quadratic.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "replay.h"

int main() {
    replay_cases(
        [](ATV::cpu::Frame& f, const Case& c, int budget) {
            gpu::minimizer::Minimize opt;
            opt.set_units("metal");
            opt.set_evaluator(Quadratic(c.spring));
            opt.set_optimizer(gpu::minimizer::CG(
                c.alpha, ATV::minimizer::CGFormula::FletcherReeves));
            opt.build();
            return opt.run(f, budget);
        },
        fr_cases);
}
