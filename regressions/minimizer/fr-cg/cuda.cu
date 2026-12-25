#include "../quadratic.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "replay.h"

int main() {
    replay([](ATV::cpu::Frame& f, Triple spring, double alpha, int budget) {
        gpu::minimizer::Minimize opt;
        opt.set_units("metal");
        opt.set_evaluator(Quadratic(spring));
        opt.set_optimizer(gpu::minimizer::CG(
            alpha, ATV::minimizer::CGFormula::FletcherReeves));
        opt.build();
        return opt.run(f, budget);
    });
}
