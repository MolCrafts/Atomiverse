#include "../quadratic_cpu.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "replay.h"

int main() {
    replay([](cpu::Frame& f, Triple spring, double alpha, int budget) {
        cpu::minimizer::CG cg(alpha, minimizer::CGFormula::FletcherReeves);
        cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        opt.set_evaluator(Quadratic(spring));
        opt.set_optimizer_ref(cg);
        opt.build();
        return opt.run(f, budget);
    });
}
