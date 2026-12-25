#include "../quadratic_cpu.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "replay.h"

int main() {
    replay_cases(
        [](cpu::Frame& f, const Case& c, int budget) {
            cpu::minimizer::CG cg(c.alpha,
                                  minimizer::CGFormula::FletcherReeves);
            cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
            cpu::minimizer::Minimize opt;
            opt.set_units("metal");
            opt.set_evaluator(Quadratic(c.spring));
            opt.set_optimizer_ref(cg);
            opt.build();
            return opt.run(f, budget);
        },
        fr_cases);
}
