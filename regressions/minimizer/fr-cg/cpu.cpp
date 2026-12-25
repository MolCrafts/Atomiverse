// Public Minimize replay for the prescribed OpenMM coordinates in REFERENCE.md.
#include <array>
#include <iomanip>
#include <iostream>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/minimize.h"

using namespace ATV;

namespace {
using Triple = std::array<double, 3>;

class Quadratic final : public cpu::Potential {
  public:
    explicit Quadratic(Triple spring) : spring_(spring) {}
    std::string name() const override { return "quadratic"; }
    void launch(const cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        const Triple d{f.span(kAtom_x)[0] - 5, f.span(kAtom_y)[0] - 5,
                       f.span(kAtom_z)[0] - 5};
        const std::array force{f.span(kAtom_fx), f.span(kAtom_fy),
                               f.span(kAtom_fz)};
        for (int i = 0; i < 3; ++i) {
            force[i][0] -= spring_[i] * d[i];
            f.meta.get(kEnergy) += 0.5 * spring_[i] * d[i] * d[i];
        }
    }

  private:
    Triple spring_;
};
} // namespace

int main() {
    struct Case {
        const char* name;
        Triple spring, start;
        double alpha;
        int steps;
    };
    for (const Case& c : {Case{"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
                          Case{"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
                          Case{"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
                          Case{"restart", {1, 1, 1}, {6, 5, 5}, 3, 2}}) {
        for (int budget = 0; budget <= c.steps; ++budget) {
            cpu::Frame f(1);
            f.box = cpu::Box::cubic(20);
            f.span(kAtom_mass)[0] = 1;
            f.span(kAtom_type)[0] = 1;
            f.span(kAtom_x)[0] = c.start[0];
            f.span(kAtom_y)[0] = c.start[1];
            f.span(kAtom_z)[0] = c.start[2];
            cpu::minimizer::CG cg(c.alpha,
                                  minimizer::CGFormula::FletcherReeves);
            cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
            cpu::minimizer::Minimize opt;
            opt.set_units("metal");
            opt.set_evaluator(Quadratic(c.spring));
            opt.set_optimizer_ref(cg);
            opt.build();
            const auto steps = opt.run(f, budget);
            std::cout << std::setprecision(17) << c.name << ' ' << steps << ' '
                      << f.span(kAtom_x)[0] << ' ' << f.span(kAtom_y)[0] << ' '
                      << f.span(kAtom_z)[0] << ' ' << f.meta.get(kEnergy) << ' '
                      << f.span(kAtom_fx)[0] << ' ' << f.span(kAtom_fy)[0]
                      << ' ' << f.span(kAtom_fz)[0] << '\n';
        }
    }
}
