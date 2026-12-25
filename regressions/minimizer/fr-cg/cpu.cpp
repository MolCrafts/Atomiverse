#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "replay.h"

using namespace ATV;

namespace {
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
