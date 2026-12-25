#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "replica.h"

namespace {
using namespace ATV;
class InteriorStep final : public cpu::Optimizer {
    int atoms_, budget_;

  public:
    InteriorStep(int atoms, int budget) : atoms_(atoms), budget_(budget) {}
    std::string name() const override { return "interior_step"; }
    void launch(const cpu::LaunchContext& ctx) override {
        if (ctx.step + 1 == budget_)
            return;
        auto& band = *ctx.runtime.path.replicas;
        for (int j = 1; j < band.size() - 1; ++j) {
            auto& f = band.frame(j);
            StorageReal* x = f.span(kAtom_x);
            const auto fx = f.span(kAtom_fx);
            for (int i = 0; i < atoms_; ++i)
                x[i] += .25 * fx[i];
        }
    }
};
} // namespace
namespace {
ATV_PERF_CASE(s, {"path.replica-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Harmonic replica band",
                  {"linear"}}) {
    cpu::PathDriver driver;
    driver.set_threads(s.threads());
    driver.on(path::Phase::force)
        .add(cpu::ZeroStress{}, -998)
        .add(cpu::BondHarmonic{{.5}, {1.}}, 0);
    measure_band<InteriorStep>(s, driver);
}
} // namespace
