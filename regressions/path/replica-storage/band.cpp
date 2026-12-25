#include "band.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
namespace {
// Record the evaluated geometry before any move. Only the driver decides
// whether the whole band has converged.
class HarmonicStep final : public cpu::Optimizer {
  public:
    HarmonicStep(const char* label, int budget)
        : label_(label), budget_(budget) {}
    std::string name() const override { return "harmonic_step"; }
    void launch(const cpu::LaunchContext& ctx) override {
        auto& band = *ctx.runtime.path.replicas;
        const std::string_view mode(label_);
        const bool relax =
            mode == "relax" || mode == "budget" || mode == "backslide";
        int satisfied = 0;
        for (int i = 0; i < band.size(); ++i) {
            auto& f = band.frame(i);
            if (f.box.volume() != 32768
                || f.meta.get(kStep) != (ctx.step == 0 ? -1 : i))
                throw std::runtime_error("image lost initial box or metadata");
            for (auto key : velocities)
                for (int atom = 0; atom < 2; ++atom)
                    f.span(key)[atom] = i + 1;
            if (ctx.step == 0)
                f.meta.get(kStep) = i;
            print_state(label_, static_cast<int>(f.meta.get(kStep)), f);
            std::printf(",\"step\":%lld,\"parameter\":%.17g,\"force\":[",
                        static_cast<long long>(ctx.step), band.parameter(i));
            double peak = 0;
            for (int atom = 0; atom < 2; ++atom)
                for (int a = 0; a < 3; ++a) {
                    const double v = f.span(forces[a])[atom];
                    peak = std::max(peak, std::abs(v));
                    std::printf("%s%.17g", atom || a ? "," : "", v);
                }
            const bool done =
                relax && (i == 0 || i == band.size() - 1 || peak <= 0.125);
            band.set_converged(i, done);
            satisfied += done;
            std::printf("],\"flag\":%s}\n", done ? "true" : "false");
            if (ctx.step + 1 == budget_) {
                // No force pass remains. Distinguish image-only data from the caller.
                f.span(kAtom_bond_type)(0, 0) = 1;
                f.box = cpu::Box::cubic(16);
                continue;
            }
            if (ctx.step == 0 && i == 2
                && (mode == "interior" || mode == "identity"
                    || mode == "backslide"))
                place(f, 2);
            else if (relax && !done)
                place(f, 0.5 * (1 + f.span(kAtom_x)[1]));
        }
        if (band.converged_fraction() != double(satisfied) / band.size())
            throw std::runtime_error("incorrect collective fraction");
    }

  private:
    const char* label_;
    int budget_;
};

void observe(const char* label, int budget, cpu::Frame initial,
             const cpu::ReplicaExpansion& expansion) {
    cpu::PathDriver driver;
    driver.set_units("metal");
    driver.set_threads(1);
    driver.enable_profiling(ProfileLevel::off);
    driver.on(Phase::force)
        .add(cpu::ZeroStress{}, -998)
        .add(cpu::BondHarmonic{{0.5}, {3.0}}, 0);
    driver.on(Phase::search_direction).add(HarmonicStep{label, budget}, 0);
    driver.build();
    const int iterations = driver.run(initial, expansion, budget);
    report(label, iterations, initial);
}
} // namespace
int main() { cases(observe); }
