#include <utility>

#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "internal_coordinates.h"

namespace
{
using namespace ATV;
using namespace atv_perf::minimize;
using namespace atv_perf;

struct ForceCount : cpu::Component
{
    BigInt calls = 0;
    [[nodiscard]] std::string name() const override { return "force_count"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++calls; }
    void initialize_forces(const cpu::LaunchContext& /*ctx*/) override { ++calls; }
};

ATV_PERF_CASE(s, {"minimize.internal-coordinates-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Wilson-coordinate iterations on periodic four-site chains",
                  {"chains"},
                  0.03,
                  1e-5})
{
    struct Sample
    {
        cpu::Frame frame;
        ForceCount count;
        cpu::minimizer::InternalCoordinates optimizer;
        cpu::minimizer::Minimize driver;
        Sample(cpu::Frame f, int threads) : frame(std::move(f))
        {
            if (threads > 0)
                driver.set_threads(threads);
            driver.set_optimizer_ref(optimizer);
            driver.set_evaluator_ref(count);
            driver.add_criterion(cpu::ForceConverged{0, 0, 0, 0, 0});
            interactions(driver);
        }
    };
    measure_chains<Sample>(s, s.threads());
}
} // namespace
