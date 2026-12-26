// Public Check observer for the three geometries shared by all twelve pins.
#include "nddo_mopac_fixtures.h"
#include <limits>
#include <stdexcept>
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/am1_solver.cuh"
#include "atomiverse/cuda/semiempirical/mndo_solver.cuh"
#include "atomiverse/cuda/semiempirical/pm3_solver.cuh"
#include "atomiverse/cuda/semiempirical/rm1_solver.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/cpu/semiempirical/mndo_solver.h"
#include "atomiverse/cpu/semiempirical/pm3_solver.h"
#include "atomiverse/cpu/semiempirical/rm1_solver.h"
namespace backend = ATV::cpu;
#endif

namespace {
class Trace final : public backend::Component {
  public:
    int count = 0, first = 0;
    double previous = std::numeric_limits<double>::infinity();
    std::string name() const override { return "nddo_trace"; }
    void launch(const backend::LaunchContext& ctx) override {
        const auto& m = *ctx.runtime.loop.metrics;
        ++count;
        if (!std::isfinite(m.energy) || !std::isfinite(m.residual)
            || m.residual < 0
            || m.energy_change != std::abs(m.energy - previous))
            throw std::runtime_error("invalid Check metrics");
        previous = m.energy;
        if (!first && m.residual <= 1e-10 && m.energy_change <= 1e-12)
            first = count;
        std::printf("check %d %.17g %.17g %.17g\n", count, m.residual,
                    m.energy_change, m.energy);
    }
};

template <class Method>
void replay(const char* name) {
    for (const auto& geometry : atv_reg_nddo_mopac::kMndoPins) {
        auto frame = atv_reg_nddo_mopac::make_frame(geometry);
        Trace trace;
        Method method;
        method.max_iter = 1000;
        method.density_tol = 1e-10;
        method.energy_tol = 1e-12;
        method.on(ATV::nddo::Phase::check).add_ref(trace, 100);
        static_cast<backend::Driver<ATV::nddo::Phase>&>(method).build();
        method.forces(frame);
        const auto& result = method.last_result();
        std::printf("%s atoms=%d first=%d observed=%d reported=%d\n", name,
                    geometry.count, trace.first, trace.count,
                    result.iterations);
        if (!result.converged || !trace.first
            || trace.first != result.iterations || trace.count != trace.first)
            throw std::runtime_error("incorrect first stop");
    }
}
} // namespace
int main() {
    replay<backend::semiempirical::AM1>("AM1");
    replay<backend::semiempirical::RM1>("RM1");
    replay<backend::semiempirical::MNDO>("MNDO");
    replay<backend::semiempirical::PM3>("PM3");
}
