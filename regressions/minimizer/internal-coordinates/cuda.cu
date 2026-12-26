#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "replay.h"
#include <cmath>
#include <numbers>

#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include <bit>

namespace gpu = ATV::cuda;
namespace {
struct HostGuard : gpu::Criterion {
    std::string name() const override { return "host_guard"; }
    Verdict verdict(const gpu::LoopState&) override {
        return Verdict::Continue;
    }
};
struct ReplayDriver : gpu::minimizer::Minimize {
    using gpu::minimizer::Minimize::metrics_;
};
void mount(auto& driver) {
    driver.set_units("metal");
    driver.set_evaluator(gpu::BondHarmonic{{0.5, 0.5}, {1, std::sqrt(2.)}});
    driver.set_evaluator(gpu::AngleHarmonic{{0.5}, {std::numbers::pi / 2}});
    driver.set_evaluator(gpu::DihedralFourier{{{{1., 1, 0.25}}}});
    driver.build();
}
} // namespace

int main(int argc, char** argv) {
    const bool host = argc == 2 && std::string(argv[1]) == "host";
    return replay([&](cpu::Frame& f, const std::string& name, int anchors,
                      const double initial[][3]) {
        gpu::Evaluate eval(true, true);
        mount(eval);
        eval.run(f);
        print(f, "evaluate");
        if (argc == 1)
            return 0;
        gpu::minimizer::InternalCoordinates optimizer(0.8);
        ReplayDriver driver;
        driver.set_optimizer_ref(optimizer);
        driver.add_criterion(
            gpu::ForceConverged{1e-10, 1e-10, 1e-10, 1e-10, 1e-12});
        if (host)
            driver.add_criterion(HostGuard{});
        mount(driver);
        auto steps = driver.run(f, 1000);
        const auto& m = driver.metrics_;
        std::cerr << std::setprecision(17) << name << " steps=" << steps
                  << " inner=" << optimizer.inner_iterations() << " "
                  << driver.stop_reason() << " metrics=" << m.energy << " "
                  << m.max_force << " " << m.rms_force << " "
                  << m.max_displacement << " " << m.rms_displacement << " "
                  << m.energy_change << '\n';
        print(f, "minimum");
        if (!driver.converged() || steps >= 1000 || steps < 1
            || driver.stop_reason() != "force_converged" || !m.has_displacement
            || m.energy != f.meta.get(kEnergy))
            return 3;

        for (int i = 0; i < anchors; ++i) {
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                if (std::bit_cast<uint64_t>(double(f.span(key)[i]))
                        != std::bit_cast<uint64_t>(initial[i][d])
                    || f.span(kAtom_image)(i, d) != i + d)
                    return 4;
                ++d;
            }
        }
        eval.run(f);
        print(f, "replay");
        return 0;
    });
}
