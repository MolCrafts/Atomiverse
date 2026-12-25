#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "replay.h"
#include <bit>
#include <numbers>

using namespace ATV;
namespace {
struct StressReader : cpu::Component {
    std::string name() const override { return "read_virial"; }
    bool requires_system_stress() const override { return true; }
    void launch(const cpu::LaunchContext&) override {}
};
void mount(auto& driver) {
    driver.set_evaluator(cpu::BondHarmonic{{0.5, 0.5}, {1, std::sqrt(2.)}});
    driver.set_evaluator(cpu::AngleHarmonic{{0.5}, {std::numbers::pi / 2}});
    driver.set_evaluator(cpu::DihedralFourier{{{{1., 1, 0.25}}}});
    driver.set_evaluator(StressReader{});
    driver.build();
}
} // namespace
int main() {
    return replay([](cpu::Frame& f, const std::string& name, int anchors,
                     const double initial[][3]) {
        cpu::Evaluate eval;
        mount(eval);
        eval.run(f);
        print(f, "initial");
        cpu::minimizer::InternalCoordinates optimizer(0.8);
        cpu::minimizer::Minimize driver;
        driver.set_optimizer_ref(optimizer);
        driver.add_criterion(
            cpu::ForceConverged{1e-10, 1e-10, 1e-10, 1e-10, 1e-12});
        mount(driver);
        auto steps = driver.run(f, 1000);
        std::cerr << name << " steps=" << steps
                  << " inner=" << optimizer.inner_iterations() << " "
                  << driver.stop_reason() << '\n';
        print(f, "minimum");
        if (!driver.converged() || steps >= 1000)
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
