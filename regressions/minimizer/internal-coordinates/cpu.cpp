#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include <bit>
#include <iomanip>
#include <iostream>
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
void print(cpu::Frame& f, const char* stage) {
    std::cout << stage << ' ' << f.meta.get(kEnergy);
    for (double v : f.meta.get(kStress))
        std::cout << ' ' << v;
    for (int i = 0; i < f.nlocal(); ++i)
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::cout << ' ' << f.span(key)[i];
    for (int i = 0; i < f.nlocal(); ++i)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::cout << ' ' << f.span(key)[i];
    std::cout << '\n';
}
} // namespace
int main() {
    std::cout << std::setprecision(17);
    std::string name;
    int n, anchors;
    while (std::cin >> name >> n >> anchors) {
        if ((n != 4 && n != 6) || anchors < 0 || anchors > n)
            return 2;
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(20);
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
        TagInt tags[] = {17, 3, 9, 42, 1, 6};
        double initial[6][3];
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = tags[i];
            f.span(kAtom_mass)[i] = 12;
            f.span(kAtom_type)[i] = 0;
            f.span(minimizer::kAtomFixed)[i] = i < anchors;
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                if (!(std::cin >> initial[i][d]))
                    return 2;
                f.span(key)[i] = initial[i][d];
                f.span(kAtom_image)(i, d) = i + d;
                ++d;
            }
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, n);
        for (int i = 0; i < 3; ++i)
            f.add_bond(tags[i], tags[i + 1], 0);
        if (name == "redundant")
            f.add_bond(17, 9, 1);
        if (name == "duplicate")
            f.add_bond(9, 42, 0);
        if (n == 6)
            f.add_bond(1, 6, 0);
        f.add_angle(17, 3, 9, 0);
        f.add_angle(3, 9, 42, 0);
        f.add_dihedral(17, 3, 9, 42, 0);
        f.build_special_list();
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
    }
}
