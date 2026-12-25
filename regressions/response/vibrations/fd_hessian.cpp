// Standalone public driver client for check_fd_hessian.py.
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"

using namespace ATV;

namespace {
class Samples : public cpu::Observer {
  public:
    explicit Samples(int n) : values((6 * n + 1) * (3 * n + 1)) {}
    std::string name() const override { return "bond_samples"; }
    void launch(const cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        auto offset = ctx.step * (3 * f.nlocal() + 1);
        values[offset++] = f.meta.get(kEnergy);
        for (int i = 0; i < f.nlocal(); ++i) {
            values[offset++] = f.span(kAtom_fx)[i];
            values[offset++] = f.span(kAtom_fy)[i];
            values[offset++] = f.span(kAtom_fz)[i];
        }
    }
    std::vector<double> values;
};
} // namespace

int main() {
    log_init({.level = spdlog::level::warn});
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    int n, b;
    double k, rest;
    std::cin >> n >> b >> k >> rest;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(50);
    frame.meta.get(kEnergy) = 42;
    for (int i = 0; i < n; ++i) {
        int z;
        std::cin >> z >> frame.span(kAtom_x)[i] >> frame.span(kAtom_y)[i]
            >> frame.span(kAtom_z)[i];
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_mass)[i] = 10; // projection must use Z
        frame.span(kAtom_tag)[i] = n - i;
        frame.span(kAtom_fx)[i] = 7;
        frame.span(kAtom_vz)[i] = i + 1;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    frame.ensure_bonded_storage();
    for (int edge = 0; edge < b; ++edge) {
        int i, j;
        std::cin >> i >> j;
        frame.add_bond(n - i, n - j, 0);
    }
    frame.build_special_list();
    const auto original = frame;
    Samples samples(n);
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force)
        .add(cpu::BondHarmonic{{k / 2}, {rest}})
        .add_ref(samples, 1);
    driver.build();
    auto result = driver.run(frame);
    for (int i = 0; i < n; ++i) {
        if (frame.span(kAtom_tag)[i] != n - i || frame.span(kAtom_fx)[i] != 7
            || frame.span(kAtom_vz)[i] != i + 1 || frame.meta.get(kEnergy) != 42
            || frame.box.length(0) != 50
            || frame.span(kAtom_x)[i] != original.span(kAtom_x)[i]
            || frame.span(kAtom_y)[i] != original.span(kAtom_y)[i]
            || frame.span(kAtom_z)[i] != original.span(kAtom_z)[i]
            || frame.span(kAtom_num_bond)[i]
                   != original.span(kAtom_num_bond)[i])
            throw std::runtime_error("input frame changed");
        for (int j = 0; j < original.span(kAtom_num_bond)[i]; ++j)
            if (frame.span(kAtom_bond_atom)(i, j)
                != original.span(kAtom_bond_atom)(i, j))
                throw std::runtime_error("bond changed");
    }
    std::cout << std::setprecision(17) << result.is_linear << ' '
              << result.n_imaginary << ' ' << result.frequencies.size() << '\n';
    const auto print = [](const auto& values) {
        for (double x : values)
            std::cout << x << ' ';
        std::cout << '\n';
    };
    print(samples.values);
    print(result.hessian);
    print(result.frequencies);
    print(result.normal_modes);
}
