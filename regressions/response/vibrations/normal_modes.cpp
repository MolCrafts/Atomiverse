// Standalone public Cartesian Hessian client for check_normal_modes.py.
#include <iomanip>
#include <iostream>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/vibration/hessian.h"

int main() {
    using namespace ATV;
    log_init({.level = spdlog::level::warn});
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    int n;
    std::cin >> n;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < n; ++i) {
        int z;
        std::cin >> z >> frame.span(kAtom_x)[i] >> frame.span(kAtom_y)[i]
            >> frame.span(kAtom_z)[i];
        frame.span(kAtom_atomic_number)[i] = z;
    }
    xt::xtensor<double, 2> h = xt::empty<double>({3 * n, 3 * n});
    for (double& value : h)
        std::cin >> value;
    cpu::vib::Hessian driver;
    const auto result = driver.run_from_cartesian(frame, std::move(h));
    std::cout << std::setprecision(17) << result.is_linear << ' '
              << result.n_imaginary << ' ' << result.normal_modes.shape(0)
              << ' ' << result.normal_modes.shape(1) << '\n';
    for (double value : result.frequencies)
        std::cout << value << ' ';
    std::cout << '\n';
    for (double value : result.normal_modes)
        std::cout << value << ' ';
    std::cout << '\n';
}
