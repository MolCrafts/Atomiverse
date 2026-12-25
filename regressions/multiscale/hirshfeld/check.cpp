// Standalone archive client. Link against atomiverse with HF enabled.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/hirshfeld.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/observe/hirshfeld.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>

using namespace ATV;

int main() {
    struct Case {
        const char* name;
        int first, second, electrons;
        double q1, q2;
        bool external = false;
    };
    constexpr Case cases[] = {
        {"H", 1, 0, 1, 0, 0},
        {"He", 2, 0, 2, 0, 0},
        {"H2", 1, 1, 2, 0, 0},
        {"HHe+", 1, 2, 2, .75, .25},
        {"HHe", 1, 2, 3, .625, -.625},
        {"HHe-", 1, 2, 4, .5, -1.5},
        {"PySCF", 1, 2, 3, -.16390044195420139, .16390044195421116, true}};
    constexpr double beta[] = {0, 1, 2};
    constexpr double b = units::kBohrInAngstrom;
    bool ok = true;
    auto partition = [&](const cpu::Frame& frame,
                         const cpu::DensityGrid& grid) {
        const auto ref = cpu::hirshfeld_charge(frame, grid, beta);
#ifdef ATV_HAS_CUDA
        const auto q = ATV::cuda::hirshfeld_charge(frame, grid, beta);
        for (int i = 0; i < frame.nlocal(); ++i) {
            const double pop = frame.span(kAtom_atomic_number)[i] - ref[i];
            if (!(std::abs(q.at(i) - ref[i])
                  <= (pop == 0 ? 1e-12 : 1e-9 * std::abs(pop)))) {
                std::cerr << "CUDA population mismatch\n";
                ok = false;
            }
        }
        return q;
#else
        return ref;
#endif
    };
    std::cout << std::setprecision(16);
    for (const auto& c : cases) {
        const double finest = c.external ? .0625 : .125;
        const int atoms = c.second ? 2 : 1;
        cpu::Frame frame(atoms);
        frame.span(kAtom_atomic_number)[0] = c.first;
        if (c.second) {
            frame.span(kAtom_atomic_number)[1] = c.second;
            frame.span(kAtom_x)[1] = 2 * b;
        }
        std::vector<double> previous;
        for (auto [h, pad] : {std::pair{.5, 8},
                              {.25, 8},
                              {.125, 8},
                              {.0625, 8},
                              {finest, 10}}) {
            if (h < finest)
                continue;
            const int nx = static_cast<int>((2 * pad + (c.second ? 2 : 0)) / h);
            const int n = static_cast<int>(2 * pad / h);
            cpu::DensityGrid grid{nx,        n,        n,          -pad * b,
                                  -pad * b,  -pad * b, nx * h * b, n * h * b,
                                  n * h * b, {}};
            grid.rho.reserve(nx * n * n);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < n; ++k) {
                        const double x = i * h - pad, y = j * h - pad,
                                     z = k * h - pad;
                        auto gaussian = [&](int species, double center) {
                            const double dx = x - center;
                            return std::pow(beta[species] / std::numbers::pi,
                                            1.5)
                                   * std::exp(-beta[species]
                                              * (dx * dx + y * y + z * z));
                        };
                        const double a = gaussian(c.first, 0);
                        const double d = c.second ? gaussian(c.second, 2) : 0;
                        double rho = c.first * a + c.second * d;
                        if (c.external)
                            rho = 1.1536038703855569 * a
                                  + 1.7304058055783356 * d
                                  + 2 * .24033413966365771 * std::sqrt(a * d);
                        else if (c.second == 2)
                            rho *= c.electrons * (1 + x * x) / 12;
                        grid.rho.push_back(rho);
                    }
            const double electrons =
                std::accumulate(grid.rho.begin(), grid.rho.end(), 0.L) * h * h
                * h;
            const auto q = partition(frame, grid);
            const double total = std::accumulate(q.begin(), q.end(), 0.);
            const double nuclei = c.first + c.second;
            double change = 0;
            if (!previous.empty())
                for (int i = 0; i < atoms; ++i)
                    change = std::max(change, std::abs(q[i] - previous[i]));
            previous = q;
            std::cout << c.name << " " << h << " " << pad << " " << electrons
                      << " " << q[0] << " " << (c.second ? q[1] : 0) << " "
                      << change << "\n";
            if (h > finest)
                continue;
            const double tol = c.external ? 1e-8 : c.q1 == 0 ? 1e-10 : 1e-9;
            if (!(std::abs(q[0] - c.q1) <= tol
                  && (!c.second || std::abs(q[1] - c.q2) <= tol))) {
                std::cerr << c.name << " charge mismatch\n";
                ok = false;
            }
            if (!(std::abs(electrons - c.electrons) <= 1e-9
                  && std::abs(total + electrons - nuclei) <= 1e-9
                  && std::abs(total + c.electrons - nuclei) <= 1e-9)) {
                std::cerr << c.name << " conservation failure\n";
                ok = false;
            }
            if (!(change <= (c.external ? 1e-9 : 1e-10))) {
                std::cerr << c.name << " unconverged\n";
                ok = false;
            }
            if (c.second) {
                auto reversed = frame;
                auto numbers = reversed.span(kAtom_atomic_number);
                auto x = reversed.span(kAtom_x);
                std::swap(numbers[0], numbers[1]);
                std::swap(x[0], x[1]);
                const auto rev = partition(reversed, grid);
                for (int i = 0; i < 2; ++i) {
                    const double pop =
                        frame.span(kAtom_atomic_number)[i] - q[i];
                    if (!(std::abs(q[i] - rev[1 - i])
                          <= (pop == 0 ? 1e-12 : 1e-9 * std::abs(pop)))) {
                        std::cerr << c.name << " permutation mismatch\n";
                        ok = false;
                    }
                }
            }
        }
    }
    return ok ? 0 : 1;
}
