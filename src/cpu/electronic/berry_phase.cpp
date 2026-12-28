/// @file cpu/electronic/berry_phase.cpp
/// @brief Berry-phase polarization from link matrices.

#include "atomiverse/cpu/electronic/berry_phase.h"

#include "atomiverse/core/units.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::electronic {

std::vector<std::array<double, 3>> string_kpoints(int dir, int k_perp,
                                                  int k_string) {
    if (dir < 0 || dir > 2)
        throw std::invalid_argument("string_kpoints: dir must be in [0,2]");
    if (k_perp < 1)
        throw std::invalid_argument("string_kpoints: k_perp must be >= 1");
    if (k_string < 2)
        throw std::invalid_argument("string_kpoints: k_string must be >= 2");
    std::vector<std::array<double, 3>> points;
    points.reserve(std::size_t(k_perp) * k_perp * k_string);
    for (int i1 = 0; i1 < k_perp; ++i1)
        for (int i2 = 0; i2 < k_perp; ++i2)
            for (int j = 0; j < k_string; ++j) {
                auto& point = points.emplace_back();
                point[(dir + 1) % 3] = double(i1) / k_perp;
                point[(dir + 2) % 3] = double(i2) / k_perp;
                point[dir] = double(j) / k_string;
            }
    return points;
}

std::complex<double> determinant(linalg::CplxMatrix a) {
    if (a.shape(0) != a.shape(1))
        throw std::invalid_argument("determinant: matrix must be square");
    const std::size_t n = a.shape(0);
    std::complex<double> det = 1;
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        for (std::size_t r = col + 1; r < n; ++r)
            if (std::abs(a(r, col)) > std::abs(a(pivot, col)))
                pivot = r;
        if (a(pivot, col) == 0.0)
            return 0;
        if (pivot != col) {
            for (std::size_t c = col; c < n; ++c)
                std::swap(a(col, c), a(pivot, c));
            det = -det;
        }
        det *= a(col, col);
        for (std::size_t r = col + 1; r < n; ++r) {
            const auto factor = a(r, col) / a(col, col);
            for (std::size_t c = col + 1; c < n; ++c)
                a(r, c) -= factor * a(col, c);
        }
    }
    return det;
}

double phase_from_link_dets(std::span<const std::complex<double>> dets) {
    if (dets.empty())
        throw std::invalid_argument("phase_from_link_dets: empty string");
    std::complex<double> product = 1;
    for (const auto& det : dets) {
        const double modulus = std::abs(det);
        if (!(modulus > 1e-12))
            throw std::invalid_argument(
                "phase_from_link_dets: |det| <= 1e-12, so the string overlap "
                "vanishes (metallic occupation or broken string)");
        product *= det / modulus;
    }
    return std::arg(product);
}

double average_string_phase(std::span<const double> phases) {
    if (phases.empty())
        throw std::invalid_argument("average_string_phase: no strings");
    std::complex<double> mean;
    for (const double phase : phases)
        mean += std::polar(1.0, phase);
    const double center = std::arg(mean);
    double sum = 0;
    for (const double phase : phases)
        sum += center + wrap_centered(phase - center, 2 * units::pi);
    return sum / static_cast<double>(phases.size());
}

double polarization_quantum(std::span<const double> valences,
                            bool closed_shell) {
    return closed_shell
                   && std::all_of(
                       valences.begin(), valences.end(),
                       [](double z) { return std::lround(z) % 2 == 0; })
               ? 2.0
               : 1.0;
}

double wrap_centered(double p, double quantum) {
    if (!(quantum > 0))
        throw std::invalid_argument("wrap_centered: quantum must be > 0");
    const double wrapped = p - quantum * std::round(p / quantum);
    return wrapped <= -0.5 * quantum ? wrapped + quantum : wrapped;
}

} // namespace ATV::cpu::electronic
