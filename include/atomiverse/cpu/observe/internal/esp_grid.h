#pragma once
#include "atomiverse/cpu/observe/internal/esp_units.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace ATV::cpu::internal {
constexpr double kPi = 3.14159265358979323846;

/// @brief Bondi vdW radius [Å] (Bondi, J. Phys. Chem. 68, 441 (1964)).
/// @param Z Atomic number. @return Radius [Å].
/// @throws std::invalid_argument for elements outside the table (no
///         fallback values).
inline double bondi_radius(int Z) {
    switch (Z) {
    case 1:
        return 1.20;
    case 2:
        return 1.40;
    case 6:
        return 1.70;
    case 7:
        return 1.55;
    case 8:
        return 1.52;
    case 9:
        return 1.47;
    case 10:
        return 1.54;
    case 15:
        return 1.80;
    case 16:
        return 1.80;
    case 17:
        return 1.75;
    case 35:
        return 1.85;
    default:
        throw std::invalid_argument(
            "esp_charges: no Bondi vdW radius tabulated for Z="
            + std::to_string(Z));
    }
}

struct EspSites {
    std::vector<std::array<double, 3>> pos_ang;
    std::vector<int> z;

    explicit EspSites(const Frame& frame) {
        const auto source = esp_data_units(frame);
        const auto native = units::PhysicalUnits::from_style("electronic");
        const units::Conversion length(source.length(), native.length());
        const int natm = frame.nlocal();
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto zc = frame.span(kAtom_z);
        const auto type = frame.span(kAtom_atomic_number);
        pos_ang.resize(static_cast<std::size_t>(natm));
        z.resize(static_cast<std::size_t>(natm));
        for (int i = 0; i < natm; ++i) {
            pos_ang[static_cast<std::size_t>(i)] = {length(x[i]), length(y[i]),
                                                    length(zc[i])};
            z[static_cast<std::size_t>(i)] = static_cast<int>(type[i]);
        }
    }
};

inline int mk_count(double density, double r) {
    const double count = std::ceil(density * 4.0 * kPi * r * r);
    if (!std::isfinite(count) || count > std::numeric_limits<int>::max())
        throw std::invalid_argument("MK grid exceeds index range");
    return count > 0 ? int(count) : 0;
}
struct MkDirection {
    double rho, cosine, sine, z;
};
inline MkDirection mk_direction(int k, int n) {
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    const double z = 1.0 - 2.0 * (k + 0.5) / n;
    const double phi = k * golden;
    return {std::sqrt(std::max(0.0, 1.0 - z * z)), std::cos(phi), std::sin(phi),
            z};
}
inline void check_chelpg(int atoms, double spacing_ang, double band_ang) {
    if (!atoms)
        throw std::invalid_argument("CHELPG grid requires at least one atom");
    if (!std::isfinite(spacing_ang) || spacing_ang <= 0.0
        || !std::isfinite(band_ang) || band_ang < 0.0)
        throw std::invalid_argument(
            "CHELPG grid requires finite positive spacing and finite "
            "nonnegative padding");
}
} // namespace ATV::cpu::internal
