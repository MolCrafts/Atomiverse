#pragma once
#include "atomiverse/cpu/observe/internal/esp_units.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace ATV::cpu::internal
{
constexpr double kPi = std::numbers::pi;

// A single rounding difference can change membership at the Bondi radius.
// Use the same fused operations for grid selection on both backends.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double exclusion_distance(const double* probe, const double* site)
{
    const double x = probe[0] - site[0];
    const double y = probe[1] - site[1];
    const double z = probe[2] - site[2];
    return std::sqrt(std::fma(z, z, std::fma(y, y, x * x)));
}

/// @brief Bondi vdW radius [Å] (Bondi, J. Phys. Chem. 68, 441 (1964)).
/// @param Z Atomic number. @return Radius [Å].
/// @throws std::invalid_argument for elements outside the table (no
///         fallback values).
inline double bondi_radius(int Z)
{
    switch (Z)
    {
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
        throw std::invalid_argument("esp_charges: no Bondi vdW radius tabulated for Z=" + std::to_string(Z));
    }
}

struct EspSites
{
    std::vector<std::array<double, 3>> pos_ang;
    std::vector<int> z;

    explicit EspSites(const Frame& frame)
    {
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
        for (int i = 0; i < natm; ++i)
        {
            auto& position = pos_ang[static_cast<std::size_t>(i)];
            position = {length(x[i]), length(y[i]), length(zc[i])};
            for (double coordinate : position)
            {
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("esp_charges: coordinates must be finite");
            }
            z[static_cast<std::size_t>(i)] = static_cast<int>(type[i]);
        }
    }
};

inline void grid_to_frame_units(std::span<std::array<double, 3>> points, const Frame& frame)
{
    const units::Conversion length(units::PhysicalUnits::from_style("electronic").length(),
                                   esp_data_units(frame).length());
    for (auto& point : points)
    {
        for (auto& value : point)
            value = length(value);
    }
}

inline int mk_count(double density, double r)
{
    const double count = std::ceil(density * 4.0 * kPi * r * r);
    if (!std::isfinite(count) || count > std::numeric_limits<int>::max())
        throw std::invalid_argument("MK grid exceeds index range");
    return count > 0 ? static_cast<int>(count) : 0;
}
struct MkDirection
{
    double rho, cosine, sine, z;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        void project(double radius, const double* center, double* point) const
    {
        const double radial = radius * rho;
        point[0] = std::fma(radial, cosine, center[0]);
        point[1] = std::fma(radial, sine, center[1]);
        point[2] = std::fma(radius, z, center[2]);
    }
};
// Compile the spiral once so host contraction flags in CUDA translation
// units cannot change the last bit of the radial component.
MkDirection mk_direction(int k, int n);
inline void check_mk(const std::vector<double>& shell_scales, double density_per_ang2)
{
    const auto positive = [](double value) { return value > 0.0 && std::isfinite(value); };
    if (shell_scales.empty() || !std::ranges::all_of(shell_scales, positive) || !positive(density_per_ang2))
        throw std::invalid_argument("MKCharges: shell_scales and density_per_ang2 must be positive and finite");
}
inline void check_chelpg(double spacing_ang, double band_ang)
{
    if (!(spacing_ang > 0.0) || !std::isfinite(spacing_ang) || !(band_ang >= 0.0) || !std::isfinite(band_ang))
        throw std::invalid_argument("ChelpgCharges: spacing_ang must be > 0 and band_ang >= 0, both finite");
}
inline void check_chelpg_sites(int atoms)
{
    if (!atoms)
        throw std::invalid_argument("CHELPG grid requires at least one atom");
}
} // namespace ATV::cpu::internal
