/// Closed-form reciprocal radial/Cartesian derivatives for NC PW operators.
#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ATV::cpu::pw::internal {
template <class Transform>
class RadialShells {
    using Value = std::invoke_result_t<Transform&, AccReal>;
    Transform transform_;
    std::unordered_map<AccReal, Value> values_;

  public:
    explicit RadialShells(Transform transform) : transform_(transform) {}

    const Value& operator()(AccReal radius) {
        auto [shell, inserted] = values_.try_emplace(radius);
        if (inserted)
            shell->second = transform_(radius);
        return shell->second;
    }
};

class RadialTransformTable {
    std::vector<AccReal> samples_;
    AccReal scale_ = 0;
    int parity_ = 1;

  public:
    template <class Transform>
    void tabulate(int angular, AccReal support, AccReal max_q,
                  std::size_t modes, Transform transform) {
        if (!samples_.empty())
            return;
        scale_ = 5 * support;
        parity_ = angular % 2 ? -1 : 1;
        const auto count = std::floor(max_q * scale_) + 9;
        if (!(count <= modes))
            return;
        samples_.resize(static_cast<std::size_t>(count));
        for (std::size_t index = 0; index < samples_.size(); ++index)
            samples_[index] = transform(index / scale_);
    }

    bool empty() const { return samples_.empty(); }
    AccReal operator()(AccReal radius) const;

    template <class Transform>
    void tabulate_density_grid(std::span<const Vec3> modes, AccReal support,
                               Transform transform) {
        std::unordered_set<AccReal> shells;
        AccReal maximum = 0;
        for (const auto& mode : modes) {
            const auto radius = mode.norm();
            shells.insert(radius);
            maximum = std::max(maximum, radius);
        }
        tabulate(0, support, maximum, shells.size(), transform);
    }
};

struct RegularizedBesselJet {
    AccReal value;        // j_l(x)/x^l, including its finite x=0 limit.
    AccReal slope_over_x; // [d/dx(j_l(x)/x^l)]/x, including x=0 limit.
};
RegularizedBesselJet regularized_bessel_jet(int l, AccReal x);

struct LocalFourierJet {
    AccReal value; // v(g)=U(g)/Omega, Ha; G0 is the existing finite part.
    AccReal slope; // dv/dg at fixed Omega, Ha*Bohr; G0 branch returns 0.
};
LocalFourierJet nc_vloc_fourier_jet(const NcPotentialData& data, AccReal g,
                                    AccReal omega);
/// Same local transform without derivative scratch or derivative quadrature.
AccReal nc_vloc_fourier_value(const NcPotentialData& data, AccReal g,
                              AccReal omega,
                              const RadialTransformTable& table = {});
void tabulate_local_potential(RadialTransformTable& table,
                              const NcPotentialData& data,
                              std::span<const Vec3> modes);

struct ProjectorCartesianJet;
struct ProjectorRadialJet {
    AccReal value;        // R_l(q)=f_l(q)/q^l.
    AccReal slope_over_q; // R'_l(q)/q; a regular function at q=0.
    ProjectorCartesianJet cartesian(int angular, const Vec3& momentum) const;
};
ProjectorRadialJet nc_projector_radial_jet(const NcPotentialData& data,
                                           std::size_t projector, AccReal q);
/// f_l(q), using the same regularized transform as the jet. No slope scratch.
AccReal nc_projector_radial_value(const NcPotentialData& data,
                                  std::size_t projector, AccReal q);

struct ProjectorCartesianJet {
    int components;
    // f_l(q)*Y_lm(qhat), in the exact current compute_ylm m ordering.
    // No atom phase, 4*pi/sqrt(Omega), or (-i)^l is included.
    std::array<AccReal, 7> value{};
    std::array<std::array<AccReal, 3>, 7> gradient{};
};
ProjectorCartesianJet nc_projector_cartesian_jet(const NcPotentialData& data,
                                                 std::size_t projector,
                                                 const Vec3& q);
} // namespace ATV::cpu::pw::internal
