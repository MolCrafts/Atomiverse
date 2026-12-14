/// Closed-form reciprocal radial/Cartesian derivatives for NC PW operators.
#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <array>
#include <unordered_map>
#include <vector>

namespace ATV::cpu::pw::internal {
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
void nc_vloc_fourier_grid(const NcPotentialData& data, std::span<const Vec3> grid,
                          AccReal omega, std::span<AccReal> values,
                          std::span<AccReal> slopes = {});

struct ProjectorRadialJet {
    AccReal value;        // R_l(q)=f_l(q)/q^l.
    AccReal slope_over_q; // R'_l(q)/q; a regular function at q=0.
};
ProjectorRadialJet nc_projector_radial_jet(const NcPotentialData& data,
                                           std::size_t projector, AccReal q);

struct ProjectorCartesianJet {
    int components;
    // f_l(q)*Y_lm(qhat), in the exact current compute_ylm m ordering.
    // No atom phase, 4*pi/sqrt(Omega), or (-i)^l is included.
    std::array<AccReal, 5> value{};
    std::array<std::array<AccReal, 3>, 5> gradient{};
};
ProjectorCartesianJet nc_projector_cartesian_jet(const NcPotentialData& data,
                                                 std::size_t projector,
                                                 const Vec3& q);

class ProjectorTransform {
public:
    ProjectorTransform(const NcPotentialData& data, std::size_t projector);
    ProjectorRadialJet radial(AccReal momentum);
    ProjectorCartesianJet cartesian(const Vec3& momentum);
    void cartesian_grid(std::span<const Vec3> grid, const Vec3& kvec,
                        std::span<ProjectorCartesianJet> output);

    template <class Store>
    void radial_grid(std::span<const Vec3> grid, const Vec3& kvec, Store store) {
        // Both j_l(x)/x^l and its derivative divided by x are even.
        RadialTable<2> table(data_.r[weights_.size() - 1], {1, 1}, grid.size());
        for (const auto& mode : grid) {
            const auto momentum = (mode + kvec).norm();
            const auto pair = table.lookup(momentum, [&](AccReal q) {
                const auto jet = radial(q);
                return RadialTable<2>::Sample{jet.value, jet.slope_over_q};
            });
            store(momentum, ProjectorRadialJet{pair[0], pair[1]});
        }
    }

private:
    ProjectorCartesianJet cartesian(const Vec3& q, ProjectorRadialJet radial) const;

    const NcPotentialData& data_;
    int angular_;
    std::vector<AccReal> weights_, values_, derivatives_;
    std::unordered_map<AccReal, ProjectorRadialJet> shells_;
};
} // namespace ATV::cpu::pw::internal
