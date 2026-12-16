/// Closed-form reciprocal radial/Cartesian derivatives for NC PW operators.
#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <array>
#include <functional>

namespace ATV::cpu::pw::internal {
/// @brief Regularized spherical Bessel function and its reduced slope.
struct RegularizedBesselJet {
    AccReal value;        ///< j_l(x)/x^l, including its finite x=0 limit.
    AccReal slope_over_x; ///< [d/dx(j_l(x)/x^l)]/x, including x=0 limit.
};
/// @brief b_l(x) = j_l(x)/x^l and b'_l(x)/x = −b_{l+1}(x) for l ≤ 3.
/// @param l Angular momentum, 0..kMaxProjectorAngular.
/// @param x Argument, finite and ≥ 0.
/// @return Value and slope_over_x, from the even Taylor series at x ≤ 1 and
///         upward recurrence from j₀, j₁ above.
/// @throws std::invalid_argument for l outside 0..3 or an invalid x.
RegularizedBesselJet regularized_bessel_jet(int l, AccReal x);

struct LocalFourierJet {
    AccReal value; // v(g)=U(g)/Omega, Ha; G0 is the existing finite part.
    AccReal slope; // dv/dg at fixed Omega, Ha*Bohr; G0 branch returns 0.
};
/// @brief Linear combination support for RadialTable interpolation.
/// @param a First jet. @param b Second jet.
/// @return Componentwise sum.
inline LocalFourierJet operator+(LocalFourierJet a, LocalFourierJet b) {
    return {a.value + b.value, a.slope + b.slope};
}
/// @brief Scale a jet (RadialTable interpolation weight).
/// @param s Weight. @param a Jet.
/// @return Componentwise product.
inline LocalFourierJet operator*(AccReal s, LocalFourierJet a) {
    return {s * a.value, s * a.slope};
}
/// @brief Exact local transform at one g by direct radial quadrature.
///
/// Production code evaluates this through LocalFourierTable; the direct
/// form is the reference the table is tested against.
/// @param data Admitted NC species. @param g |G| [1/Bohr].
/// @param omega Cell volume [Bohr³].
/// @return v(g) [Ha] and dv/dg [Ha·Bohr].
LocalFourierJet nc_vloc_fourier_jet(const NcPotentialData& data, AccReal g,
                                    AccReal omega);
/// Same local transform without derivative scratch or derivative quadrature.
AccReal nc_vloc_fourier_value(const NcPotentialData& data, AccReal g,
                              AccReal omega);
/// @brief Smooth short-range part of the local transform.
///
/// S(g) = ∫₀^{r_msh} r [r V(r) + Z erf(r)] j₀(gr) dr and dS/dg, regular and
/// even in g including g = 0 (QE 7.6 upflib/vloc_mod.f90 `init_tab_vloc`
/// tabulates the same erf-screened integrand over the same msh prefix,
/// NcPotentialData::cutoff_points).
/// @param data Admitted NC species. @param g |G| [1/Bohr], ≥ 0.
/// @param slope Whether to integrate dS/dg (else slope = 0).
/// @return {S(g), dS/dg} in Ha·Bohr³ and Ha·Bohr⁴ before the 4π/Ω factor.
LocalFourierJet nc_vloc_short_range_jet(const NcPotentialData& data, AccReal g,
                                        bool slope);

/// @brief Local pseudopotential transform by interpolation (QE scheme).
///
/// Tabulates nc_vloc_short_range_jet on kRadialTableStep and adds the
/// analytic erf-Coulomb part −Z e^{−g²/4}/g² per g, as QE 7.6
/// upflib/vloc_mod.f90 `interp_vloc` / `interp_dvloc` do. The g = 0 finite
/// part is evaluated once exactly. Not thread-safe.
class LocalFourierTable {
  public:
    /// @brief Prepare the table for one species and volume.
    /// @param data Admitted NC species (must outlive the table).
    /// @param omega Cell volume [Bohr³].
    /// @param slopes Whether callers need dv/dg (stress).
    LocalFourierTable(const NcPotentialData& data, AccReal omega, bool slopes);
    /// @brief v(g) and, if requested, dv/dg.
    /// @param g |G| [1/Bohr], ≥ 0.
    /// @return v [Ha] and dv/dg [Ha·Bohr] (0 at g = 0 or without slopes).
    LocalFourierJet operator()(AccReal g);
    LocalFourierTable(const LocalFourierTable&) = delete;
    LocalFourierTable& operator=(const LocalFourierTable&) = delete;

  private:
    const NcPotentialData* data_;
    AccReal omega_;
    LocalFourierJet zero_;
    bool slopes_;
    RadialTable<std::function<LocalFourierJet(AccReal)>> short_range_;
};

struct ProjectorCartesianJet;
struct ProjectorRadialJet {
    AccReal value;        // R_l(q)=f_l(q)/q^l.
    AccReal slope_over_q; // R'_l(q)/q; a regular function at q=0.
    /// @brief Componentwise sum (RadialTable interpolation).
    /// @param other Second jet.
    /// @return Sum of both jets.
    ProjectorRadialJet operator+(const ProjectorRadialJet& other) const {
        return {value + other.value, slope_over_q + other.slope_over_q};
    }
    /// @brief Scale a jet (RadialTable interpolation weight).
    /// @param s Weight. @param a Jet.
    /// @return Componentwise product.
    friend ProjectorRadialJet operator*(AccReal s,
                                        const ProjectorRadialJet& a) {
        return {s * a.value, s * a.slope_over_q};
    }
    /// @brief Combine this radial jet with the real harmonics of one
    ///        momentum (the Cartesian half of nc_projector_cartesian_jet,
    ///        for callers that cache the radial part by |q|).
    /// @param angular Projector angular momentum l, 0..3.
    /// @param momentum q = G + k [1/Bohr] whose norm gave this jet.
    /// @return f_l(q) Y_lm(q̂) and its q gradient for every m.
    ProjectorCartesianJet cartesian(int angular, const Vec3& momentum) const;
};
ProjectorRadialJet nc_projector_radial_jet(const NcPotentialData& data,
                                           std::size_t projector, AccReal q);
/// @brief Reduced radial value R_l(q)=f_l(q)/q^l of one projector: the value
///        half of nc_projector_radial_jet, without slope scratch. Tables of
///        values and of jets interpolate the same R_l, so energies and their
///        strain derivatives see identical projector values.
/// @param data NC pseudopotential. @param projector KB projector index.
/// @param q Momentum norm [1/Bohr], finite and nonnegative.
/// @return R_l(q).
AccReal nc_projector_reduced_value(const NcPotentialData& data,
                                   std::size_t projector, AccReal q);

/// @brief f_l(q) Y_lm(q̂) = R_l(q) h_lm(q) of one projector and its q
///        gradient, in the compute_ylm m ordering. No atom phase,
///        4π/√Ω or (−i)^l is included.
struct ProjectorCartesianJet {
    int components;                                       ///< 2l + 1.
    std::array<AccReal, kMaxProjectorComponents> value{}; ///< Per m.
    std::array<std::array<AccReal, 3>, kMaxProjectorComponents>
        gradient{}; ///< ∂/∂q_k per m.
};
ProjectorCartesianJet nc_projector_cartesian_jet(const NcPotentialData& data,
                                                 std::size_t projector,
                                                 const Vec3& q);
} // namespace ATV::cpu::pw::internal
