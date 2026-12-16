/// @file cpu/planewave/internal/core_correction.h
/// @brief Nonlinear core correction (NLCC) on the PW density sphere, shared
///        by the CPU and CUDA plane-wave methods.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace ATV::cpu::pw::internal {

/// @brief Radius beyond which core samples are dropped [Bohr].
///
/// QE 7.6 `Modules/read_pseudo.f90` `readpp`: `rcut = 10.0`; the integration
/// prefix `msh` ends at the first mesh point beyond it and is made odd for
/// Simpson. The core-charge transforms (`upflib/rhoc_mod.f90`) integrate that
/// prefix only.
inline constexpr AccReal kCoreCutoffRadius = AccReal(10);

/// @brief Core charge ρ_c(G) of the cell and its per-species form factors.
///
/// With f_s(q) = 4π/Ω ∫₀^{r_msh} r² ρ_c,s(r) j₀(qr) dr tabulated on the shared
/// RadialTable q grid (QE 7.6 `upflib/rhoc_mod.f90` `init_tab_rhc`,
/// `interp_rhc`, `interp_drhc`, and `PW/src/set_rhoc.f90`):
///
///     ρ_c(G)     = Σ_a e^{−iG·R_a} f_{s(a)}(|G|)
///     slope(G)   = Σ_a e^{−iG·R_a} f′_{s(a)}(|G|) / |G|   (0 at G = 0)
///
/// The slope is the exact q-derivative of the interpolated value
/// (RadialTable::slope), so the core energy and its strain derivative see
/// the same tabulated function. XC sees ρ_v + ρ_c (half the core per spin
/// channel); the double-counting and Hartree terms see ρ_v only. The force
/// on atom a is Ω Σ_G Re[i G V_xc*(G) e^{−iG·R_a}] f_s(|G|) and the core
/// strain term adds Ω Σ_G Re[V_xc*(G) slope(G)] G_i G_j (QE 7.6
/// `PW/src/force_cc.f90`, `PW/src/stres_cc.f90`); the volume part already
/// sits in the XC point virial of the augmented density.
class CoreCorrection {
  public:
    /// @brief Tabulate the form factors of every core-corrected species on
    ///        @p modes and reset the cell sums. Leaves the object empty when
    ///        no species carries a core density.
    /// @param modes Density sphere (Cartesian G [1/Bohr]).
    /// @param species Admitted NC species in kind order.
    /// @param volume Cell volume Ω [Bohr³].
    /// @throws std::invalid_argument for an empty sphere, a nonpositive or
    ///         nonfinite volume, or a core mesh shorter than three points.
    void
    prepare(const GVectorList& modes,
            std::span<const std::shared_ptr<const NcPotentialData>> species,
            AccReal volume);

    /// @brief Add one species' atoms to ρ_c(G) and slope(G) at one mode.
    /// @param kind Species index (no-op for a species without a core).
    /// @param mode Density-sphere index.
    /// @param phase Σ_{a∈kind} e^{−iG·R_a} of this mode.
    void add(std::size_t kind, std::size_t mode, std::complex<AccReal> phase);

    /// @brief Whether any species carries a core density.
    /// @return false when the object holds the NLCC terms.
    bool empty() const noexcept { return density_.empty(); }

    /// @brief Core charge ρ_c(G) [Bohr⁻³] on the density sphere.
    /// @return Empty without NLCC.
    std::span<const std::complex<AccReal>> density() const noexcept {
        return density_;
    }

    /// @brief Σ_a e^{−iG·R_a} f′_s(|G|)/|G| [Bohr⁻¹] on the density sphere.
    /// @return Empty without NLCC.
    std::span<const std::complex<AccReal>> slope_over_g() const noexcept {
        return slope_over_g_;
    }

    /// @brief Form factors f_s(|G|) [Bohr⁻³] indexed by species, then mode.
    /// @return One row per species (zeros for a species without a core);
    ///         empty without NLCC.
    const std::vector<std::vector<AccReal>>& form_factors() const noexcept {
        return form_factor_;
    }

    /// @brief Add the core strain term Ω Σ_G Re[V*(G) slope(G)] G_i G_j to
    ///        an extensive virial [Ha].
    /// @param modes Density sphere of `prepare`.
    /// @param volume Cell volume Ω [Bohr³].
    /// @param potential Final XC potential V_xc(G) [Ha] (the spin average for
    ///        collinear spin), one per mode.
    /// @param virial xx, yy, zz, xy, xz, yz accumulator [Ha].
    /// @throws std::invalid_argument when @p potential has the wrong length.
    void add_virial(const GVectorList& modes, AccReal volume,
                    std::span<const std::complex<AccReal>> potential,
                    std::array<AccReal, 6>& virial) const;

  private:
    std::vector<std::vector<AccReal>> form_factor_, slope_;
    std::vector<std::complex<AccReal>> density_, slope_over_g_;
};

} // namespace ATV::cpu::pw::internal
