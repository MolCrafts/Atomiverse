/// @file core/gpw/dispersion.h
/// @brief The dispersion term of a GPW calculation (both backends).
///
/// A `GpwDft` owns at most one dispersion correction. D2 is the value of the
/// plane-wave method. The other models differ from the plane-wave values of the
/// same name in what a caller can choose (a D3 cutoff, atomic volumes from the
/// density), so they are types of this domain.
#pragma once

#include <array>
#include <optional>
#include <variant>

#include "atomiverse/core/dispersion/xdm.h"
#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/core/unit_constants.h"

namespace ATV::gpw
{

/// @brief Default pair and triple cutoff of D3 [Bohr]: 40 Å, about 75.59 Bohr.
inline constexpr double kD3CutoffBohr = 40.0 * units::kAngstromInBohr;

/// @brief Grimme DFT-D3 with the PBE parameters.
struct D3
{
    pw::D3Damping damping = pw::D3Damping::zero; ///< Damping function.
    bool three_body = false;                     ///< Add the Axilrod–Teller–Muto (C9) term.
    /// @brief Hard pair and triple cutoff [Bohr], the full pair distance.
    double cutoff_bohr = kD3CutoffBohr;
};

/// @brief Grimme DFT-D4 with Becke–Johnson damping, PBE parameters and
///        periodic electronegativity-equilibration charges.
struct D4
{
    bool three_body = false; ///< Add the Axilrod–Teller–Muto term (s9 = 1).
};

/// @brief Tkatchenko–Scheffler pair dispersion (PBE, s_R = 0.94), added after
///        the SCF.
struct TS
{
    /// @brief Scale the free-atom parameters by the Hirshfeld volumes of the
    ///        converged density. Gives an energy only.
    bool hirshfeld = false;
};

/// @brief Exchange-hole dipole moment pair dispersion with PBE BJ damping.
struct XDM
{
    /// @brief Neutral splines for isolated, restricted density-derived energy.
    /// Omit to use fixed free-atom moments.
    std::optional<std::vector<dispersion::XDMReference>> references = std::nullopt;
};

/// @brief Many-body dispersion MBD@rsSCS (PBE, beta = 0.83).
struct MBD
{
    /// @brief Brillouin-zone mesh of the periodic sum (points shifted by one
    ///        half). Not set: the atoms of one cell as an isolated cluster.
    std::optional<std::array<int, 3>> k_mesh = std::nullopt;
    /// @brief Scale the free-atom parameters by the Hirshfeld volumes of the
    ///        converged density. Gives an energy only.
    bool hirshfeld = false;
};

/// @brief Nonlocal correlation functional of the density. Its potential takes
///        part in the SCF. Needs a periodic cell.
enum class NonlocalCorrelation
{
    vdw_df,  ///< vdW-DF (DRSLL), Z_ab = −0.8491.
    vdw_df2, ///< vdW-DF2 (LMKLL), Z_ab = −1.887.
    rvv10,   ///< rVV10 (Sabatini et al.), b = 6.3 and C = 0.0093.
    vv10,    ///< Original VV10 (Vydrov and Van Voorhis), b = 5.9 and C = 0.0093.
};

/// @brief The dispersion term of a `GpwDft`: none, or one model.
using Dispersion = std::variant<std::monostate, pw::D2, D3, D4, TS, XDM, MBD, NonlocalCorrelation>;

/// @brief Find the neutral inputs of a density-derived XDM selection.
/// @param model Selected dispersion.
/// @return Borrowed data, or null if no orbital moments are needed.
inline const std::vector<dispersion::XDMReference>* xdm_references(const Dispersion& model)
{
    const auto* xdm = std::get_if<XDM>(&model);
    return xdm && xdm->references ? &*xdm->references : nullptr;
}

} // namespace ATV::gpw
