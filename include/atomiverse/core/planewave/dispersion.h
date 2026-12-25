/// @file core/planewave/dispersion.h
/// @brief The dispersion term of a plane-wave calculation (both backends).
///
/// A plane-wave `PW` owns at most one dispersion correction.
/// It adds to the SCF energy and, through its analytic derivatives, to the
/// forces and the stress. TS also changes the density and bands.
#pragma once

#include <map>
#include <variant>

#include "atomiverse/core/dispersion/dftd2_parameters.h"

namespace ATV::pw {

/// @brief Damping function of Grimme's D3 (QE `dftd3_version`).
enum class D3Damping {
    zero, ///< Zero ("original") damping, QE `dftd3_version = 3`.
    bj,   ///< Becke–Johnson (rational) damping, QE `dftd3_version = 4`.
};

/// @brief Grimme DFT-D3 with the PBE parameters of QE 7.6 `Modules/dft-d3`.
///
/// Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010);
/// Becke–Johnson damping: Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32,
/// 1456 (2011). Periodic lattice sums follow QE's `pbcedisp`,
/// `pbcthreebody` and `pbcgdisp`. Requires `XCType::PBE` and atomic numbers
/// covered by the shared D3 tables (`dispersion::D3Params::supports_element`).
struct D3 {
    D3Damping damping; ///< Damping function.
    /// @brief Add the Axilrod–Teller–Muto three-body term (QE
    ///        `dftd3_threebody`).
    bool three_body;
};

/// @brief QE's default `london_s6`, Grimme's PBE global scale s6 = 0.75
///        (J. Comput. Chem. 27, 1787 (2006)).
inline constexpr double kD2PbeScale = 0.75;
/// @brief QE's default `london_rcut` [Bohr] (`Modules/read_namelists.f90`).
inline constexpr double kD2QeCutoffBohr = 200;

/// @brief Grimme DFT-D2 (QE `vdw_corr = 'grimme-d2'`).
///
/// S. Grimme, J. Comput. Chem. 27, 1787 (2006). Pair energy
/// E_ij = −s6 C6_ij f(r)/r⁶ with C6_ij = √(C6_i C6_j) and the Fermi damping
/// f = 1/(1 + exp(−20 (r/(R0_i + R0_j) − 1))), summed over every pair and
/// periodic image within `cutoff_bohr` as QE 7.6 `Modules/mm_dispersion.f90`
/// (`energy_london`, `force_london`, `stres_london`) does. Atomic C6 and R0
/// come from `dispersion::kD2Elements` unless `elements` replaces them. D2
/// does not depend on the functional: `scale` is the functional's s6.
struct D2 {
    /// @brief Global scale s6 (QE `london_s6`; `kD2PbeScale` for PBE).
    double scale;
    /// @brief Inclusive pair-image cutoff [Bohr] (QE `london_rcut`;
    ///        `kD2QeCutoffBohr` is QE's default).
    double cutoff_bohr;
    /// @brief Per-element parameters replacing the tabulated ones, keyed by
    ///        atomic number (QE `london_c6`, `london_rvdw`): C6 [Ry Bohr⁶]
    ///        and R0 [Bohr].
    std::map<int, dispersion::D2Element> elements;
};

/// @brief Periodic self-consistent Tkatchenko–Scheffler dispersion for
/// restricted PBE at Gamma with Fermi–Dirac occupations and UPF atomic
/// densities (Z = 1..18). See QE 7.6 Modules/tsvdw.f90.
struct TS {
    /// @brief Absolute convergence threshold per translation shell [Ha].
    double shell_tolerance_ha = 1e-8;
};

/// @brief The dispersion term of a `PW`: none, or one model.
///
/// Every model contributes energy, forces and stress; each new model is one
/// more alternative of this variant.
using Dispersion = std::variant<std::monostate, D3, D2, TS>;

} // namespace ATV::pw
