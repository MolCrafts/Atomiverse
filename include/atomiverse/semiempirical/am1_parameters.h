/// @file semiempirical/am1_parameters.h
/// @brief AM1 parameter accessors.
///
/// The table in this module is intentionally a data layer, not an algorithm.
/// `cpu::semiempirical::NDDOSolver` consumes them through the typed
/// `AM1Parameter` shape.
#pragma once

#include <array>

#include "atomiverse/core/unit_constants.h"

namespace ATV::semiempirical
{

/// @brief One element's AM1 MNDO-form parameters.
struct AM1Parameter
{
    int atomic_number = 0;
    const char* symbol = "";

    double uss = 0.0;
    double upp = 0.0;
    double udd = 0.0;
    double betas = 0.0;
    double betap = 0.0;
    double betad = 0.0;
    double zs = 0.0;
    double zp = 0.0;
    double zd = 0.0;
    double alp = 0.0;
    double gss = 0.0;
    double gsp = 0.0;
    double gpp = 0.0;
    double gp2 = 0.0;
    double hsp = 0.0;
    double polvol = 0.0;
    double zsn = 0.0;
    double zpn = 0.0;
    double zdn = 0.0;
    double f0sd = 0.0;
    double g2sd = 0.0;
    int ios = 0;
    int iop = 0;
    int iod = 0;
    int n_orbitals = 0;
    double core_charge = 0.0;
    int principal_s = 0;
    int principal_p = 0;
    int principal_d = 0;
    double dd = 0.0;
    double qq = 0.0;
    double am = 0.0;
    double ad = 0.0;
    double aq = 0.0;
    double eisol = 0.0;
    std::array<double, 4> guess1{};
    std::array<double, 4> guess2{};
    std::array<double, 4> guess3{};
    /// @brief STO-6G overlap and the rounded units (Bohr 0.529177249 Å, Hartree 27.21 eV) of that parametrisation.
    bool sto6g = false;
    /// @brief Pairwise distance directed Gaussian amplitudes [eV] and distances [Å].
    std::array<double, 2> pddg_amplitude{};
    std::array<double, 2> pddg_distance{};
    /// @brief Length of one Bohr in Å for two-center integrals.
    [[nodiscard]] constexpr double bohr_angstrom() const { return sto6g ? 0.529177249 : units::kBohrInAngstrom; }
    /// @brief Hartree in eV for two-center integrals.
    [[nodiscard]] constexpr double hartree_ev() const { return sto6g ? 27.21 : units::kHartreeInEv; }
};

/// @brief Return AM1 parameters for atomic number `z`, or null when absent.
const AM1Parameter* am1_parameter(int z) noexcept;

/// @brief True when this build carries AM1 parameters for atomic number `z`.
bool am1_has_parameter(int z) noexcept;

/// @brief Experimental gas-phase atomic heat of formation [kcal/mol] at 298 K.
///
/// Used with `eisol` to convert the NDDO total energy into a heat of formation.
/// Throws if `z` has AM1 electronic parameters but no tabulated atomic heat (no
/// silent fallback).
/// @param z Atomic number.
/// @return ΔHf(atom, gas, 298 K) [kcal/mol].
double am1_atomic_heat_kcal_mol(int z);

/// @brief eV → kcal/mol factor of NDDO thermochemistry.
///
/// 2018 CODATA: e·N_A·10⁻³/4.184. The older value 23.061 shifts ΔHf by ~8·10⁻³
/// kcal/mol on a triatomic.
inline constexpr double kAm1EvToKcalMol = 23.060547830619029;

} // namespace ATV::semiempirical
