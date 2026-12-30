#pragma once
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV::cpu::scf::internal
{
enum class D4Reference
{
    EEQ,
    GFN2
};

/// @brief Pairwise and three-body D4 dispersion at fixed atomic charges.
///
/// The charge model takes the published defaults (ga = 3, gc = 2, wf = 6). The
/// GFN2 reference systems cover H/C/N/O/F/P/S.
/// @param model    Reference systems of the C6 interpolation.
/// @param Z        Atomic numbers (length N).
/// @param pos_bohr Positions [Bohr].
/// @param q        Atomic partial charges [e] (length N).
/// @param s6,s8,a1,a2 BJ scales; a2 [Bohr].
/// @param s9       ATM three-body scale (0 = off).
/// @param dEdq     Output dE/dq_A [Hartree/e].
/// @return Energy [Hartree] and forces at fixed q [Hartree/Bohr].
D4Result fixed_charge_dispersion(D4Reference model, const std::vector<int>& Z,
                                 const std::vector<std::array<double, 3>>& pos_bohr, const std::vector<double>& q,
                                 double s6, double s8, double a1, double a2, double s9, std::vector<double>& dEdq);
} // namespace ATV::cpu::scf::internal
