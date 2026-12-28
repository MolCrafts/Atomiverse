/// @file cpu/scf/dftd4.h
/// @brief DFT-D4 with Becke–Johnson damping (PBE defaults) — molecular Frame
///        API plus a Bohr-coordinate free function used by periodic GPW.
///
/// Geometry-only additive London dispersion (Caldeweyher et al., J. Chem.
/// Phys. 150, 154122 (2019); periodic extension). Two-body BJ term always;
/// optional Axilrod–Teller–Muto three-body (`s9`, default 0 = off). Tables are
/// in-tree (Z ≤ 94).
///
/// @code
///   cpu::scf::D4 d4;                   // PBE-D4 defaults (isolated, ATM off)
///   double e_disp = d4.calc_energy(frame);  // [Hartree]
///
///   // Periodic (orthorhombic) from Bohr positions — GPW path:
///   double ed = cpu::scf::dftd4_energy(Z, pos_bohr, cell, /*periodic=*/true);
///   // With ATM: double ed_atm = cpu::scf::dftd4_energy(Z, pos_bohr, cell,
///   true,
///                                          /*s6=*/1.0, /*s8=*/..., /*a1=*/...,
///                                          /*a2=*/..., /*ga=*/3, /*gc=*/2,
///                                          /*wf=*/6, /*charge=*/0,
///                                          /*cn_cut=*/30, /*disp2_cut=*/60,
///                                          /*s9=*/1.0);
///   auto r = cpu::scf::dftd4(Z, pos_bohr, cell, /*periodic=*/true);
///   // r.forces[A] = −∂E_disp/∂R_A  [Hartree/Bohr]
/// @endcode
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::scf
{

/// @brief PBE-D4 energy and ionic forces (two-body + optional ATM).
struct D4Result
{
    double energy = 0.0; ///< Dispersion energy [Hartree].
    /// @brief Forces \(F_A = -\partial E/\partial R_A\) [Hartree/Bohr].
    std::vector<std::array<double, 3>> forces;
};

/// @brief PBE-D4 energy from Bohr coordinates.
///
/// @param Z         Atomic numbers (length N).
/// @param pos_bohr  Positions [Bohr].
/// @param cell_bohr Orthorhombic a,b,c [Bohr] (used iff `periodic`).
/// @param periodic  Lattice-sum CN, Ewald EEQ, and lattice-sum dispersion.
/// @param s6,s8,a1,a2 BJ scales (PBE defaults).
/// @param ga,gc,wf  Charge / CN model parameters.
/// @param charge    Net charge for EEQ [e].
/// @param cn_cut CN real-space cutoff [Bohr] (default 30).
/// @param disp2_cut Two-body dispersion cutoff [Bohr] (default 60).
/// @param s9        ATM three-body scale (0 = off; PBE-D4-ATM = 1).
/// @param disp3_cut Three-body cutoff [Bohr] (default 40).
/// @return E_disp [Hartree].
double dftd4_energy(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                    const double cell_bohr[3], bool periodic, double s6 = 1.0, double s8 = 0.95948085,
                    double a1 = 0.38574991, double a2 = 4.80688534, double ga = 3.0, double gc = 2.0, double wf = 6.0,
                    double charge = 0.0, double cn_cut = 30.0, double disp2_cut = 60.0, double s9 = 0.0,
                    double disp3_cut = 40.0);

/// @brief PBE-D4 energy and forces \(F = -\nabla E_{\mathrm{disp}}\).
///
/// Energy matches `dftd4_energy`. Forces are **fully analytic**: the two-body
/// gradient (BJ + CN\(_\mathrm{d4}\) chain + EEQ adjoint), and when
/// `s9 ≠ 0` the ATM three-body gradient (explicit damped Axilrod–Teller
/// triple derivatives + the C9 → neutral-C6 → CN\(_\mathrm{d4}\) chain; the
/// q = 0 reweight is geometry-independent, so the ATM leg has no EEQ adjoint),
/// giving \(F = -\nabla(E_2+E_{\mathrm{ATM}})\).
///
/// @param s9        ATM three-body scale (0 = off; PBE-D4-ATM = 1).
/// @param disp3_cut Three-body cutoff [Bohr].
/// @return Energy [Hartree] and forces [Hartree/Bohr].
D4Result dftd4(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr, const double cell_bohr[3],
               bool periodic, double s6 = 1.0, double s8 = 0.95948085, double a1 = 0.38574991, double a2 = 4.80688534,
               double ga = 3.0, double gc = 2.0, double wf = 6.0, double charge = 0.0, double cn_cut = 30.0,
               double disp2_cut = 60.0, double s9 = 0.0, double disp3_cut = 40.0);

/// @brief Isolated D4 energy and forces for caller-supplied atomic charges.
///
/// Self-consistent D4 (as in GFN2-xTB): the C6 charge scaling ζ reads the
/// given charges instead of EEQ, so E_disp(q) can enter an SCC Fock through
/// \(\partial E/\partial q_A\). Forces are \(-\partial E/\partial R\) at
/// fixed q (BJ pair + CN\(_\mathrm{d4}\) chain; ATM at q = 0 when `s9 ≠ 0`).
/// Charge model parameters are the published defaults (ga = 3, gc = 2, wf = 6).
///
/// @param Z        Atomic numbers (length N).
/// @param pos_bohr Positions [Bohr].
/// @param q        Atomic partial charges [e] (length N).
/// @param s6,s8,a1,a2 BJ scales; a2 [Bohr].
/// @param s9       ATM three-body scale (0 = off).
/// @param dEdq     Output \(\partial E/\partial q_A\) [Hartree/e].
/// @return Energy [Hartree] and forces at fixed q [Hartree/Bohr].
D4Result dftd4_fixed_charges(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                             const std::vector<double>& q, double s6, double s8, double a1, double a2, double s9,
                             std::vector<double>& dEdq);

namespace internal
{

/// @brief Parameters of the molecular D4 model, for the CPU and the CUDA class.
///        The defaults are those of PBE without three-body terms.
class D4Parameters
{
  public:
    /// @brief Set the Becke–Johnson damping that belongs to one functional.
    /// @param s6 C6 scale (dimensionless, default 1).
    /// @param s8 C8 scale (dimensionless, default 0.95948085).
    /// @param a1 Slope of the damping radius (dimensionless, default 0.38574991).
    /// @param a2 Offset of the damping radius [Bohr] (default 4.80688534).
    void set_damping(double s6, double s8, double a1, double a2)
    {
        if (!std::isfinite(s6) || !std::isfinite(s8) || !std::isfinite(a1) || !std::isfinite(a2))
            throw std::invalid_argument("D4: s6, s8, a1 and a2 must be finite");
        s6_ = s6;
        s8_ = s8;
        a1_ = a1;
        a2_ = a2;
    }
    /// @brief Scale the Axilrod–Teller–Muto triples.
    /// @param s9 Scale (finite, dimensionless). 0 leaves them out (default), 1 is D4-ATM.
    void set_three_body(double s9)
    {
        if (!std::isfinite(s9))
            throw std::invalid_argument("D4: s9 must be finite");
        s9_ = s9;
    }
    /// @brief Set the molecular charge that the EEQ charges sum to.
    /// @param charge Total charge [e] (finite, default 0).
    void set_charge(double charge)
    {
        if (!std::isfinite(charge))
            throw std::invalid_argument("D4: charge must be finite");
        charge_ = charge;
    }
    /// @brief Set how the reference systems of an atom are weighted.
    /// @param ga Height of the charge scaling (>= 0, dimensionless, default 3).
    /// @param gc Steepness of the charge scaling (>= 0, dimensionless, default 2).
    /// @param wf Width factor of the coordination Gaussians (> 0, dimensionless, default 6).
    void set_reference_weighting(double ga, double gc, double wf)
    {
        if (!(ga >= 0) || !(gc >= 0) || !(wf > 0) || !std::isfinite(ga) || !std::isfinite(gc) || !std::isfinite(wf))
            throw std::invalid_argument("D4: ga and gc must be finite and >= 0, wf finite and > 0");
        ga_ = ga;
        gc_ = gc;
        wf_ = wf;
    }

    /// @brief C6 scale (dimensionless).
    [[nodiscard]] double s6() const { return s6_; }
    /// @brief C8 scale (dimensionless).
    [[nodiscard]] double s8() const { return s8_; }
    /// @brief Slope of the damping radius (dimensionless).
    [[nodiscard]] double a1() const { return a1_; }
    /// @brief Offset of the damping radius [Bohr].
    [[nodiscard]] double a2() const { return a2_; }
    /// @brief Scale of the three-body term (dimensionless).
    [[nodiscard]] double s9() const { return s9_; }
    /// @brief Molecular charge [e].
    [[nodiscard]] double charge() const { return charge_; }
    /// @brief Height of the charge scaling (dimensionless).
    [[nodiscard]] double ga() const { return ga_; }
    /// @brief Steepness of the charge scaling (dimensionless).
    [[nodiscard]] double gc() const { return gc_; }
    /// @brief Width factor of the coordination Gaussians (dimensionless).
    [[nodiscard]] double wf() const { return wf_; }
    /// @brief Equal when every parameter is equal.
    [[nodiscard]] bool operator==(const D4Parameters&) const = default;

  private:
    double s6_ = 1.0;
    double s8_ = 0.95948085;
    double a1_ = 0.38574991;
    double a2_ = 4.80688534;
    double s9_ = 0.0;
    double charge_ = 0.0;
    double ga_ = 3.0;
    double gc_ = 2.0;
    double wf_ = 6.0;
};

} // namespace internal

/// @brief Molecular Grimme DFT-D4 with Becke–Johnson (rational) damping.
///
/// Default parameters are the PBE-D4 set of Caldeweyher et al. (SAW190103
/// BJ+ATM fit; two-body only by default): s6 = 1, s8 = 0.95948085,
/// a1 = 0.38574991, a2 = 4.80688534 Bohr. `set_three_body(1)` adds ATM. Charge model
/// is EEQ2019; ga = 3, gc = 2, wf = 6. Tables are in-tree (Z ≤ 94).
class D4 : public internal::D4Parameters
{
  public:
    /// @brief Equal when every parameter is equal.
    [[nodiscard]] bool operator==(const D4&) const = default;

    /// @brief Dispersion energy for the Frame geometry.
    ///
    /// Reads `kAtom_atomic_number` (atomic number Z) and `kAtom_x/y/z` [Å]. Isolated
    /// (non-periodic) evaluation: the box only undoes the image flags of
    /// wrapped atoms. Unsupported Z
    /// (outside the in-tree D4 table, Z > 94 or no reference states) throws.
    ///
    /// @param frame System geometry (Å, Z).
    /// @return E_disp [Hartree] (negative when dispersion is attractive).
    [[nodiscard]] double calc_energy(const Frame& frame) const;

    /// @brief Dispersion forces \(F_A = -\partial E_{disp}/\partial R_A\) for
    ///        the same functional `energy()` evaluates.
    ///
    /// Delegates to the free `dftd4()` gradient: analytic \(-\nabla E\) of the
    /// geometry-only D4 energy (BJ pair + CN\(_\mathrm{d4}\) chain + EEQ charge
    /// adjoint; analytic ATM triples when `s9 ≠ 0`). Same parameters, same
    /// isolated evaluation, same tables as `energy()`, so the pair is
    /// conservative. One pass — never 6N energy evaluations. Unsupported Z
    /// throws.
    ///
    /// @param frame System geometry (Å, Z).
    /// @return One xyz triple per atom [Hartree/Bohr], length `frame.nlocal()`.
    [[nodiscard]] std::vector<std::array<double, 3>> calc_forces(const Frame& frame) const;
};

} // namespace ATV::cpu::scf
