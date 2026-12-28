#pragma once

#include "atomiverse/cpu/scf/dftd4.h"
#include <memory>

namespace ATV::cuda::scf {

/// @brief Isolated FP64 D4 with EEQ charges and optional neutral ATM triples.
/// Uses one device workspace per instance. The Frame box is ignored.
class D4 {
  public:
    /// @brief Set the BJ, charge and ATM parameters (PBE defaults).
    /// @param s6,s8 Dispersion scales.
    /// @param a1 BJ slope.
    /// @param a2 BJ offset [Bohr].
    /// @param ga,gc Charge scaling parameters.
    /// @param wf Gaussian weight factor.
    /// @param charge Total molecular charge [e].
    /// @param s9 ATM scale, zero disables triples.
    explicit D4(double s6 = 1, double s8 = 0.95948085, double a1 = 0.38574991,
                double a2 = 4.80688534, double ga = 3, double gc = 2,
                double wf = 6, double charge = 0, double s9 = 0);
    /// @brief Release the device workspace.
    ~D4();
    double s6;     ///< C6 scale.
    double s8;     ///< C8 scale.
    double a1;     ///< BJ slope.
    double a2;     ///< BJ offset [Bohr].
    double ga;     ///< Charge scaling height.
    double gc;     ///< Charge scaling steepness.
    double wf;     ///< Coordination weight factor.
    double charge; ///< Molecular charge [e].
    double s9;     ///< ATM scale.

    /// @brief Evaluate molecular dispersion.
    /// @param frame Nuclear numbers and positions [Å].
    /// @return Energy [Ha].
    double calc_energy(const cpu::Frame& frame) const;

    /// @brief Differentiate dispersion including charge and coordination response.
    /// @param frame Nuclear numbers and positions [Å].
    /// @return Cartesian forces in atom order [Ha/Bohr].
    std::vector<std::array<double, 3>>
    calc_forces(const cpu::Frame& frame) const;

  private:
    struct Workspace;
    mutable std::unique_ptr<Workspace> workspace_;
    cpu::scf::D4Result evaluate(const cpu::Frame&, bool) const;
};
} // namespace ATV::cuda::scf
