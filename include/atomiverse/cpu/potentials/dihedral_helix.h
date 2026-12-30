#pragma once

#include "atomiverse/cpu/potentials/dihedral.h"
#include "atomiverse/cpu/potentials/periodic_torsion.h"

namespace ATV::cpu
{
/// @brief Guo–Thirumalai torsion A(1−cos φ) + B(1+cos 3φ) + C(1+cos(φ+π/4)).
/// The ordered dihedral determines the sign of φ. No endpoint pair term is added.
class DihedralHelix final : public Dihedral
{
  public:
    /// @brief Set one finite triple per zero-based dihedral type.
    /// @param A First harmonic amplitudes in run energy units.
    /// @param B Third harmonic amplitudes in run energy units.
    /// @param C Shifted harmonic amplitudes in run energy units.
    /// @throws std::invalid_argument for empty, mismatched or nonfinite coefficients.
    DihedralHelix(const std::vector<double>& A, const std::vector<double>& B, const std::vector<double>& C);

    /// @return First harmonic amplitudes in run energy units.
    [[nodiscard]] std::vector<double> A() const { return amplitudes(0); }
    /// @return Third harmonic amplitudes in run energy units.
    [[nodiscard]] std::vector<double> B() const { return amplitudes(1); }
    /// @return Shifted harmonic amplitudes in run energy units.
    [[nodiscard]] std::vector<double> C() const { return amplitudes(2); }
    [[nodiscard]] std::string name() const override { return "helix_dihedral"; }

    void build(const BuildContext& ctx) override { set_.build(ctx); }
    void destroy(const DestroyContext& /*ctx*/) override { set_.destroy(); }

  private:
    void compute(const LaunchContext& ctx) override { set_.compute(ctx); }
    [[nodiscard]] std::vector<double> amplitudes(int harmonic) const;
    md::PeriodicTorsionSet set_;
};
} // namespace ATV::cpu
