#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/energy_result.h"
#include <optional>

namespace ATV::cpu::scf
{
/// @brief Nonrelativistic molecular generalized Kohn–Sham with LSDA
/// or multi-collinear PBE on the Fine grid. Spinors use all alpha AOs first.
class GKS : public cpu::Driver<ATV::scf::Phase>, public HF
{
  public:
    /// @brief Occupy one spinor per electron. Require an occupied–virtual gradient norm below 1e-8 Ha.
    /// @param basis Gaussian basis, with normalized STO-3G contractions.
    /// @param charge Molecular charge [e].
    /// @param tol Absolute energy change threshold [Ha].
    /// @param max_iter Maximum number of SCF steps.
    /// @param functional Slater exchange with VWN5 correlation or PBE.
    /// @param spin_samples Full Lebedev spin sphere size for PBE (default 770). Omit for LSDA.
    explicit GKS(BasisSet basis, int charge = 0, double tol = 1e-11, int max_iter = 200,
                 xc::XCType functional = xc::XCType::LSDA, std::optional<int> spin_samples = {});
    ~GKS() override;
    GKS(GKS&&) noexcept;
    GKS(const GKS&) = delete;
    GKS& operator=(const GKS&) = delete;
    GKS& operator=(GKS&&) = delete;

    /// @brief Gaussian basis.
    BasisSet basis() const { return basis_; }
    /// @brief Molecular charge [e].
    int charge() const { return charge_; }
    /// @brief Energy change threshold [Ha].
    double tol() const { return tol_; }
    /// @brief Maximum SCF iterations.
    int max_iter() const { return max_iter_; }
    /// @brief Exchange–correlation functional.
    /// @return LSDA or PBE.
    xc::XCType xc() const;
    /// @brief Angular resolution of the spin projection.
    /// @return Full sphere point count for PBE, empty for LSDA.
    std::optional<int> spin_samples() const;
    /// @brief Replace the core guess and invalidate all results.
    /// @param density Hermitian spinor AO density, Tr(PS) = electron count.
    void set_initial_density(const linalg::CplxMatrix& density);
    /// @brief Evaluate the supplied initial density without iterating.
    /// @param frame Molecular geometry and atomic numbers.
    /// @return Total energy [Ha]. Leaves the Frame unchanged.
    double calc_fixed_energy(const Frame& frame);
    /// @brief Solve self-consistently and publish energy in the Frame's units.
    /// @param frame Molecular geometry and atomic numbers.
    /// @return Converged total energy [Ha] and iteration count.
    ATV::electronic::EnergyResult calc_energy(Frame& frame);
    /// @brief Analytic nuclear forces are unavailable.
    /// @param frame Unused.
    /// @throws std::runtime_error Always.
    GradientResult calc_forces(Frame& frame);
    /// @brief Last evaluated density in blocked spinor AO order.
    const linalg::CplxMatrix& density() const;
    /// @brief XC potential [Ha] at the last evaluated density.
    const linalg::CplxMatrix& vxc() const;
    /// @brief Coulomb plus XC potential [Ha] at the last evaluated density.
    const linalg::CplxMatrix& veff() const;
    /// @brief Last exchange–correlation energy [Ha].
    double exc_ha() const;
    bool uses_electronic_frame() const override { return true; }
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return false; }
    bool requires_full_frame() const override { return true; }
    BigInt default_budget() const override { return max_iter_; }
    BigInt run_nested_erased(cpu::Context& ctx, Frame& frame, BigInt budget) override;

  protected:
    void validate_components() const override {}

  private:
    struct Loop;
    BasisSet basis_;
    int charge_;
    double tol_;
    int max_iter_;
    std::unique_ptr<Loop> loop_;
    ATV::electronic::EnergyResult solve(Frame& frame, cpu::Context* parent, int cap);
};
} // namespace ATV::cpu::scf
