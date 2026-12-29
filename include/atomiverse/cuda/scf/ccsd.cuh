/// @file cuda/scf/ccsd.cuh
/// @brief Canonical coupled cluster on a borrowed CUDA reference.
#pragma once

#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"

namespace ATV::cuda::scf
{

/// @brief All-electron closed-shell CCSD energy with device amplitude iteration.
template <>
class CCSD<RHF> : public cpu::scf::internal::AmplitudeIteration
{
  public:
    /// @brief Bind the canonical reference.
    /// @param mf Borrowed RHF without a level shift. It must outlive the solve.
    explicit CCSD(RHF& mf);

    /// @brief Solve and publish the correlated total in Frame units.
    /// @param frame Molecular geometry in run units.
    /// @return Energies [Hartree] and iteration count.
    cpu::scf::CCSDResult calc_energy(cpu::Frame& frame);
    /// @brief Solve without changing the geometry or metadata.
    /// @param frame Molecular geometry in run units.
    /// @return Energies [Hartree] and iteration count.
    cpu::scf::CCSDResult calc_energy(const cpu::Frame& frame);
    /// @brief Report the last solve status.
    /// @return True on successful convergence.
    [[nodiscard]] bool converged() const { return result_.converged; }

  private:
    friend class RHF;
    struct Storage;
    std::shared_ptr<Storage> storage_;
    void prepare_device_(const SCFWorkspace& /*ws*/, cuda::Context& /*ctx*/, cuda::Frame& /*frame*/, bool /*unused*/);
    void evaluate_device_(const SCFWorkspace& /*ws*/, cuda::Context& /*ctx*/, cuda::Frame& /*frame*/, bool /*unused*/);
    double retrieve_result_(cuda::Context& /*ctx*/);
    RHF& mf_;
    cpu::scf::CCSDResult result_{};
};
CCSD(RHF&) -> CCSD<RHF>;

namespace internal
{
class UhfScfCycle;
}
/// @brief All-electron UCCSD ground-state energies on a borrowed CUDA UHF reference.
template <>
class CCSD<UHF> : public cpu::scf::internal::AmplitudeIteration
{
  public:
    /// @brief Bind the reference.
    /// @param mf UHF reference, must outlive this object.
    explicit CCSD(UHF& mf);
    /// @brief Run UHF and UCCSD and publish total energy.
    /// @param frame Geometry and result in Frame units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CCSDResult calc_energy(cpu::Frame& frame);
    /// @brief Evaluate without publishing.
    /// @param frame Geometry in Frame units.
    /// @return Energies in Hartree and amplitude convergence.
    cpu::scf::CCSDResult calc_energy(const cpu::Frame& frame);
    /// @brief Last solve status.
    /// @return Whether both amplitude checks passed.
    [[nodiscard]] bool converged() const { return result_.converged; }
    /// @brief Returned-amplitude diagnostic.
    /// @return Packed increment norm (dimensionless).
    [[nodiscard]] double residual_l2() const { return norm_; }
    /// @brief Returned-amplitude diagnostic.
    /// @return Largest absolute increment (dimensionless).
    [[nodiscard]] double residual_max() const { return maximum_; }

  private:
    friend class UHF;
    void solve(cuda::Context& /*ctx*/, cuda::Frame& /*frame*/, internal::UhfScfCycle& reference);
    UHF& mf_;
    cpu::scf::CCSDResult result_{};
    double norm_ = 0, maximum_ = 0;
};
CCSD(UHF&) -> CCSD<UHF>;
} // namespace ATV::cuda::scf
