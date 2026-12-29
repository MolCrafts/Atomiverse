#pragma once

#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"

namespace ATV::cuda::scf
{

/// @brief Spin-conserving Tamm–Dancoff response of a standalone UHF solve.
template <>
class TDA<UHF>
{
  public:
    /// @brief Borrow a UHF reference.
    /// @param mf Reference that must outlive this solver.
    explicit TDA(const UHF& mf) : mf_(mf) {}

    /// @brief Solve the dense response for at most 512 singles.
    /// @param n_states Number of lowest roots above 0.001 Ha.
    /// @return Excitation energies [eV], dipoles [a.u.] and oscillator strengths.
    cpu::scf::ExcitedStatesResult solve(int n_states);

    /// @brief Jointly normalized X from the last successful solve.
    /// @return Alpha and beta tensors [root, occupied, virtual], dimensionless.
    [[nodiscard]] const auto& amplitudes() const { return x_; }

  private:
    const UHF& mf_;
    std::array<xt::xtensor<double, 3>, 2> x_;
};

#ifndef ATV_GPU_HIP
/// @brief Cartesian TDHF on a standalone closed-shell RHF reference.
template <>
class TDHF<RHF>
{
  public:
    /// @brief Borrow a reference that outlives the response calculation.
    /// @param mf Standalone method, converged before calc_energy().
    explicit TDHF(const RHF& mf) : mf_(mf) {}
    /// @brief Solve the lowest positive RPA roots.
    /// @param n_states Root count in [1, occupied × virtual].
    /// @param channel Spin channel.
    /// @return Energies [eV], dipoles [e·Bohr] and dimensionless strengths.
    [[nodiscard]] cpu::scf::ExcitedStatesResult solve(
        int n_states, cpu::scf::ExcitationChannel channel = cpu::scf::ExcitationChannel::singlet) const;

  private:
    const RHF& mf_;
};
#endif
} // namespace ATV::cuda::scf
