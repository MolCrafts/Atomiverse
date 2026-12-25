#pragma once

#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cuda/scf/uhf.cuh"

namespace ATV::cuda::scf {

/// @brief Spin-conserving Tamm–Dancoff response of a standalone UHF solve.
template <>
class TDA<UHF> {
  public:
    /// @brief Borrow a UHF reference.
    /// @param mf Reference that must outlive this solver.
    explicit TDA(const UHF& mf) : mf_(mf) {}

    /// @brief Solve the dense response for at most 512 singles.
    /// @param n_states Number of lowest roots above 0.001 Ha.
    /// @return Excitation energies [eV], dipoles [a.u.] and oscillator strengths.
    cpu::scf::ExcitedStatesResult run(int n_states);

    /// @brief Jointly normalized X from the last successful solve.
    /// @return Alpha and beta tensors [root, occupied, virtual], dimensionless.
    const auto& amplitudes() const { return x_; }

  private:
    const UHF& mf_;
    std::array<xt::xtensor<double, 3>, 2> x_;
};

} // namespace ATV::cuda::scf
