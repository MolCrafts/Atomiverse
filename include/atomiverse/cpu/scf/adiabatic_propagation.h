/// @file cpu/scf/adiabatic_propagation.h
/// @brief Coherent singlet amplitudes along a prescribed nuclear path.
#pragma once

#include "atomiverse/cpu/scf/tdhf.h"

#include <complex>
#include <functional>
#include <span>
#include <tuple>
#include <variant>
#include <vector>

namespace ATV::cpu::scf
{
class RHF;

/// @brief Transport amplitudes in the signed root order of the first Frame.
/// Each interval uses a unitary exponential of the mean endpoint generators.
/// No nuclear integration, force feedback or surface hops are performed.
class AdiabaticPropagation
{
  public:
    /// @brief Energies [eV], skew velocity coupling [1/fs] and real orthonormal
    /// state columns in a fixed basis, in the same instantaneous order.
    using Model = std::function<std::tuple<std::vector<double>, RealMatrix, RealMatrix>(const Frame&)>;
    /// @brief Borrow a molecular RHF singlet solver or supply an analytic model.
    using Evaluator = std::variant<std::reference_wrapper<const TDA<RHF>>, Model>;

    /// @brief Set the initial state, reused unchanged on each run.
    /// @param initial_amplitudes Normalized complex vector (dimensionless).
    explicit AdiabaticPropagation(std::vector<std::complex<double>> initial_amplitudes);

    /// @brief Inspect the normalized state used at the start of every run.
    /// @return Read-only view of the dimensionless amplitudes in first-sample order.
    [[nodiscard]] std::span<const std::complex<double>> initial_amplitudes() const noexcept { return initial_; }

    /// @brief Propagate on consecutive geometries with unique absolute overlaps above 0.8.
    /// @param frames Ordered atoms with species, positions and velocities in Frame units.
    /// @param times_fs Strictly increasing finite sample times [fs].
    /// @param evaluator Molecular TDA for the lowest n singlets or a fixed-basis model.
    /// @return Dimensionless complex amplitudes, one row per sample including the initial row.
    [[nodiscard]] linalg::CplxMatrix run(std::span<const Frame> frames, std::span<const double> times_fs,
                                         const Evaluator& evaluator) const;

  private:
    RealMatrix velocity_coupling(const TDA<RHF>& solver, const internal::CisSnapshot& center, const Frame& geometry,
                                 Frame& work) const;
    std::vector<std::complex<double>> initial_;
};
} // namespace ATV::cpu::scf
