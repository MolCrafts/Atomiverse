#pragma once
#include "atomiverse/core/precision.h"
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ATV::scf
{
/// @brief Fixed-nuclei electronic observables in atomic units.
struct RTSample
{
    double time{};                                       ///< Time since impulse [atomic time units].
    std::array<double, 3> dipole{};                      ///< Nuclear plus electronic dipole [e Bohr].
    double electrons{};                                  ///< Tr(PS) [electrons].
    double hermiticity{};                                ///< Max entry of P − P†, worst spin for UHF.
    double idempotency{};                                ///< Max MO defect D² − 2D (RHF) or worst Dσ² − Dσ (UHF).
    std::vector<std::complex<double>> density;           ///< Column-major total AO P, empty between snapshots.
    std::optional<std::array<double, 2>> spin_electrons; ///< Measured α, β counts for UHF only.
};

/// @brief Samples ordered as 0−, 0+, then each completed step. The first
/// two, each stride boundary and the final sample include the AO density.
struct RTTrajectory
{
    int nao{};                     ///< Number of AO rows and columns.
    std::vector<RTSample> samples; ///< History in atomic units.
};
namespace internal
{
// Samples 0 and 1 are the two sides of the impulse. The last sample
// always has a slot, even when the final stride is incomplete.
struct RTSnapshots
{
    BigInt steps, stride;
    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        constexpr BigInt slot(BigInt sample) const
    {
        if (sample == 0)
            return 0;
        const BigInt step = sample - 1;
        if (step % stride == 0)
            return 1 + step / stride;
        return step == steps ? 2 + step / stride : -1;
    }
    [[nodiscard]] constexpr BigInt count() const { return steps + 2; }
    [[nodiscard]] constexpr BigInt size() const { return slot(count() - 1) + 1; }

    void prepare(RTTrajectory& trace, double dt) const
    {
        trace.samples.resize(count());
        for (BigInt i = 0; i < count(); ++i)
        {
            auto& sample = trace.samples[i];
            sample.time = i ? (i - 1) * dt : 0;
            if (slot(i) >= 0)
                sample.density.resize(static_cast<std::size_t>(trace.nao) * trace.nao);
        }
    }
};

struct RTImpulse
{
    static constexpr double gradient_limit = 1e-12; // Hartree
    double dt;
    RTSnapshots snapshots;
    std::array<double, 3> kick;
    bool frozen;

    RTImpulse(double timestep, BigInt steps, std::array<double, 3> field, bool frozen_fock, BigInt stride)
        : dt(timestep), snapshots{steps, stride}, kick(field), frozen(frozen_fock)
    {
        if (!(dt > 0) || steps <= 0 || steps > std::numeric_limits<BigInt>::max() - 2 || !std::isfinite(dt * steps) ||
            stride <= 0)
        {
            throw std::invalid_argument("RTTDHF requires finite positive time, "
                                        "step count and snapshot stride");
        }
        for (double value : kick)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("RTTDHF requires a finite impulse");
        }
    }
};
} // namespace internal
} // namespace ATV::scf
