/// @file cuda/frame/precision.cuh
/// @brief Device/host codecs of the CUDA precision contract: split coordinates
///        and fixed-point forces. See force_codec.h for the representation.
///
/// Coordinates: `load_position` reconstructs the integration value from the
/// stored primary + correction pair, `store_position` splits it again
/// (`hi = round(v)`, `lo = round(v - hi)`).
///
/// Requires nvcc (atomics); host-only conversions are `__host__ __device__`.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstdint>

#include "atomiverse/cuda/device/two_float.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda
{

// ── Coordinates ───────────────────────────────────────────────────────

/// @brief Reconstruct a coordinate for integration.
/// @tparam Real `mixed_t`, or `TwoFloat`, which holds a stored pair as it is.
/// @param primary Stored coordinate column [Angstrom].
/// @param correction Correction column, or null without correction.
/// @param i Row.
/// @return Coordinate [Angstrom] in integration precision.
template <class Real = mixed_t>
__host__ __device__ __forceinline__ Real load_position(const pos_t* primary, const pos_t* correction, int i)
{
    if constexpr (std::is_same_v<Real, TwoFloat>)
    {
        static_assert(kPositionCorrection, "only split coordinates are two-float numbers");
        return {primary[i], correction[i]};
    }
    else if constexpr (kPositionCorrection)
    {
        return static_cast<mixed_t>(primary[i]) + static_cast<mixed_t>(correction[i]);
    }
    else
    {
        return static_cast<mixed_t>(primary[i]);
    }
}

/// @brief Split an integration coordinate into its stored representation.
/// @param value Coordinate [Angstrom].
/// @param primary Receives the force-path value.
/// @param correction Receives the remainder (unchanged without correction).
__host__ __device__ __forceinline__ void split_position(mixed_t value, pos_t& primary, pos_t& correction)
{
    primary = static_cast<pos_t>(value);
    if constexpr (kPositionCorrection)
        correction = static_cast<pos_t>(value - static_cast<mixed_t>(primary));
}

/// @brief Store an integration coordinate into the stored columns.
/// @param primary Stored coordinate column [Angstrom].
/// @param correction Correction column, or null without correction.
/// @param i Row.
/// @param value Coordinate [Angstrom].
__host__ __device__ __forceinline__ void store_position(pos_t* primary, pos_t* correction, int i, mixed_t value)
{
    pos_t hi = 0;
    auto lo = static_cast<pos_t>(0);
    split_position(value, hi, lo);
    primary[i] = hi;
    if constexpr (kPositionCorrection)
        correction[i] = lo;
}

/// @brief Store a two-float coordinate, which is the stored pair.
__host__ __device__ __forceinline__ void store_position(pos_t* primary, pos_t* correction, int i, TwoFloat value)
{
    primary[i] = value.hi;
    correction[i] = value.lo;
}

/// @brief Call `body.operator()<Real>()` with the number type of an
///        integration kernel: `TwoFloat` if `two_float` holds and coordinates
///        are split, `mixed_t` otherwise.
template <class Body>
void with_integration_type(bool two_float, Body&& body)
{
    if constexpr (kPositionCorrection)
    {
        if (two_float)
        {
            body.template operator()<TwoFloat>();
            return;
        }
    }
    body.template operator()<mixed_t>();
}

// ── Fixed-point forces ────────────────────────────────────────────────

/// @brief Encode a two-float contribution, its second part included.
///
/// The second part needs the slow 64-bit conversion only beyond 2^31 ticks.
/// @param value Contribution [eV/Angstrom].
/// @param encoded Receives the fixed-point representation on success.
/// @return Whether the contribution fits, as for the builtin types.
__device__ __forceinline__ bool encode_force(TwoFloat value, long long& encoded)
{
    const TwoFloat scaled = value * TwoFloat(kForceFixedScale);
    constexpr auto limit = static_cast<float>(kFixedLimit);
    if (!(scaled.hi < limit && scaled.hi > -limit))
        return false;
    encoded = static_cast<long long>(scaled.hi) + (fabsf(scaled.lo) < 0x1p31F
                                                       ? static_cast<long long>(static_cast<int>(scaled.lo))
                                                       : static_cast<long long>(scaled.lo));
    return true;
}

/// @brief Record a fault; the first recorded row wins.
/// @param fault Frame fault record (null: no record available).
/// @param kind Fault kind from `ForceFault`.
/// @param row Local row of the offending force.
__device__ __forceinline__ void raise_force_fault(ForceFault* fault, unsigned kind, int row)
{
    if (fault == nullptr)
        return;
    atomicCAS(&fault->row, -1, row);
    atomicOr(&fault->kinds, kind);
}

/// @brief Record a device reserve that a rebuild outgrew.
/// @param fault Frame fault record (null: ignored).
/// @param required Entries the rebuild needed.
__device__ __forceinline__ void raise_capacity_fault(ForceFault* fault, long long required)
{
    if (fault == nullptr)
        return;
    atomicMax(&fault->required, required);
    atomicOr(&fault->kinds, ForceFault::kCapacity);
}

/// @brief State-writer gate: true once any fault froze the device state.
///
/// Thermostats, barostats, box writers and momentum removal return early so
/// a run that faulted stays at its faulting step while the host has not yet
/// observed the fault. Uniform across the grid: faults are raised by earlier
/// kernels in stream order.
/// @param fault Frame fault record (null: never frozen).
__device__ __forceinline__ bool state_frozen(const ForceFault* fault) { return fault != nullptr && fault->kinds != 0; }

/// @brief Check an atomic limb addition without invoking signed overflow.
__device__ __forceinline__ void check_fixed_sum(long long old, long long added, ForceFault* fault, int i)
{
    long long sum = 0;
    if (!force_codec::sum_word(old, added, sum) || (std::is_same_v<fixed_t, long long> && sum == LLONG_MIN))
        raise_force_fault(fault, ForceFault::kAccumulation, i);
}

/// @brief Deposit the residual first and defer only the coarse overflow check.
/// This keeps the twelve pending torsion adds at two registers per saved limb.
/// The returned values of independent atomics are not a coherent pair. Near
/// either limit, acquire the release sequence of coarse RMWs before reading
/// the residual. The last coarse writer thus sees every residual deposit.
template <force_codec::Storage Word>
__device__ __forceinline__ long long deposit_fixed(Word* force, int i, Word encoded, ForceFault* fault,
                                                   long long& added)
{
    using U = unsigned long long;
    if constexpr (std::is_same_v<Word, ForceWords>)
    {
        auto* residual = reinterpret_cast<U*>(&force[i].residual);
        const U previous = atomicAdd(residual, U(encoded.residual));
        check_fixed_sum(static_cast<long long>(previous), encoded.residual, fault, i);
        added = encoded.coarse;
        __threadfence(); // Publish the residual before the coarse RMW.
        const U old = atomicAdd(reinterpret_cast<U*>(&force[i].coarse), static_cast<U>(added));
        const auto coarse = static_cast<long long>(old + static_cast<U>(added));
        constexpr long long max_carry = (LLONG_MAX / kResidualScale + 1);
        if (coarse <= LLONG_MIN + max_carry || coarse >= LLONG_MAX - max_carry)
        {
            __threadfence(); // Acquire only on the near-limit path.
            const auto current = static_cast<long long>(atomicAdd(residual, 0ULL));
            if (!force_codec::in_force_range({coarse, current}))
                raise_force_fault(fault, ForceFault::kAccumulation, i);
        }
        return static_cast<long long>(old);
    }
    else
    {
        added = encoded;
        return static_cast<long long>(atomicAdd(reinterpret_cast<U*>(force + i), static_cast<U>(added)));
    }
}

/// @brief A thread's fixed-point force adds whose wraparound check is
///        deferred until the kernel has done other work (typically its
///        block energy/virial reduction), hiding the atomic return latency.
///
/// Slots are addressed by compile-time constant indices so the record stays
/// in registers; a slot whose row is negative is skipped.
/// @tparam N Number of adds per thread.
template <int N>
struct DeferredForceAdds
{
    long long old[N];   ///< Words returned by the atomics.
    long long added[N]; ///< Encoded contributions.
    int row[N];         ///< Destination rows, -1 for an unused slot.

    __device__ __forceinline__ DeferredForceAdds()
    {
#pragma unroll
        for (int k = 0; k < N; ++k)
            row[k] = -1;
    }

    /// @brief Encode and add a contribution into slot k.
    /// @tparam T Precision the contribution was computed in.
    /// @param k Slot (compile-time constant at the call site).
    /// @param force Force column.
    /// @param i Row (negative: skip).
    /// @param value Contribution [eV/Angstrom].
    /// @param fault Frame fault record.
    template <typename T>
    __device__ __forceinline__ void add(int k, fixed_t* force, int i, T value, ForceFault* fault)
    {
        if (i < 0)
            return;
        fixed_t encoded;
        if (!encode_force(value, encoded))
        {
            raise_force_fault(fault, ForceFault::kConversion, i);
            return;
        }
        old[k] = deposit_fixed(force, i, encoded, fault, added[k]);
        row[k] = i;
    }

    /// @brief Check every recorded add for wraparound.
    /// @param fault Frame fault record.
    __device__ __forceinline__ void check(ForceFault* fault) const
    {
#pragma unroll
        for (int k = 0; k < N; ++k)
        {
            if (row[k] >= 0)
                check_fixed_sum(old[k], added[k], fault, row[k]);
        }
    }
};

/// @brief Add an encoded word to a force slot, detecting wraparound.
/// @param force Force column.
/// @param i Row.
/// @param encoded Fixed-point contribution.
/// @param fault Frame fault record.
__device__ __forceinline__ void add_fixed(fixed_t* force, int i, fixed_t encoded, ForceFault* fault)
{
    long long added = 0;
    const auto old = deposit_fixed(force, i, encoded, fault, added);
    check_fixed_sum(old, added, fault, i);
}

/// @brief Accumulate a force contribution into a fixed-point column.
/// @tparam T Precision the contribution was computed in.
/// @param force Force column.
/// @param i Row.
/// @param value Contribution [eV/Angstrom].
/// @param fault Frame fault record.
template <typename T>
__device__ __forceinline__ void add_force(fixed_t* force, int i, T value, ForceFault* fault)
{
    fixed_t encoded;
    if (!encode_force(value, encoded))
    {
        raise_force_fault(fault, ForceFault::kConversion, i);
        return;
    }
    add_fixed(force, i, encoded, fault);
}

/// @brief Add a force contribution to a slot owned by the calling thread.
///
/// Same encoding and fault semantics as `add_force`, without the atomic: for
/// per-atom fixes where exactly one thread touches row i.
/// @tparam T Precision the contribution was computed in.
/// @param force Force column.
/// @param i Row.
/// @param value Contribution [eV/Angstrom].
/// @param fault Frame fault record.
template <typename T>
__device__ __forceinline__ void add_force_owned(fixed_t* force, int i, T value, ForceFault* fault)
{
    fixed_t encoded;
    if (!encode_force(value, encoded))
    {
        raise_force_fault(fault, ForceFault::kConversion, i);
        return;
    }
    if (!force_codec::sum_fixed(force[i], encoded, force[i]))
        raise_force_fault(fault, ForceFault::kAccumulation, i);
}

/// @brief Overwrite a force slot.
/// @tparam T Precision the value was computed in.
/// @param force Force column.
/// @param i Row.
/// @param value Force [eV/Angstrom].
/// @param fault Frame fault record.
template <typename T>
__device__ __forceinline__ void store_force(fixed_t* force, int i, T value, ForceFault* fault)
{
    fixed_t encoded{};
    if (!encode_force(value, encoded))
        raise_force_fault(fault, ForceFault::kConversion, i);
    force[i] = encoded;
}

/// @brief Integrator gate: true when the Frame forces may be consumed.
///
/// On the first refusal, one thread stamps the step and the offending row's
/// global tag for the run-return report.
/// @param fault Frame fault record (null: always valid).
/// @param tag Global tag column of the same Frame.
/// @param step Current step index.
/// @return False when any fault kind is set.
__device__ __forceinline__ bool forces_consumable(ForceFault* fault, const std::int64_t* tag, long long step)
{
    if (fault == nullptr || fault->kinds == 0)
        return true;
    if (blockIdx.x == 0 && threadIdx.x == 0 && fault->step < 0)
    {
        fault->step = step;
        fault->tag = (fault->row >= 0 && tag != nullptr) ? tag[fault->row] : -1;
    }
    return false;
}

/// @brief The step a launch runs: the backend's device step copy when
///        present (a replayed graph reads the step it actually runs), the
///        host step otherwise (component tests without a backend, setup).
__device__ __forceinline__ long long current_step(const long long* step_ptr, long long step)
{
    return step_ptr ? *step_ptr : step;
}

/// @brief Integrator gate reading the step index from device memory, so a
///        replayed graph stamps the step it actually ran (null: `step`).
__device__ __forceinline__ bool forces_consumable(ForceFault* fault, const std::int64_t* tag, const long long* step_ptr,
                                                  long long step)
{
    if (fault == nullptr || fault->kinds == 0)
        return true;
    return forces_consumable(fault, tag, current_step(step_ptr, step));
}

} // namespace ATV::cuda
