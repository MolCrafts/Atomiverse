/// @file python/src/bindings/cuda_hf_handle.cuh
/// @brief Python owner of one CUDA mean-field method.
#pragma once

#include "bind_modules.h"
#include "force_array.h"
#include "molpy_frame_bridge.h"

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cuda/device/error.cuh"

#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::python
{

/// @brief Holds one concrete CUDA method and moves molpy frames in and out.
/// @tparam Method `cuda::scf::RHF`, `UHF` or `RKS`.
template <class Method>
class CudaHfHandle
{
  public:
    /// RKS solves only the energy on the device and cannot join a loop.
    static constexpr bool kHasForces = requires(Method& m) { m.set_compute_force(true); };

    Method method;
    template <class... Args>
        requires std::is_constructible_v<Method, Args...>
    explicit CudaHfHandle(Args&&... args) : method(std::forward<Args>(args)...)
    {
        if constexpr (kHasForces)
            method.set_compute_force(false);
    }

    /// @brief The method as an evaluator of a driver, with its forces.
    Method& evaluator()
        requires kHasForces
    {
        method.set_compute_force(true);
        return method;
    }

    static void require_local()
    {
        if (ATV::cpu::task::LauncherGate{}.active())
            throw std::runtime_error("CUDA HF methods do not support MPI launcher tasks");
    }

    ATV::electronic::EnergyResult run(const nb::object& frame_obj)
    {
        require_local();
        auto frame = borrow_molpy_frame(frame_obj);
        auto work = ATV::cpu::from_molpy(*frame);
        ATV::electronic::EnergyResult result;
        {
            nb::gil_scoped_release release;
            result = energy_(work);
            ATV_CUDA_CHECK(cudaDeviceSynchronize());
        }
        ATV::cpu::to_molpy(work, *frame);
        return result;
    }

    ForceArray forces(const nb::object& frame_obj)
    {
        require_local();
        auto frame = borrow_molpy_frame(frame_obj);
        auto work = ATV::cpu::from_molpy(*frame);
        ATV::cpu::scf::GradientResult result;
        {
            nb::gil_scoped_release release;
            result = method.calc_forces(work);
            ATV_CUDA_CHECK(cudaDeviceSynchronize());
        }
        ATV::cpu::to_molpy(work, *frame);
        return to_force_array(std::span<const double>(result.forces.data(), result.forces.size()));
    }

  private:
    /// A driver that holds the method asks for forces; a call for the energy does not.
    ATV::electronic::EnergyResult energy_(ATV::cpu::Frame& work)
    {
        if constexpr (kHasForces)
        {
            const ATV::detail::ScopeExit restore(
                [this, old = method.compute_force()] { method.set_compute_force(old); });
            method.set_compute_force(false);
            return method.calc_energy(work);
        }
        else
        {
            return method.calc_energy(work);
        }
    }
};

} // namespace ATV::python
