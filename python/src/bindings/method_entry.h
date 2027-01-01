/// @file python/src/bindings/method_entry.h
/// @brief Shared Python energy, force and result bindings over a borrowed molpy.Frame.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

#include <nanobind/nanobind.h>

namespace ATV::cpu::semiempirical::internal
{
// Frame import and export can throw outside the native method. Keep the
// same failure contract for methods that grant access to their result cache.
template <class Method>
class FrameEvaluation
{
  public:
    explicit FrameEvaluation(Method& method) : method_(method) {}
    ~FrameEvaluation()
    {
        if constexpr (requires { method_.invalidate_results(); })
        {
            if (std::uncaught_exceptions() > exceptions_)
                method_.invalidate_results();
        }
    }

    FrameEvaluation(const FrameEvaluation&) = delete;
    FrameEvaluation& operator=(const FrameEvaluation&) = delete;

  private:
    Method& method_;
    int exceptions_ = std::uncaught_exceptions();
};
} // namespace ATV::cpu::semiempirical::internal

/// @brief Refuse a solve that the MPI launcher cannot dispatch.
inline void require_no_launcher()
{
    if (ATV::cpu::task::LauncherGate{}.active())
    {
        throw std::runtime_error("this method has no MPI single-point task "
                                 "payload; run without the launcher");
    }
}

/// @brief Write energy and charges back. Existing force columns keep their
///        values, and a Frame without force columns gets none.
/// @param work Evaluated Frame; loses the force columns `frame` lacks.
/// @param frame Borrowed molpy.Frame the geometry came from.
inline void publish_energy(ATV::cpu::Frame& work, molrs::FrameRef& frame)
{
    const auto columns = molrs::frame_block_columns(frame, "atoms");
    for (const char* key : {"fx", "fy", "fz"})
    {
        if (std::ranges::none_of(columns, [&](const auto& name) { return name == key; }))
            work.block("atoms").erase(key);
    }
    ATV::cpu::to_molpy(work, frame);
}

/// @brief Evaluate locally and publish the energy and any charges, preserving forces.
/// @param method Borrowed method.
/// @param frame_obj A `molpy.Frame`, unchanged when the evaluation fails.
/// @return Copy of the result of the method.
template <class Method>
auto frame_energy(Method& method, const nb::object& frame_obj)
{
    auto frame = borrow_molpy_frame(frame_obj);
    auto work = ATV::cpu::from_molpy(*frame);
    auto result = [&] {
        const nb::gil_scoped_release release;
        return method.calc_energy(work);
    }();
    publish_energy(work, *frame);
    return result;
}

/// @brief Evaluate energy only outside the multi-rank MPI launcher.
template <class Method>
auto method_energy(Method& method, const nb::object& frame_obj)
{
    const ATV::cpu::semiempirical::internal::FrameEvaluation evaluation(method);
    require_no_launcher();
    return frame_energy(method, frame_obj);
}

/// @brief Evaluate and return the forces as an (n_atoms, 3) array in Frame
///        units, also written to fx/fy/fz with the energy and charges.
/// @param method Borrowed method; its `last_*()` accessors are populated.
/// @param frame_obj A `molpy.Frame`, unchanged when the evaluation fails.
template <class Method>
ForceArray method_forces(Method& method, const nb::object& frame_obj)
{
    auto frame = borrow_molpy_frame(frame_obj);
    auto work = ATV::cpu::from_molpy(*frame);
    {
        nb::gil_scoped_release release;
        method.calc_forces(work);
    }
    const int n = work.nlocal();
    std::vector<double> flat(3 * static_cast<std::size_t>(n));
    int axis = 0;
    for (auto key : {ATV::kAtom_fx, ATV::kAtom_fy, ATV::kAtom_fz})
    {
        const auto* column = work.span(key).data();
        for (int i = 0; i < n; ++i)
            flat[3 * static_cast<std::size_t>(i) + axis] = column[i];
        ++axis;
    }
    ATV::cpu::to_molpy(work, *frame);
    return to_force_array(flat);
}

/// @brief `method_forces` for a method without an MPI task payload.
template <class Method>
ForceArray local_forces(Method& method, const nb::object& frame_obj)
{
    const ATV::cpu::semiempirical::internal::FrameEvaluation evaluation(method);
    require_no_launcher();
    return method_forces(method, frame_obj);
}

/// @brief Bind `calc_energy(frame)` and `calc_forces(frame)`.
/// @param cls Python class of the method.
template <class Method, class... Extra>
void bind_entries(nb::class_<Method, Extra...>& cls)
{
    cls.def("calc_energy", &method_energy<Method>, nb::arg("frame"),
            "Write energy and charges, keep existing forces, and return the EnergyResult.")
        .def("calc_forces", &local_forces<Method>, nb::arg("frame"),
             "Write energy, charges and forces; return the (N, 3) forces in "
             "Frame units.");
}

/// @brief Bind the results that every semiempirical method keeps.
/// @param cls Python class of the method.
template <class Method, class... Extra>
void bind_last_results(nb::class_<Method, Extra...>& cls)
{
    cls.def(
           "last_energy", [](const Method& m) { return m.last_energy(); },
           "Energy of the last evaluation in the units of its Frame, equal to "
           "frame.meta['energy']. NaN before the first evaluation and after a "
           "failed one.")
        .def(
            "last_charges", [](const Method& m) { return to_vector_array(m.last_charges()); },
            "Atomic charges [e] of the last evaluation, copied in Frame order. "
            "Empty before the first evaluation and after a failed one.");
}

/// @brief Bind the convergence record of a self-consistent method.
/// @param cls Python class of the method.
template <class Method, class... Extra>
void bind_last_scc(nb::class_<Method, Extra...>& cls)
{
    cls.def(
           "last_scc_iterations", [](const Method& m) { return m.last_scc_iterations(); },
           "Self-consistency iterations of the last solve.")
        .def(
            "last_scc_residual", [](const Method& m) { return m.last_scc_residual(); },
            "Residual of the last solve, in the units of its tolerance.");
}

/// @brief Bind the finite-temperature results.
/// @param cls Python class of the method.
template <class Method, class... Extra>
void bind_last_thermal(nb::class_<Method, Extra...>& cls)
{
    cls.def(
           "last_internal_energy", [](const Method& m) { return m.last_internal_energy(); },
           "Energy before the entropy term, in the units of last_energy(), "
           "which is the free energy.")
        .def(
            "last_entropy", [](const Method& m) { return m.last_entropy(); }, "Electronic entropy in k_B.")
        .def(
            "last_electron_count", [](const Method& m) { return m.last_electron_count(); },
            "Electrons in the last density.")
        .def(
            "last_occupations", [](const Method& m) { return to_vector_array(m.last_occupations()); },
            "Orbital occupations [e] in energy order within each sampled k point, without k weights.");
}
