/// @file cuda/evaluate/single_point.cuh
/// @brief cuda::single_point — one CUDA evaluation with one evaluator.
///
/// Builds a `cuda::Evaluate`, runs it once and returns. Mirrors `cpu::single_point`.
///
/// Usage:
/// @code
///   cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
///   cuda::single_point(frame, rhf);
///   // frame.meta.get(kEnergy) [eV] populated.
/// @endcode
///
/// The evaluator is borrowed (lvalue ref) so the caller retains ownership
/// and can inspect its state after the call. To register multiple
/// components, construct a `cuda::Evaluate` directly and add them yourself.
#pragma once

#include <concepts>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"

namespace ATV::cuda
{

/// @brief Run a single-pass CUDA evaluation with one evaluator component.
/// @tparam Evaluator Concrete evaluator component type (deduced).
/// @param frame      Host-resident system state, updated in place.
/// @param evaluator  Evaluator component to run (lvalue — caller retains).
/// @param phase      Phase slot to bind the evaluator on. Defaults to
///                   `evaluate::Phase::evaluate`. Override only if the
///                   evaluator must run during `prepare` or `finalize`.
template <typename Evaluator>
void single_point(cpu::Frame& frame, Evaluator& evaluator, ATV::evaluate::Phase phase = ATV::evaluate::Phase::evaluate,
                  std::optional<ATV::units::Style> requested_style = {})
{
    cuda::Evaluate eval;
    const auto style =
        requested_style.value_or(ATV::units::has_frame_units(frame) && ATV::units::frame_profile(frame) != "electronic"
                                     ? ATV::units::frame_style(frame)
                                     : ATV::units::Style::metal);
    eval.set_units(ATV::units::style_name(style));
    auto run = [&](cpu::Frame& work) {
        if constexpr (std::derived_from<Evaluator, Component>)
            static_cast<Component&>(evaluator).register_standalone_neighbors(eval, work);
        eval.on(phase).add_ref(evaluator);
        eval.run(work);
    };
    if (ATV::units::has_frame_units(frame) && ATV::units::frame_profile(frame) == "electronic")
    {
        ATV::units::evaluate_in(frame, ATV::units::style_name(style), run);
    }
    else
    {
        run(frame);
    }
}

} // namespace ATV::cuda
