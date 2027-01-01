/// @file cpu/evaluate/single_point.h
/// @brief cpu::single_point — one evaluation with one evaluator or method.
///
/// Builds a `cpu::Evaluate`, runs it once and returns.
///
/// Binds via `on(phase).add_ref`:
/// - **Method-driver** (`cpu::scf::RHF` etc.): nested driver node, budget
///   defaults to `default_budget()` (= `max_iter`).
/// - **Component evaluator** (`GPWEvaluator`, DFTB/xTB, …): component
///   node on the evaluate phase.
///
/// Usage:
/// @code
///   cpu::scf::RHF scf{};
///   scf.set_compute_force(false);
///   cpu::single_point(frame, scf);
///   // frame.meta.get(kEnergy) populated [eV]; scf.energy() in Hartree;
///   // wavefunction on scf.determinant().
/// @endcode
///
/// The evaluator is borrowed (lvalue ref) so the caller retains
/// ownership and can inspect its result state (`determinant()` /
/// `energy()`-style accessors) after the call. To register multiple
/// components, construct a `cpu::Evaluate` directly and add them yourself.
#pragma once

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu
{

/// @brief Run a single-pass evaluation with one evaluator or method-driver.
/// @param frame      System state, updated in place.
/// @param evaluator  Component evaluator or mean-field method-driver
///                   (lvalue — caller retains).
/// @param phase      Phase slot to bind on. Defaults to
///                   `evaluate::Phase::evaluate`.
template <typename Evaluator>
void single_point(cpu::Frame& frame, Evaluator& evaluator, ATV::evaluate::Phase phase = ATV::evaluate::Phase::evaluate,
                  std::optional<units::Style> requested_style = {})
{
    cpu::Evaluate eval;
    const auto style = requested_style.value_or(
        units::has_frame_units(frame) && units::frame_profile(frame) != "electronic" ? units::frame_style(frame)
                                                                                     : units::Style::metal);
    eval.set_units(units::style_name(style));
    auto run = [&](Frame& work) {
        if constexpr (requires {
                          register_standalone_neighbors(eval, evaluator, work, eval.units().length_from_angstrom);
                      })
        {
            if (!units::has_frame_units(work))
                units::annotate(work, eval.units().name());
            register_standalone_neighbors(eval, evaluator, work,
                                          units::for_frame(eval.units(), work).length_from_angstrom);
        }
        eval.on(phase).add_ref(evaluator);
        eval.run(work);
    };
    if (units::has_frame_units(frame) && units::frame_profile(frame) == "electronic")
    {
        units::evaluate_in(frame, units::style_name(style), run);
    }
    else
    {
        run(frame);
    }
}

} // namespace ATV::cpu
