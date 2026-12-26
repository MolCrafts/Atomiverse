#include "atomiverse/cpu/multiscale/elastic_solid.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"

namespace ATV::cpu {

namespace {

/// Direction of a displacement unknown.
int displacement_axis(const fem::Unknown& unknown) {
    const auto& displacement = fem::Elasticity::kUnknowns;
    for (int d = 0; d < 3; ++d)
        if (std::string_view(unknown.value.key) == displacement[d].value.key)
            return d;
    throw std::invalid_argument(
        std::string("ElasticSolid: the weak form solves for '")
        + unknown.value.key + "', which is not a displacement");
}

} // namespace

ElasticSolid::ElasticSolid(double density) : density_(density) {
    if (!(density > 0) || !std::isfinite(density))
        throw std::invalid_argument("ElasticSolid needs a positive density");
}

void ElasticSolid::set_element(std::shared_ptr<const fem::Element> element) {
    if (!element)
        throw std::invalid_argument(
            "ElasticSolid::set_element requires an element");
    element_ = std::move(element);
}

void ElasticSolid::set_weak_form(
    std::shared_ptr<const fem::WeakForm> weak_form) {
    if (!weak_form)
        throw std::invalid_argument(
            "ElasticSolid::set_weak_form requires a weak form");
    weak_form_ = std::move(weak_form);
}

std::vector<DefaultBinding> ElasticSolid::default_bindings() const {
    return {ATV::make_binding(ATV::md::Phase::initial_integrate),
            ATV::make_binding(ATV::md::Phase::force),
            ATV::make_binding(ATV::md::Phase::final_integrate)};
}

void ElasticSolid::set_timestep(double timestep) {
    if (!(timestep > 0) || !std::isfinite(timestep))
        throw std::invalid_argument(
            "ElasticSolid: the timestep must be positive");
    dt_ = timestep;
}

void ElasticSolid::build(const BuildContext& ctx) {
    if (!element_ || !weak_form_)
        throw std::logic_error(
            "ElasticSolid: call set_element and set_weak_form before run");
    if (!(dt_ > 0))
        throw std::logic_error(
            "ElasticSolid: add an integrator that sets the timestep");
    if (multi_rank_dd(ctx.runtime))
        throw std::runtime_error(
            "ElasticSolid: spatial decomposition is unsupported");
    const Frame& frame = ctx.frame;
    axis_.clear();
    for (const fem::Unknown& unknown : weak_form_->unknowns()) {
        axis_.push_back(displacement_axis(unknown));
        // Resolved here so that a missing column fails before the first step.
        (void)frame.span(unknown.value);
        (void)frame.span(unknown.load);
        (void)frame.span(unknown.held);
        (void)frame.span(kNodeVelocity[axis_.back()]);
        (void)frame.span(kNodeTieForce[axis_.back()]);
    }
    k_ = std::make_shared<fem::SparseMatrix>(
        fem::stiffness(frame, *element_, *weak_form_));
    mass_ = fem::lumped_mass(frame, *element_, density_);
    u_.assign(k_->size(), 0.0);
    force_.assign(k_->size(), 0.0);
    check_timestep_(ctx.runtime.units);
}

void ElasticSolid::check_timestep_(const units::UnitSystem& units) const {
    // The largest eigenvalue of M⁻¹ K is at least its largest diagonal entry,
    // so a step beyond this limit is certain to be unstable.
    double highest = 0;
    for (int r = 0; r < k_->size(); ++r)
        k_->for_row(r, [&](int c, double entry) {
            if (c == r)
                highest = std::max(highest, entry / mass_[r / axis_.size()]);
        });
    const double limit = 2 / std::sqrt(units.velocity_impulse(highest));
    if (dt_ >= limit)
        throw std::invalid_argument(
            "ElasticSolid: the timestep " + std::to_string(dt_)
            + " is unstable; it must stay below " + std::to_string(limit)
            + ". Use a shorter step or larger elements");
}

void ElasticSolid::launch(const LaunchContext& ctx) {
    if (ctx.at(ATV::md::Phase::initial_integrate)) {
        kick_(ctx);
        drift_(ctx.frame);
    } else if (ctx.at(ATV::md::Phase::force)) {
        compute_forces_(ctx.frame);
    } else if (ctx.at(ATV::md::Phase::final_integrate)) {
        kick_(ctx);
    }
}

void ElasticSolid::compute_forces_(Frame& frame) {
    const std::size_t width = axis_.size();
    for (std::size_t i = 0; i < width; ++i) {
        const auto value = frame.span(weak_form_->unknowns()[i].value);
        const auto load = frame.span(weak_form_->unknowns()[i].load);
        for (std::size_t n = 0; n < mass_.size(); ++n) {
            u_[n * width + i] = value[n];
            force_[n * width + i] = load[n];
        }
    }
    double energy = 0;
#pragma omp parallel for reduction(+ : energy) schedule(static)
    for (int r = 0; r < k_->size(); ++r) {
        double ku = 0;
        k_->for_row(r, [&](int c, double entry) { ku += entry * u_[c]; });
        energy += u_[r] * (0.5 * ku - force_[r]);
        force_[r] -= ku;
    }
    energy_ = energy;
    frame.meta.get(kEnergy) += energy;
}

void ElasticSolid::kick_(const LaunchContext& ctx) {
    const std::size_t width = axis_.size();
    const double impulse = ctx.runtime.units.velocity_impulse(0.5 * dt_);
    double twice = 0;
    for (std::size_t i = 0; i < width; ++i) {
        const auto velocity = ctx.frame.span(kNodeVelocity[axis_[i]]);
        const auto held = ctx.frame.span(weak_form_->unknowns()[i].held);
        // Read here and not in the force phase, where the ties may come later.
        const auto tied = ctx.frame.span(kNodeTieForce[axis_[i]]);
        for (std::size_t n = 0; n < mass_.size(); ++n) {
            if (held[n] != 0) {
                velocity[n] = 0;
                continue;
            }
            velocity[n] +=
                impulse * (force_[n * width + i] + tied[n]) / mass_[n];
            twice += mass_[n] * velocity[n] * velocity[n];
        }
    }
    kinetic_ = ctx.runtime.units.kinetic_energy(0.5 * twice);
}

void ElasticSolid::drift_(Frame& frame) const {
    for (std::size_t i = 0; i < axis_.size(); ++i) {
        const auto value = frame.span(weak_form_->unknowns()[i].value);
        const auto velocity = frame.span(kNodeVelocity[axis_[i]]);
        for (std::size_t n = 0; n < mass_.size(); ++n)
            value[n] += dt_ * velocity[n];
    }
}

} // namespace ATV::cpu
