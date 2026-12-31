#include "atomiverse/cpu/multiscale/elastic_solid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"

namespace ATV::cpu
{

namespace
{

/// Axes of the entries of `kStress`: xx yy zz xy xz yz.
constexpr std::array<std::array<int, 2>, 6> kVoigt{{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}};

/// Every rank carries the whole solid; the first one counts its energy.
bool counts_here(const Context& runtime) { return !multi_rank_dd(runtime) || runtime.mpi_rank == 0; }

// Every site enters the energy, including those outside the projection.
// Reject invalid input before changing either side or rebuilding neighbors.
void check_projected_state(const Frame& frame)
{
    const auto check = [&frame](const auto& key, int count) {
        const auto field = frame.span(key);
        for (int i = 0; i < count; ++i)
        {
            if (!std::isfinite(field[i]))
                throw std::invalid_argument(std::string("ElasticSolid: nonfinite ") + key.block + "." + key.key);
        }
    };
    const int atoms = frame.nlocal();
    const int nodes = frame.block("nodes").rows();
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        check(key, atoms);
    for (int d = 0; d < 3; ++d)
    {
        check(kNodeVelocity[d], nodes);
        check(fem::Elasticity::kUnknowns[d].value, nodes);
        check(fem::Elasticity::kUnknowns[d].load, nodes);
    }
}

/// Direction of a displacement unknown.
int displacement_axis(const fem::Unknown& unknown)
{
    const auto& displacement = fem::Elasticity::kUnknowns;
    for (int d = 0; d < 3; ++d)
    {
        if (std::string_view(unknown.value.key) == displacement[d].value.key)
            return d;
    }
    throw std::invalid_argument(std::string("ElasticSolid: the weak form solves for '") + unknown.value.key +
                                "', which is not a displacement");
}

} // namespace

ElasticSolid::ElasticSolid(double density, SolidCoupling coupling) : density_(density), coupling_(coupling)
{
    if (!(density > 0) || !std::isfinite(density))
        throw std::invalid_argument("ElasticSolid needs a positive density");
    if (coupling != SolidCoupling::ExternalForces && coupling != SolidCoupling::MassProjection)
        throw std::invalid_argument("ElasticSolid: unknown coupling");
}

void ElasticSolid::set_element(std::shared_ptr<const fem::Element> element)
{
    if (!element)
        throw std::invalid_argument("ElasticSolid::set_element requires an element");
    if (projection_)
        throw std::logic_error("ElasticSolid: cannot replace the element of an active projection");
    element_ = std::move(element);
}

void ElasticSolid::set_weak_form(std::shared_ptr<const fem::WeakForm> weak_form)
{
    if (!weak_form)
        throw std::invalid_argument("ElasticSolid::set_weak_form requires a weak form");
    if (projection_)
        throw std::logic_error("ElasticSolid: cannot replace the weak form of an active projection");
    weak_form_ = std::move(weak_form);
}

std::vector<DefaultBinding> ElasticSolid::default_bindings() const
{
    using ATV::md::Phase;
    std::vector<DefaultBinding> bindings{
        ATV::make_binding(Phase::initial_integrate, 10), ATV::make_binding(Phase::force, -10),
        ATV::make_binding(Phase::final_integrate), ATV::make_binding(Phase::end_of_step, -30)};
    if (coupling_ == SolidCoupling::MassProjection)
    {
        bindings.push_back(ATV::make_binding(Phase::pre_force));
        bindings.push_back(ATV::make_binding(Phase::post_force));
    }
    return bindings;
}

void ElasticSolid::set_timestep(double timestep)
{
    if (!(timestep > 0) || !std::isfinite(timestep))
        throw std::invalid_argument("ElasticSolid: the timestep must be positive");
    if (projection_ && timestep != dt_)
        throw std::logic_error("ElasticSolid: cannot change the timestep of an active projection");
    dt_ = timestep;
}

void ElasticSolid::build(const BuildContext& ctx)
{
    if (projection_)
        throw std::logic_error("ElasticSolid: an active projection cannot be shared by multiple drivers");
    if (!element_ || !weak_form_)
        throw std::logic_error("ElasticSolid: call set_element and set_weak_form before run");
    if (!(dt_ > 0))
        throw std::logic_error("ElasticSolid: add an integrator that sets the timestep");
    if (ctx.runtime.md.respa)
        throw std::invalid_argument("ElasticSolid takes one step for all forces; run without rRESPA");
    if (coupling_ == SolidCoupling::MassProjection && !dynamic_cast<const fem::Elasticity*>(weak_form_.get()))
        throw std::invalid_argument("ElasticSolid: MassProjection needs three-dimensional Elasticity");
    const Frame& frame = ctx.frame;
    axis_.clear();
    for (const fem::Unknown& unknown : weak_form_->unknowns())
    {
        axis_.push_back(displacement_axis(unknown));
        // Resolved here so that a missing column fails before the first step.
        (void)frame.span(unknown.value);
        (void)frame.span(unknown.load);
        (void)frame.span(unknown.held);
        (void)frame.span(kNodeVelocity[axis_.back()]);
        (void)frame.span(kNodeTieForce[axis_.back()]);
    }
    k_ = std::make_shared<fem::SparseMatrix>(fem::stiffness(frame, *element_, *weak_form_));
    mass_ = fem::lumped_mass(frame, *element_, density_);
    u_.assign(k_->size(), 0.0);
    force_.assign(k_->size(), 0.0);
    check_timestep_(ctx.runtime.units);
    if (coupling_ == SolidCoupling::MassProjection)
    {
        check_projected_state(frame);
        projection_.emplace(frame, mass_);
        project_velocity_ = true;
    }
    remember_box_(frame.box);
}

void ElasticSolid::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (projection_)
    {
        check_projected_state(ctx.frame);
        if (has_input_change(changes, InputChange::Geometry))
            projection_->check_positions(ctx.frame);
        project_velocity_ |= has_input_change(changes, InputChange::Velocity);
    }
    // An edit from outside gives the box and the nodes as they shall be.
    remember_box_(ctx.frame.box);
}

void ElasticSolid::remember_box_(const Box& box)
{
    box_ = box;
    revision_ = box.revision();
}

void ElasticSolid::check_timestep_(const units::UnitSystem& units) const
{
    // The largest eigenvalue of M⁻¹ K is at least its largest diagonal entry,
    // so a step beyond this limit is certain to be unstable.
    double highest = 0;
    for (int r = 0; r < k_->size(); ++r)
    {
        k_->for_row(r, [&](int c, double entry) {
            if (c == r)
                highest = std::max(highest, entry / mass_[r / axis_.size()]);
        });
    }
    const double limit = 2 / std::sqrt(units.velocity_impulse(highest));
    if (dt_ >= limit)
    {
        throw std::invalid_argument("ElasticSolid: the timestep " + std::to_string(dt_) +
                                    " is unstable; it must stay below " + std::to_string(limit) +
                                    ". Use a shorter step or larger elements");
    }
}

void ElasticSolid::initialize_forces(const LaunchContext& ctx)
{
    if (!projection_)
        return;
    if (ctx.at(ATV::md::Phase::pre_force))
    {
        // Before the initial kinetic energy and stress are measured. Rebuilding
        // forces alone must not dissipate energy by projecting velocities again.
        if (project_velocity_)
        {
            projection_->project_velocities(ctx.frame);
            project_velocity_ = false;
        }
        double twice = 0;
        for (const int d : axis_)
        {
            const auto v = ctx.frame.span(kNodeVelocity[d]);
            const auto held = ctx.frame.span(fem::Elasticity::kUnknowns[d].held);
            for (std::size_t n = 0; n < mass_.size(); ++n)
            {
                if (held[n])
                    v[n] = 0;
                twice += mass_[n] * v[n] * v[n];
            }
        }
        kinetic_ = ctx.runtime.units.kinetic_energy(0.5 * twice);
    }
    else if (ctx.at(ATV::md::Phase::post_force))
    {
        projection_->project_forces(ctx.frame, force_);
    }
}

void ElasticSolid::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        kick_(ctx);
        // The integrator has moved the box already. Drifting in the box
        // half-way keeps the step symmetric in time, hence of second order.
        if (box_moved_(ctx.frame.box))
        {
            Box middle;
            middle.set_cell((box_.cell() + ctx.frame.box.cell()) * 0.5);
            carry_to_(middle, ctx.frame);
            drift_(ctx.frame);
            carry_to_(ctx.frame.box, ctx.frame);
        }
        else
        {
            drift_(ctx.frame);
        }
    }
    else if (projection_ && ctx.at(ATV::md::Phase::pre_force))
    {
        // Projected velocities preserve the mean gap only within an image.
        // Wrapping a coordinate is harmless unless the relative image changes.
        if (ctx.frame.box.periodic() != std::array{false, false, false})
            projection_->check_positions(ctx.frame);
    }
    else if (ctx.at(ATV::md::Phase::force))
    {
        if (box_moved_(ctx.frame.box))
            carry_to_(ctx.frame.box, ctx.frame);
        compute_forces_(ctx);
        if (ctx.runtime.exec.initializing_forces)
            add_momentum_flux_(ctx);
    }
    else if (projection_ && ctx.at(ATV::md::Phase::post_force))
    {
        // Both half-kicks will read these forces and apply the run's unit conversion.
        projection_->project_forces(ctx.frame, force_);
    }
    else if (ctx.at(ATV::md::Phase::final_integrate))
    {
        kick_(ctx);
        add_momentum_flux_(ctx);
    }
    else if (ctx.at(ATV::md::Phase::end_of_step) && box_moved_(ctx.frame.box))
    {
        carry_to_(ctx.frame.box, ctx.frame);
    }
}

bool ElasticSolid::box_moved_(const Box& box)
{
    if (box.revision() == revision_)
        return false;
    revision_ = box.revision();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (box.cell()(i, j) != box_.cell()(i, j))
                return true;
        }
    }
    return false;
}

void ElasticSolid::carry_to_(const Box& box, Frame& frame)
{
    // Positions and momenta change together as a canonical transformation, so
    // the energy changes by exactly the work of `kStress`.
    const Mat3 map = box.cell() * box_.inv_cell();
    const Mat3 back = (box_.cell() * box.inv_cell()).transpose();
    box_ = box;
    std::array<AccReal*, 3> x{};
    std::array<AccReal*, 3> u{};
    std::array<AccReal*, 3> v{};
    for (int d = 0; d < 3; ++d)
        x[d] = frame.span(fem::kNodePosition[d]).data();
    for (std::size_t i = 0; i < axis_.size(); ++i)
    {
        u[axis_[i]] = frame.span(weak_form_->unknowns()[i].value).data();
        v[axis_[i]] = frame.span(kNodeVelocity[axis_[i]]).data();
    }
    for (std::size_t n = 0; n < mass_.size(); ++n)
    {
        Vec3 at;
        Vec3 velocity;
        for (int d = 0; d < 3; ++d)
        {
            at[d] = x[d][n] + (u[d] ? u[d][n] : 0);
            velocity[d] = v[d] ? v[d][n] : 0;
        }
        at = map * at;
        velocity = back * velocity;
        for (int d = 0; d < 3; ++d)
        {
            if (u[d])
            {
                u[d][n] = at[d] - x[d][n];
                v[d][n] = velocity[d];
            }
            else
            {
                x[d][n] = at[d]; // rigid along d, so its rest position moves
            }
        }
    }
}

void ElasticSolid::add_momentum_flux_(const LaunchContext& ctx) const
{
    if (!stress_requested_ || !counts_here(ctx.runtime))
        return;
    std::array<const AccReal*, 3> v{};
    for (const int d : axis_)
        v[d] = ctx.frame.span(kNodeVelocity[d]).data();
    auto& stress = ctx.frame.meta.get(kStress);
    for (int k = 0; k < 6; ++k)
    {
        const auto [a, b] = kVoigt[k];
        if (!v[a] || !v[b])
            continue;
        double flux = 0;
        for (std::size_t n = 0; n < mass_.size(); ++n)
            flux += mass_[n] * v[a][n] * v[b][n];
        stress[k] += ctx.runtime.units.kinetic_energy(flux);
    }
}

void ElasticSolid::compute_forces_(const LaunchContext& ctx)
{
    Frame& frame = ctx.frame;
    const std::size_t width = axis_.size();
    double energy = 0;
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto value = frame.span(weak_form_->unknowns()[i].value);
        const auto load = frame.span(weak_form_->unknowns()[i].load);
        for (std::size_t n = 0; n < mass_.size(); ++n)
        {
            u_[n * width + i] = value[n];
            energy -= load[n] * value[n];
        }
    }
#pragma omp parallel for reduction(+ : energy) schedule(static)
    for (int r = 0; r < k_->size(); ++r)
    {
        double ku = 0;
        k_->for_row(r, [&](int c, double entry) { ku += entry * u_[c]; });
        energy += 0.5 * u_[r] * ku;
        force_[r] = -ku;
    }
    energy_ = energy;
    stress_requested_ = ctx.stress_requested;
    if (!counts_here(ctx.runtime))
        return;
    frame.meta.get(kEnergy) += energy;
    if (!stress_requested_)
        return;
    Mat3 virial; // Σ x ⊗ f
    for (std::size_t j = 0; j < width; ++j)
    {
        for (int d = 0; d < 3; ++d)
        {
            const auto x = frame.span(fem::kNodePosition[d]);
            const auto moved = std::ranges::find(axis_, d);
            const std::size_t i = moved - axis_.begin();
            for (std::size_t n = 0; n < mass_.size(); ++n)
            {
                const double at = x[n] + (i < width ? u_[n * width + i] : 0);
                virial(d, axis_[j]) += at * force_[n * width + j];
            }
        }
    }
    for (int k = 0; k < 6; ++k)
    {
        const auto [a, b] = kVoigt[k];
        frame.meta.get(kStress)[k] += 0.5 * (virial(a, b) + virial(b, a));
    }
}

void ElasticSolid::kick_(const LaunchContext& ctx)
{
    const std::size_t width = axis_.size();
    const double impulse = ctx.runtime.units.velocity_impulse(0.5 * dt_);
    double twice = 0;
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto velocity = ctx.frame.span(kNodeVelocity[axis_[i]]);
        const auto held = ctx.frame.span(weak_form_->unknowns()[i].held);
        // Read here, since the ties come after the solid in the force phase
        // and the loads may change between two runs.
        const auto load = ctx.frame.span(weak_form_->unknowns()[i].load);
        const auto tied = ctx.frame.span(kNodeTieForce[axis_[i]]);
        for (std::size_t n = 0; n < mass_.size(); ++n)
        {
            if (held[n] != 0)
            {
                velocity[n] = 0;
                continue;
            }
            velocity[n] += impulse * (force_[n * width + i] + load[n] + tied[n]) / mass_[n];
            twice += mass_[n] * velocity[n] * velocity[n];
        }
    }
    kinetic_ = ctx.runtime.units.kinetic_energy(0.5 * twice);
}

void ElasticSolid::drift_(Frame& frame) const
{
    for (std::size_t i = 0; i < axis_.size(); ++i)
    {
        const auto value = frame.span(weak_form_->unknowns()[i].value);
        const auto velocity = frame.span(kNodeVelocity[axis_[i]]);
        for (std::size_t n = 0; n < mass_.size(); ++n)
            value[n] += dt_ * velocity[n];
    }
}

} // namespace ATV::cpu
