/// @file cpu/dynamics/rigid_nvt.cpp
/// @brief Rigid canonical dynamics (Kamberaj et al., JCP 122, 224114, 2005).
#include "atomiverse/cpu/dynamics/rigid_nvt.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cpu/frame/body_id.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::md
{
RigidNVT::RigidNVT(double temperature, double tau, double dt, int tchain, int titer, int order)
    : target_(temperature), tau_(tau), dt_(dt), length_(tchain), iterations_(titer), order_(order)
{
    if (!(temperature > 0 && tau > 0 && dt > 0) || !std::isfinite(temperature) || !std::isfinite(tau) ||
        !std::isfinite(dt))
        throw std::invalid_argument("RigidNVT requires finite positive temperature, tau and dt");
    if (tchain < 1 || titer < 1 || (order != 3 && order != 5))
        throw std::invalid_argument("RigidNVT requires positive tchain and titer and order 3 or 5");
    const double w = 1.0 / (order - 1 - std::cbrt(order - 1));
    stages_.fill(w * dt / titer);
    stages_[order / 2] = (1 - (order - 1) * w) * dt / titer;
}

std::vector<DefaultBinding> RigidNVT::default_bindings() const
{
    return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
            ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
}

void RigidNVT::prepare_(const Context& ctx, const Frame& frame) const
{
    if (ctx.mpi_size > 1 || ctx.md.respa)
        throw std::invalid_argument("RigidNVT requires one rank and a single timestep");
    if (!frame.has("atoms", "body_id") || frame.nlocal() == 0)
        throw std::invalid_argument("RigidNVT requires atoms.body_id. Supply a positive integer per atom");
    const auto physical = [](std::string_view block, const ColumnRef& col) {
        return block == "atoms" && (col.key == "body_id" || col.key == "tag" || col.key == "mass" || col.key == "x" ||
                                    col.key == "y" || col.key == "z" || col.key == "image");
    };
    if (source_ == &frame && prepared_.revision == frame.row_revision() &&
        inputs_.changes(frame, physical) == InputChange::None)
        return;
    source_ = nullptr;
    internal::require_masses(frame, 0, "RigidNVT");
    const int n = frame.nlocal();
    const auto ids = frame.span(kAtomBodyId);
    const auto tags = frame.span(kAtom_tag);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const ImageInt* images = frame.span(kAtom_image);
    std::unordered_set<TagInt> seen;
    seen.reserve(n);
    auto& members = prepared_.members;
    members.clear();
    members.reserve(n);
    for (int i = 0; i < n; ++i)
    {
        if (ids[i] <= 0)
            throw std::invalid_argument("RigidNVT requires positive atoms.body_id values");
        if (tags[i] < 0 || !seen.insert(tags[i]).second)
            throw std::invalid_argument("RigidNVT requires unique nonnegative atom tags");
        const Vec3 r = Vec3{x[i], y[i], z[i]} + cpu::internal::image_offset(frame.box, images, i);
        if (!std::isfinite(r.norm_squared()))
            throw std::invalid_argument("RigidNVT requires finite positions");
        members.push_back({tags[i], i, {}, r});
    }
    std::ranges::sort(members, [&](const Member& a, const Member& b) {
        return ids[a.row] == ids[b.row] ? a.tag < b.tag : ids[a.row] < ids[b.row];
    });
    principal_axes_(frame);
    prepared_.revision = frame.row_revision();
    inputs_.capture(frame, physical);
    source_ = &frame;
}

void RigidNVT::principal_axes_(const Frame& frame) const
{
    const auto ids = frame.span(kAtomBodyId);
    const auto mass = frame.span(kAtom_mass);
    const int n = frame.nlocal();
    auto& members = prepared_.members;
    prepared_.bodies.clear();
    prepared_.rotations = 0;
    xt::xtensor<double, 2> tensor = xt::zeros<double>({3, 3});
    for (int start = 0; start < n;)
    {
        Body body{};
        body.id = ids[members[start].row];
        body.begin = start;
        body.center = Vec3::zeros();
        while (start < n && ids[members[start].row] == body.id)
        {
            const auto& member = members[start++];
            body.mass += mass[member.row];
            body.center = body.center + member.arm * mass[member.row];
        }
        body.end = start;
        if (body.end - body.begin < 2 || !std::isfinite(body.mass))
            throw std::invalid_argument("RigidNVT needs at least two sites with finite total mass per body");
        body.center = body.center / body.mass;
        tensor.fill(0);
        for (int i = body.begin; i < body.end; ++i)
        {
            auto& r = members[i].arm;
            r = r - body.center;
            const double rr = r.norm_squared();
            for (int j = 0; j < 3; ++j)
            {
                for (int k = 0; k < 3; ++k)
                    tensor(j, k) += mass[members[i].row] * ((j == k ? rr : 0.0) - r[j] * r[k]);
            }
        }
        auto [moments, axes] = xt::linalg::eigh(tensor);
        if (!(moments(1) > 0) || !std::isfinite(moments(2)))
            throw std::invalid_argument("RigidNVT needs distinct sites with nonzero transverse inertia");
        for (int k = 0; k < 3; ++k)
        {
            body.axis[k] = {axes(0, k), axes(1, k), axes(2, k)};
            const double moment = moments(k) < 1.e-7 * moments(2) ? 0 : moments(k);
            body.inverse[k] = moment > 0 ? 1 / moment : 0;
            body.rank += moment > 0 ? 1 : 0;
            prepared_.rotations += moment >= 1.e-7 ? 1 : 0;
        }
        // For a line, I = J (1 - u u^T). The ordered split needs a definite
        // basis in the double eigenspace. Use the largest-pivot Jacobi frame:
        // the first turn in the two strongest components leaves one transverse
        // axis in that plane. The other is the projection of the remaining pole.
        if (body.rank == 2 && moments(2) - moments(1) <= 16 * std::numeric_limits<double>::epsilon() * moments(2))
        {
            int pole = 0;
            int dominant = 0;
            for (int k = 1; k < 3; ++k)
            {
                if (tensor(k, k) >= tensor(pole, pole))
                    pole = k;
                if (tensor(k, k) < tensor(dominant, dominant))
                    dominant = k;
            }
            Vec3 direction = Vec3::zeros();
            direction[pole] = 1;
            const auto& u = body.axis[0];
            const Vec3 transverse = direction.cross(u).normalized();
            // Moving the null moment to slot zero exchanges it with x.
            const int projected_axis = pole == 0 ? dominant : pole;
            body.axis[1] = projected_axis == 1 ? u.cross(transverse) : transverse;
        }
        body.axis[2] = body.axis[0].cross(body.axis[1]);
        for (int i = body.begin; i < body.end; ++i)
        {
            for (int k = 0; k < 3; ++k)
                members[i].local[k] = members[i].arm.dot(body.axis[k]);
        }
        prepared_.bodies.push_back(body);
    }
    if (prepared_.rotations == 0)
    {
        throw std::invalid_argument(
            "RigidNVT has no active rotational thermostat modes. Check masses and length units");
    }
}

int RigidNVT::n_constraints(const Context& ctx, const Frame& frame) const
{
    prepare_(ctx, frame);
    int count = 0;
    for (const auto& b : prepared_.bodies)
        count += b.constraints();
    return count;
}

void RigidNVT::count_constraints_by_type(const Context& ctx, const Frame& frame, std::vector<BigInt>& by_type) const
{
    prepare_(ctx, frame);
    const auto types = frame.span(kAtom_type);
    for (const auto& b : prepared_.bodies)
        tally_constraints(by_type, types[prepared_.members[b.begin].row], b.constraints());
}

void RigidNVT::refresh_geometry_(const BuildContext& ctx, std::span<unsigned char> translated)
{
    const int removed = n_constraints(ctx.runtime, ctx.frame);
    if (ctx.runtime.md.n_dof_global != ATV::md::degrees_of_freedom(ctx.frame.nlocal(), removed))
        throw std::invalid_argument("RigidNVT cannot be combined with additional constraints");
    // Continuations keep membership and masses. Both lists are ordered by body ID and tag.
    // Equal moments leave the transverse axes arbitrary, but the split drift depends on
    // their order. Keep the propagated frame when only the unwrapped centre moved.
    const ImageInt* images = std::as_const(ctx.frame).span(kAtom_image);
    for (std::size_t i = 0; i < translated.size(); ++i)
    {
        const auto& old = state_.bodies[i];
        auto& next = prepared_.bodies[i];
        // A wrapped coordinate and its lattice shift can cancel almost exactly.
        // Their rounding error enters every arm through the shared centre.
        Vec3 scale = Vec3::zeros();
        Vec3 error = Vec3::zeros();
        for (int j = old.begin; j < old.end; ++j)
        {
            const auto& member = prepared_.members[j];
            const Vec3 shift = cpu::internal::image_offset(ctx.frame.box, images, member.row);
            const Vec3 wrapped = next.center + member.arm - shift;
            const auto& arm = state_.members[j].arm;
            for (int k = 0; k < 3; ++k)
            {
                scale[k] = std::max({scale[k], std::abs(shift[k]), std::abs(wrapped[k]), std::abs(arm[k])});
                error[k] = std::max(error[k], std::abs(member.arm[k] - arm[k]));
            }
        }
        bool same = true;
        for (int k = 0; k < 3; ++k)
        {
            const double magnitude = std::max({scale[k], std::abs(old.center[k]), std::abs(next.center[k])});
            if (error[k] > 16 * std::numeric_limits<StorageReal>::epsilon() * magnitude)
                same = false;
        }
        if (!same)
            continue;
        translated[i] = 1;
        const Vec3 center = next.center;
        next = old;
        next.center = center;
        for (int j = old.begin; j < old.end; ++j)
        {
            prepared_.members[j].arm = state_.members[j].arm;
            prepared_.members[j].local = state_.members[j].local;
        }
    }
    state_ = std::move(prepared_);
    source_ = nullptr;
    partials_.resize((state_.bodies.size() + kBodiesPerBlock - 1) / kBodiesPerBlock);
}

void RigidNVT::build(const BuildContext& ctx)
{
    refresh_geometry_(ctx);
    for (auto& links : chains_)
        links.assign(length_, Link{0, -1 / (tau_ * tau_)});
    update_<Stage::project>(ctx);
}

void RigidNVT::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    const bool velocity = has_input_change(changes, InputChange::Velocity);
    if (has_input_change(changes, InputChange::Geometry | InputChange::Cell))
    {
        std::vector<unsigned char> translated(state_.bodies.size());
        refresh_geometry_(ctx, translated);
        if (!velocity)
        {
            if (std::ranges::find(translated, 0) != translated.end())
                update_<Stage::project>(ctx, translated);
            return;
        }
    }
    if (velocity)
        update_<Stage::project>(ctx);
}

// Hold the two physical kinetic energies fixed for this entire bath advance.
// Cancelling kBT from Q gives Q0/Q1 = modes, Qj/Q(j+1) = 1 thereafter.
void RigidNVT::chain_(std::vector<Link>& links, double twice_ke, double thermal, int modes) const
{
    const double frequency2 = 1 / (tau_ * tau_);
    links.front().acceleration = (twice_ke / (modes * thermal) - 1) * frequency2;
    for (int iter = 0; iter < iterations_; ++iter)
    {
        for (int stage = 0; stage < order_; ++stage)
        {
            const double s = stages_[stage];
            const auto kick = [&](int j) {
                const double u = 0.25 * s * links[j + 1].rate;
                const double v = u * u;
                const double sinhc = 1 + v * (1. / 6 + v * (1. / 120 + v * (1. / 5040 + v / 362880)));
                const double e = std::exp(-u);
                links[j].rate = e * (e * links[j].rate + 0.5 * s * links[j].acceleration * sinhc);
            };
            links.back().rate += 0.5 * s * links.back().acceleration;
            for (int j = length_ - 2; j >= 0; --j)
                kick(j);
            for (int j = 0; j < length_ - 1; ++j)
            {
                kick(j);
                links[j + 1].acceleration = (j == 0 ? modes : 1) * links[j].rate * links[j].rate - frequency2;
            }
            links.back().rate += 0.5 * s * links.back().acceleration;
        }
    }
}

// NO_SQUISH (Miller et al., JCP 116, 8649, 2002) in the space frame.
// H_k=(L.e_k)^2/(2 I_k) keeps laboratory L and e_k fixed. The quaternion
// half angle therefore gives a plane rotation of the other two columns by
// delta*(L.e_k)/I_k. This evolves R directly without a quaternion sign choice.
template <RigidNVT::Stage stage>
void RigidNVT::update_(const BuildContext& ctx, std::span<const unsigned char> keep_momenta)
{
    auto& frame = ctx.frame;
    if (state_.revision != frame.row_revision())
    {
        const auto& index = frame.meta.get(kTagIndex);
        for (auto& m : state_.members)
            m.row = index.at(m.tag);
        state_.revision = frame.row_revision();
    }
    const auto& units = ctx.runtime.units;
    const double impulse = units.velocity_impulse(0.5 * dt_);
    const double trans = std::exp(-0.5 * dt_ * chains_[0].front().rate);
    const double rot = std::exp(-0.5 * dt_ * chains_[1].front().rate);
    StorageReal* x = frame.span(kAtom_x);
    StorageReal* y = frame.span(kAtom_y);
    StorageReal* z = frame.span(kAtom_z);
    StorageReal* vx = frame.span(kAtom_vx);
    StorageReal* vy = frame.span(kAtom_vy);
    StorageReal* vz = frame.span(kAtom_vz);
    const AccReal* fx = frame.span(kAtom_fx);
    const AccReal* fy = frame.span(kAtom_fy);
    const AccReal* fz = frame.span(kAtom_fz);
    const StorageReal* mass = frame.span(kAtom_mass);
    const ImageInt* images = std::as_const(frame).span(kAtom_image);
    const int count = static_cast<int>(state_.bodies.size());
    const int team = device::team_for(count, 256);
    // Fixed blocks give the same summation order regardless of the team size.
    const int blocks = static_cast<int>(partials_.size());
#pragma omp parallel for if (team > 1) num_threads(team) schedule(static)
    for (int block = 0; block < blocks; ++block)
    {
        double kt = 0;
        double kr = 0;
        const int end = std::min(count, (block + 1) * kBodiesPerBlock);
        for (int i = block * kBodiesPerBlock; i < end; ++i)
        {
            auto& b = state_.bodies[i];
            Vec3 linear = Vec3::zeros();
            Vec3 angular = Vec3::zeros();
            for (int j = b.begin; j < b.end; ++j)
            {
                const auto& m = state_.members[j];
                const int r = m.row;
                Vec3 value;
                if constexpr (stage == Stage::project)
                {
                    value = Vec3{vx[r], vy[r], vz[r]} * mass[r];
                }
                else
                {
                    value = {fx[r], fy[r], fz[r]};
                }
                linear = linear + value;
                angular = angular + m.arm.cross(value);
            }
            auto& axes = b.axis;
            if constexpr (stage == Stage::project)
            {
                if (keep_momenta.empty() || !keep_momenta[i])
                {
                    b.velocity = linear / b.mass;
                    b.momentum = angular;
                }
            }
            else if constexpr (stage == Stage::initial)
            {
                b.velocity = (b.velocity + linear * (impulse / b.mass)) * trans;
                b.center = b.center + b.velocity * dt_;
                b.momentum = (b.momentum + angular * impulse) * rot;
                const auto turn = [&](int k, double delta) {
                    if (b.inverse[k] == 0)
                        return;
                    const double angle = delta * b.inverse[k] * b.momentum.dot(axes[k]);
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    auto& a = axes[(k + 1) % 3];
                    auto& d = axes[(k + 2) % 3];
                    const Vec3 next = a * c + d * s;
                    d = d * c - a * s;
                    a = next;
                };
                turn(2, 0.5 * dt_);
                turn(1, 0.5 * dt_);
                turn(0, dt_);
                turn(1, 0.5 * dt_);
                turn(2, 0.5 * dt_);
            }
            else
            {
                b.velocity = b.velocity * trans + linear * (impulse / b.mass);
                b.momentum = b.momentum * rot + angular * impulse;
            }
            b.omega = Vec3::zeros();
            for (int k = 0; k < 3; ++k)
                b.omega = b.omega + axes[k] * (b.inverse[k] * b.momentum.dot(axes[k]));
            kt += b.mass * b.velocity.norm_squared();
            kr += b.momentum.dot(b.omega);
            for (int j = b.begin; j < b.end; ++j)
            {
                auto& m = state_.members[j];
                const int r = m.row;
                if constexpr (stage == Stage::initial)
                {
                    m.arm = axes[0] * m.local[0] + axes[1] * m.local[1] + axes[2] * m.local[2];
                    const auto pos = b.center + m.arm - cpu::internal::image_offset(frame.box, images, r);
                    x[r] = pos[0];
                    y[r] = pos[1];
                    z[r] = pos[2];
                }
                const auto v = b.velocity + b.omega.cross(m.arm);
                vx[r] = v[0];
                vy[r] = v[1];
                vz[r] = v[2];
            }
        }
        partials_[block] = {kt, kr};
    }
    double kt = 0;
    double kr = 0;
    for (const auto& part : partials_)
    {
        kt += part[0];
        kr += part[1];
    }
    kt = units.kinetic_energy(kt);
    kr = units.kinetic_energy(kr);
    if constexpr (stage == Stage::initial)
    {
        const double thermal = units.thermal_energy(target_);
        chain_(chains_[0], kt, thermal, 3 * count);
        chain_(chains_[1], kr, thermal, state_.rotations);
    }
    else
    {
        kinetic_ = {0.5 * kt, 0.5 * kr};
        temperature_ = (kt + kr) / (ctx.runtime.md.n_dof_global * units.boltzmann_constant());
    }
}

void RigidNVT::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        update_<Stage::initial>({ctx.runtime, ctx.frame});
    }
    else if (ctx.at(ATV::md::Phase::final_integrate))
    {
        update_<Stage::final>({ctx.runtime, ctx.frame});
    }
}

std::vector<int> RigidNVT::body_ids() const
{
    std::vector<int> ids;
    ids.reserve(state_.bodies.size());
    for (const auto& b : state_.bodies)
        ids.push_back(b.id);
    return ids;
}

std::vector<std::array<double, 3>> RigidNVT::com_velocities() const
{
    std::vector<std::array<double, 3>> result;
    result.reserve(state_.bodies.size());
    for (const auto& b : state_.bodies)
        result.push_back({b.velocity[0], b.velocity[1], b.velocity[2]});
    return result;
}

std::vector<std::array<double, 3>> RigidNVT::angular_velocities() const
{
    std::vector<std::array<double, 3>> result;
    result.reserve(state_.bodies.size());
    for (const auto& b : state_.bodies)
        result.push_back({b.omega[0], b.omega[1], b.omega[2]});
    return result;
}
} // namespace ATV::cpu::md
