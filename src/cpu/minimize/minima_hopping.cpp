#include "atomiverse/cpu/minimize/minima_hopping.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/minimize/internal/escape_minimum.h"
#include "atomiverse/cpu/minimize/minimize.h"

#include <algorithm>
#include <utility>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::minimizer
{
Verdict internal::EscapeMinimum::verdict(const LoopState& state)
{
    const double e = state.frame.meta.get(kEnergy);
    if (!std::isfinite(e))
        throw std::runtime_error("Nonfinite MD escape energy");
    if (e > previous)
    {
        rising = true;
        if (descending && --remaining == 0)
            return Verdict::Stop;
        descending = false;
    }
    else
    {
        if (e < previous && rising)
            descending = true;
        if (descending && remaining == 1)
        {
            auto out = valley.begin();
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                out = std::copy_n(state.frame.span(key).data(), state.frame.nlocal(), out);
        }
    }
    previous = e;
    return Verdict::Continue;
}

internal::HoppingPolicy::Minimum::Minimum(const Frame& f) : energy(f.meta.get(kEnergy))
{
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    positions.reserve(f.nlocal());
    for (int i = 0; i < f.nlocal(); ++i)
        positions.emplace_back(x[i] - x[0], y[i] - y[0], z[i] - z[0]);
}

bool internal::HoppingPolicy::Minimum::matches(const Minimum& other, double tol) const
{
    // Choose both anchor tags on the reference only, so symmetry ties
    // cannot select different axes on the trial. Rows are frozen throughout.
    size_t a = 0;
    size_t b = 0;
    for (size_t i = 1; i < positions.size(); ++i)
    {
        if (positions[i].norm_squared() > positions[a].norm_squared())
            a = i;
    }
    if (positions[a].norm() <= tol)
    {
        return std::ranges::all_of(other.positions, [tol](const auto& p) { return p.norm() <= tol; });
    }
    if (other.positions[a].norm() == 0)
        return false;
    auto x = positions[a].normalized();
    auto u = other.positions[a].normalized();
    for (size_t i = 1; i < positions.size(); ++i)
    {
        if (x.cross(positions[i]).norm_squared() > x.cross(positions[b]).norm_squared())
            b = i;
    }
    auto z = x.cross(positions[b]);
    auto w = u.cross(other.positions[b]);
    const bool linear = z.norm() <= tol;
    if (!linear)
    {
        if (w.norm() == 0)
            return false;
        z = z.normalized();
        w = w.normalized();
    }
    auto y = z.cross(x);
    auto v = w.cross(u);
    for (size_t i = 1; i < positions.size(); ++i)
    {
        const auto& p = positions[i];
        const auto& q = other.positions[i];
        auto mapped = x * q.dot(u);
        if (!linear)
        {
            mapped = mapped + y * q.dot(v) + z * q.dot(w);
        }
        else if (q.cross(u).norm() > tol)
        {
            return false;
        }
        if ((p - mapped).norm() > tol)
            return false;
    }
    return true;
}

void internal::HoppingPolicy::on_start(const LoopState& s)
{
    history.clear();
    attempts = accepted = 0;
    k = initial_k;
    d = initial_d;
    result = "initial";
    trial = NAN;
    current = best = s.frame.meta.get(kEnergy);
    if (!converged || !std::isfinite(current))
        throw std::runtime_error("MinimaHopping requires a converged finite initial minimum");
    history.emplace_back(s.frame);
}

Outcome internal::HoppingPolicy::after_stages(const LoopState& s)
{
    ++attempts;
    improved = false;
    trial = escaped ? s.frame.meta.get(kEnergy) : NAN;
    if (!escaped || !converged || !std::isfinite(trial))
    {
        result = escaped ? "quench_failed" : "md_exhausted";
        return Outcome::Rollback;
    }
    Minimum candidate(s.frame);
    for (auto it = history.rbegin(); it != history.rend(); ++it)
    {
        if (std::abs(trial - it->energy) > etol || !it->matches(candidate, xtol))
            continue;
        bool same = it == history.rbegin();
        k *= same ? beta1 : beta2;
        result = same ? "returned" : "revisited";
        return Outcome::Rollback;
    }
    k *= beta3;
    if (trial - current >= d)
    {
        d *= alpha2;
        result = "rejected";
        return Outcome::Rollback;
    }
    history.push_back(std::move(candidate));
    ++accepted;
    current = trial;
    improved = current < best;
    best = std::min(best, current);
    d *= alpha1;
    result = "accepted";
    return Outcome::Commit;
}

MinimaHopping::MinimaHopping(Minimize& local, double timestep, double escape_energy, double threshold, BigInt mdmin,
                             BigInt max_md_steps, BigInt max_iter, std::uint64_t seed, double beta1, double beta2,
                             double beta3, double alpha1, double alpha2, double energy_tol, double distance_tol)
    : local_(local), dt_(timestep), count_(mdmin), steps_(max_md_steps), iterations_(max_iter), seed_(seed),
      policy_(install_outcome_(internal::HoppingPolicy{escape_energy, threshold, beta1, beta2, beta3, alpha1, alpha2,
                                                       energy_tol, distance_tol}))
{
    for (double p : {timestep, escape_energy, threshold, beta1, beta2, beta3, alpha1, alpha2, energy_tol, distance_tol})
    {
        if (!std::isfinite(p) || p <= 0)
            throw std::invalid_argument("MinimaHopping requires finite positive parameters");
    }
    if (mdmin <= 0 || max_md_steps <= 0 || max_iter <= 0 || beta1 <= 1 || beta2 <= 1 || beta3 >= 1 || alpha1 >= 1 ||
        alpha2 <= 1)
        throw std::invalid_argument("Invalid MinimaHopping budgets or adaptation factors");
}

void MinimaHopping::validate_components() const
{
    bool source = false;
    for (auto* c : local_.plan().components())
    {
        if (dynamic_cast<Optimizer*>(c))
        {
            if (c->requires_system_stress())
                throw std::invalid_argument("MinimaHopping requires fixed-cell optimization");
        }
        else if (dynamic_cast<Potential*>(c) && c->trial_invariant() && c->provides_energy() && c->provides_force())
        {
            source = true;
        }
        else if (!c->neighbor_provider() && !dynamic_cast<Criterion*>(c) && !dynamic_cast<ZeroEnergy*>(c) &&
                 !dynamic_cast<ZeroForces*>(c) && !dynamic_cast<ZeroStress*>(c) && !dynamic_cast<md::mpi::Reduce*>(c))
        {
            throw std::invalid_argument("Unsupported MinimaHopping component: " + c->name());
        }
    }
    if (!source)
    {
        throw std::invalid_argument("MinimaHopping requires a trial-invariant "
                                    "classical energy and force source");
    }
}

namespace
{
void require_single_rank()
{
#ifdef ATV_HAS_MPI
    int initialized = 0;
    int ranks = 1;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1)
        throw std::invalid_argument("MinimaHopping requires a single rank");
#endif
}

double total_mass(const Frame& frame)
{
    const auto masses = frame.span(kAtom_mass);
    double total = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (!(masses[i] > 0 && std::isfinite(masses[i])))
            throw std::invalid_argument("Expected finite positive masses");
        total += masses[i];
    }
    if (!std::isfinite(total))
        throw std::invalid_argument("Expected finite total mass");
    return total;
}

void require_matching_velocities(const Frame& frame, const Frame& direction)
{
    const int n = frame.nlocal();
    const auto tags = frame.span(kAtom_tag);
    const auto masses = frame.span(kAtom_mass);
    const auto direction_tags = direction.span(kAtom_tag);
    const auto direction_masses = direction.span(kAtom_mass);
    const auto velocities = {direction.span(kAtom_vx), direction.span(kAtom_vy), direction.span(kAtom_vz)};
    bool relative = false;
    for (int i = 0; i < n; ++i)
    {
        if (direction_tags[i] != tags[i] || direction_masses[i] != masses[i])
            throw std::invalid_argument("Velocity Frame tags and masses must match");
        for (const auto& v : velocities)
        {
            if (!std::isfinite(v[i]))
                throw std::invalid_argument("Expected finite velocities");
            relative |= v[i] != v[0];
        }
    }
    if (!relative)
        throw std::invalid_argument("Expected nonzero relative velocity");
}

// Open axes need positive lengths for halo setup. Size the bin grid
// from coordinate spans without translating atoms or creating images.
// CellList clamps outlying rows to edge bins and checks raw distances.
void enclose(Frame& frame, double padding)
{
    auto extent = [&](auto key) {
        const auto* q = frame.span(key).data();
        const auto [lo, hi] = std::minmax_element(q, q + frame.nlocal());
        return *hi - *lo + 2 * padding;
    };
    frame.box = Box(Mat3::diagonal(extent(kAtom_x), extent(kAtom_y), extent(kAtom_z)), {false, false, false});
}

// Velocities without net momentum: those of direction, or drawn at a common
// temperature. kinetic is their total energy in run units.
template <class Draw>
void launch_velocities(Frame& trial, const Frame* direction, double mass, double kinetic,
                       const units::UnitSystem& system, Draw draw)
{
    const int n = trial.nlocal();
    const auto masses = std::as_const(trial).span(kAtom_mass);
    double sum = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        auto v = trial.span(key);
        const auto* velocity = direction ? direction->span(key).data() : nullptr;
        double momentum = 0;
        for (int i = 0; i < n; ++i)
        {
            v[i] = velocity ? velocity[i] : draw() / std::sqrt(masses[i]);
            momentum += masses[i] * v[i];
        }
        for (int i = 0; i < n; ++i)
        {
            v[i] -= momentum / mass;
            sum += masses[i] * v[i] * v[i];
        }
    }
    if (!(sum > 0 && std::isfinite(sum)))
        throw std::invalid_argument("Expected finite nonzero relative motion");
    double scale = std::sqrt(2 * kinetic / system.kinetic_energy(sum));
    if (!std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Expected a finite nonzero relative velocity");
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        auto v = trial.span(key);
        for (int i = 0; i < n; ++i)
            v[i] *= scale;
    }
}
} // namespace

BigInt MinimaHopping::escape(Frame& trial, const Context& context, Criterion& stop)
{
    const auto& force = local_.plan().slots[ATV::slot_of(ATV::minimizer::Phase::force)];
    md::MD dynamics;
    dynamics.set_units(context.units.name());
    dynamics.set_integrator(md::VelocityVerlet{dt_});
    for (auto* c : local_.plan().components())
    {
        if (c->neighbor_provider())
            dynamics.set_neighbor_ref(*c);
    }
    for (const auto& op : force.ops)
    {
        if (auto* potential = dynamic_cast<Potential*>(op.component))
            dynamics.set_evaluator_ref(*potential);
    }
    dynamics.add_criterion_ref(stop);
    dynamics.build();
    return dynamics.run(trial, steps_);
}

BigInt MinimaHopping::run(Frame& frame, BigInt attempts, std::span<const Frame> directions)
{
    require_single_rank();
    if (attempts < 0 || (!directions.empty() && directions.size() != static_cast<size_t>(attempts)))
        throw std::invalid_argument("Expected one velocity Frame per attempt");
    int n = frame.nlocal();
    if (n < 2 || frame.has("atoms", "fixed") ||
        (frame.box.volume() > 0 && std::ranges::any_of(frame.box.periodic(), [](bool p) { return p; })))
    {
        throw std::invalid_argument("MinimaHopping requires at least two "
                                    "unconstrained nonperiodic atoms");
    }
    local_.build();
    validate_components();
    Context context{};
    context.units = units::for_frame(local_.units(), frame);
    std::mt19937_64 rng(seed_);
    std::normal_distribution<double> gaussian;
    const double mass = total_mass(frame);
    for (const auto& direction : directions)
    {
        if (units::has_frame_units(direction))
            units::require_frame_units(direction, context.units.style);
        if (direction.nlocal() != n ||
            units::for_frame(local_.units(), direction).reference() != context.units.reference())
            throw std::invalid_argument("Incompatible velocity Frame");
        require_matching_velocities(frame, direction);
    }
    Frame initial(frame);
    if (initial.box.volume() == 0)
    {
        for (auto* component : local_.plan().components())
        {
            if (auto* neighbors = component->neighbor_provider())
            {
                enclose(initial, neighbors->supported_cutoff());
                break;
            }
        }
    }
    local_.run(initial, iterations_);
    policy_.converged = local_.converged();
    last_steps_ = 0;
    start_outcome_(initial, context);
    internal::BasinSnapshots snapshots{std::move(initial)};
    for (BigInt step = 0; step < attempts; ++step)
    {
        Frame trial(snapshots.current);
        launch_velocities(trial, directions.empty() ? nullptr : &directions[step], mass, policy_.k, context.units,
                          [&] { return gaussian(rng); });
        internal::EscapeMinimum stop(count_, trial);
        last_steps_ = escape(trial, context, stop);
        policy_.escaped = stop.remaining == 0;
        if (policy_.escaped)
        {
            // Minimize disables neighbor sorting. Check this invariant before
            // copying the saved rows or comparing with tag-aligned history.
            if (trial.nlocal() != n || !std::equal(std::as_const(frame).span(kAtom_tag).data(),
                                                   std::as_const(frame).span(kAtom_tag).data() + n,
                                                   std::as_const(trial).span(kAtom_tag).data()))
                throw std::runtime_error("Escape changed atom tag order");
            auto src = stop.valley.begin();
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                std::copy_n(src, n, trial.span(key).data());
                src += n;
            }
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                std::fill_n(trial.span(key).data(), n, 0);
            local_.run(trial, iterations_);
            policy_.converged = local_.converged();
        }
        if (decide_outcome_(trial, step, context) == Outcome::Commit)
            snapshots.promote(std::move(trial), policy_.improved);
    }
    snapshots.best.box = frame.box;
    frame = std::move(snapshots.best);
    return accepted();
}
} // namespace ATV::cpu::minimizer
