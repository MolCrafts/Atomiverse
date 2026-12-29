#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/core/path/internal/pimd.h"
#include "atomiverse/cpu/path/internal/rpmd_contraction.h"
#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <exception>
#include <limits>
#include <numeric>
#include <utility>

namespace ATV::cpu::path
{
namespace
{
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
using Passes = std::vector<std::unique_ptr<internal::StaticForces>>;

/// Velocity Verlet of the ring: the free ring rotates exactly between kicks.
class RingIntegrator final : public Integrator, public TimestepProvider
{
  public:
    RingIntegrator(ReplicaSet& band, double omega, double dt, double scale, std::optional<internal::LocalPile> pile)
        : modes_(band, omega, dt, 0, scale, std::move(pile)), dt_(dt)
    {
    }
    [[nodiscard]] std::string name() const override { return "ring_polymer"; }
    [[nodiscard]] const TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] double timestep() const override { return dt_; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }
    void launch(const LaunchContext& ctx) override
    {
        if (ctx.at(ATV::md::Phase::initial_integrate))
        {
            modes_.pile_half_step();
            modes_.advance(dt_ / 2);
        }
        else
        {
            modes_.kick(dt_ / 2);
            modes_.pile_half_step();
        }
    }

  private:
    internal::RpmdModes modes_;
    double dt_;
};

/// Forces and energy of every bead, written to the bead Frames.
class RingForces final : public Potential
{
  public:
    RingForces(ReplicaSet& band, Passes& fast, Passes& slow) : band_(&band), fast_(&fast), slow_(&slow)
    {
        if (!slow.empty())
            contraction_.emplace(band, static_cast<int>(slow.size()));
        // Beads side by side pay off for the pair loops of a large ring.
        parallel_ = static_cast<size_t>(band.frame(0).nlocal()) * fast.size() >= 16384 &&
                    std::ranges::all_of(fast, [](const auto& pass) { return pass->has_neighbor_list(); });
    }
    [[nodiscard]] std::string name() const override { return "ring_polymer_forces"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::force, 0)};
    }
    void build(const BuildContext& /*ctx*/) override
    {
        sessions_.clear();
        for (size_t b = 0; b < fast_->size(); ++b)
            open(*(*fast_)[b], band_->frame(static_cast<int>(b)));
        if (!contraction_)
            return;
        auto& contraction = *contraction_;
        contraction.project();
        for (size_t a = 0; a < slow_->size(); ++a)
            open(*(*slow_)[a], contraction.copy(static_cast<int>(a)));
    }
    void launch(const LaunchContext& /*ctx*/) override
    {
        complete_ = false;
        evaluate_fast();
        if (contraction_)
            evaluate_slow(*contraction_);
        ++evaluations_;
        complete_ = true;
    }
    void destroy(const DestroyContext& /*ctx*/) override
    {
        // After a failure the sessions only release their components.
        if (complete_)
        {
            for (auto& session : sessions_)
                session->close();
        }
        sessions_.clear();
    }

  private:
    void open(internal::StaticForces& pass, const Frame& like)
    {
        sessions_.push_back(std::make_unique<internal::StaticForces::Session>(pass, like));
    }
    void evaluate_fast()
    {
        const int p = static_cast<int>(fast_->size());
        std::exception_ptr failure;
#if defined(_OPENMP) && !defined(ATV_HAS_MPI)
#pragma omp parallel for schedule(static) if (parallel_)
#endif
        for (int b = 0; b < p; ++b)
        {
            try
            {
                (*fast_)[b]->evaluate(band_->frame(b), evaluations_);
            }
            catch (...)
            {
#ifdef _OPENMP
#pragma omp critical(rpmd_error)
#endif
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
    }
    void evaluate_slow(internal::RpmdContraction& contraction)
    {
        contraction.project();
        double energy = 0;
        for (size_t a = 0; a < slow_->size(); ++a)
        {
            auto& copy = contraction.copy(static_cast<int>(a));
            (*slow_)[a]->evaluate(copy, evaluations_);
            energy += copy.meta.get(kEnergy);
        }
        contraction.expand(!fast_->empty());
        for (int b = 0; b < band_->size(); ++b)
        {
            auto& e = band_->frame(b).meta.get(kEnergy);
            e = (fast_->empty() ? 0 : e) + energy / slow_->size();
        }
    }

    ReplicaSet* band_;
    Passes *fast_, *slow_;
    std::optional<internal::RpmdContraction> contraction_;
    std::vector<std::unique_ptr<internal::StaticForces::Session>> sessions_;
    BigInt evaluations_ = 0;
    bool parallel_ = false, complete_ = false;
};
bool fixed_input(std::string_view block, const ColumnRef& col)
{
    return FrameInputSnapshot::state_input(block, col) &&
           !(block == "atoms" && (col.key == "image" || col.key == "x" || col.key == "y" || col.key == "z" ||
                                  col.key == "vx" || col.key == "vy" || col.key == "vz"));
}

void require_ring_state(const Frame& f, int n, bool trapped, units::Style style)
{
    if (units::has_frame_units(f))
        units::require_frame_units(f, style);
    for (bool wraps : f.box.periodic())
    {
        if (wraps && trapped)
            throw std::invalid_argument("Rpmd: use a nonperiodic Frame for traps");
    }
    const auto masses = f.span(kAtom_mass);
    for (int i = 0; i < n; ++i)
    {
        double m = masses[i];
        if (!(m > 0 && std::isfinite(m)))
            throw std::invalid_argument("Rpmd: supply positive finite masses");
    }
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        auto values = f.span(key);
        for (int i = 0; i < n; ++i)
        {
            if (!std::isfinite(values[i]))
                throw std::invalid_argument("Rpmd: nonfinite initial state");
        }
    }
}

constexpr auto kNeedImages = "Rpmd: ambiguous or winding ring requires explicit images";

void lift_triclinic(ReplicaSet& band, bool infer)
{
    const auto& box = band.frame(0).box;
    const int n = band.frame(0).nlocal();
    const double height = std::min({box.face_height(0), box.face_height(1), box.face_height(2)});
    std::array<Vec3, 7> shifts;
    if (infer)
    {
        for (int t = 1; t < 8; ++t)
        {
            shifts[t - 1] = box.to_cartesian(
                {static_cast<double>(t & 1), static_cast<double>((t >> 1) & 1), static_cast<double>(t >> 2)});
        }
    }
    auto unique_link = [&](const Vec3& delta) {
        Vec3 e = delta;
        box.min_image(e[0], e[1], e[2]);
        // Every nonzero translation spans at least one face height.
        constexpr double eps = 64 * std::numeric_limits<double>::epsilon();
        if (4 * e.norm_squared() < (1 - eps) * height * height)
            return e;

        // A tied image cannot differ by an all-even translation: its
        // midpoint would be a closer image. For each other parity t,
        // 2 MIC((e - Ht)/2) minimizes |e - H(t + 2k)| over integer k.
        // Factor the squared distance difference before summing axes.
        for (const auto& shift : shifts)
        {
            Vec3 c = (e - shift) * .5;
            box.min_image(c[0], c[1], c[2]);
            c = c * 2;
            const double scale = std::max({delta.norm(), shift.norm(), e.norm()});
            if ((c - e).dot(c + e) <= eps * scale * (c.norm() + e.norm()))
                throw std::invalid_argument(kNeedImages);
        }
        return e;
    };

    const auto& first = band.frame(0);
    const auto x0 = first.span(kAtom_x);
    const auto y0 = first.span(kAtom_y);
    const auto z0 = first.span(kAtom_z);
    for (int b = 0; b < band.size(); ++b)
    {
        auto& f = band.frame(b);
        auto images = f.span(kAtom_image);
        auto x = f.span(kAtom_x);
        auto y = f.span(kAtom_y);
        auto z = f.span(kAtom_z);
        const auto& prev = band.frame(b ? b - 1 : 0);
        const auto xp = prev.span(kAtom_x);
        const auto yp = prev.span(kAtom_y);
        const auto zp = prev.span(kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            Vec3 q{x[i], y[i], z[i]};
            if (!infer)
            {
                const auto* image = images.data() + 3 * static_cast<size_t>(i);
                q = q + box.to_cartesian({static_cast<double>(image[0]), static_cast<double>(image[1]),
                                          static_cast<double>(image[2])});
            }
            else if (b > 0)
            {
                const Vec3 previous{xp[i], yp[i], zp[i]};
                q = previous + unique_link(q - previous);
                if (b == band.size() - 1)
                {
                    const Vec3 closing = Vec3{x0[i], y0[i], z0[i]} - q;
                    const auto winding = box.to_fractional(closing - unique_link(closing));
                    for (int d = 0; d < 3; ++d)
                    {
                        if (std::round(winding[d]) != 0)
                            throw std::invalid_argument(kNeedImages);
                    }
                }
            }
            x[i] = q[0];
            y[i] = q[1];
            z[i] = q[2];
        }
        std::fill_n(images.data(), 3 * n, 0);
    }
}

// Use explicit images unless the initial beads omitted them.
void lift_ring(ReplicaSet& band, bool infer)
{
    if (!band.frame(0).box.is_orthorhombic())
    {
        lift_triclinic(band, infer);
        return;
    }
    const int p = band.size();
    const int n = band.frame(0).nlocal();
    const auto axes = band.frame(0).box.periodic();
    for (int b = 0; b < p; ++b)
    {
        auto& f = band.frame(b);
        auto image = f.span(kAtom_image);
        for (int d = 0; d < 3; ++d)
        {
            if (!axes[d])
                continue;
            auto q = f.span(position[d]);
            const double length = f.box.length(d);
            auto prev = band.frame(b ? b - 1 : 0).span(position[d]);
            auto first = band.frame(0).span(position[d]);
            for (int i = 0; i < n; ++i)
            {
                auto& offset = image[3 * i + d];
                if (infer)
                {
                    double delta = std::remainder(q[i] - prev[i], length);
                    if (std::abs(delta) == length / 2 ||
                        (b == p - 1 && std::abs(prev[i] + delta - first[i]) >= length / 2))
                    {
                        throw std::invalid_argument(kNeedImages);
                    }
                    q[i] = prev[i] + delta;
                }
                else
                {
                    q[i] += length * offset;
                }
                offset = 0;
            }
        }
    }
}

void wrap(Frame& f)
{
    const int n = f.nlocal();
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto* image = f.span(kAtom_image).data();
    std::fill_n(image, 3 * n, 0);
    for (int i = 0; i < n; ++i, image += 3)
    {
        double px = x[i];
        double py = y[i];
        double pz = z[i];
        f.box.wrap_into(px, py, pz, image);
        x[i] = px;
        y[i] = py;
        z[i] = pz;
    }
}
} // namespace
Rpmd::Rpmd(int beads, double temperature, double dt, double trap, units::UnitSystem system)
    : p_(beads), temperature_(temperature), dt_(dt), trap_(trap), units_(std::move(system))
{
    ATV::path::internal::validate_pimd(p_, temperature_, dt_, 1, trap_);
    if (p_ > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("Rpmd: too many beads");
}
void Rpmd::set_local_pile(double tau_centroid, std::uint64_t seed)
{
    if (owner_ || md_)
        throw std::logic_error("Rpmd: set local PILE before the first run");
    if (trap_ != 0)
        throw std::invalid_argument("Rpmd: use Pimd for local PILE in a trap");
    if (!(tau_centroid > 0) || !std::isfinite(tau_centroid))
        throw std::invalid_argument("Rpmd: tau_centroid must be finite and positive");
    pile_ = PileSettings{tau_centroid, seed};
}
Evaluate& Rpmd::slot(Passes& passes, int count, int index)
{
    if (owner_)
        throw std::logic_error("Rpmd: mount evaluators before the first run");
    if (trap_ != 0.0)
    {
        throw std::invalid_argument("Rpmd: a trapped ring moves by exact rotations. Construct it "
                                    "without a trap to use evaluators");
    }
    if (index < 0 || index >= count)
        throw std::out_of_range("Rpmd: invalid bead");
    if (passes.empty())
    {
        for (int i = 0; i < count; ++i)
            passes.push_back(std::make_unique<internal::StaticForces>());
    }
    return *passes[index];
}
Evaluate& Rpmd::evaluators(int bead) { return slot(fast_, p_, bead); }
Evaluate& Rpmd::slow_evaluators(int bead, int contracted_beads)
{
    internal::RpmdContraction::validate(p_, contracted_beads);
    if (!slow_.empty() && slow_.size() != static_cast<size_t>(contracted_beads))
        throw std::invalid_argument("Rpmd: use one contracted bead count for all slow evaluators");
    return slot(slow_, contracted_beads, bead);
}
void Rpmd::assemble(const units::UnitSystem& system, double omega, double scale)
{
    for (auto* passes : {&fast_, &slow_})
    {
        for (auto& pass : *passes)
            pass->set_units(system.name());
    }
    centroid_ = std::make_unique<Frame>(band_->frame(0));
    md_ = std::make_unique<md::MD>();
    md_->set_units(system.name());
    md_->enable_profiling(ProfileLevel::off);
    std::optional<internal::LocalPile> thermostat;
    if (pile_)
    {
        thermostat.emplace(p_, 3ULL * band_->frame(0).nlocal(), 1., p_ * system.thermal_energy(temperature_),
                           omega * omega, dt_, pile_->tau, pile_->seed);
    }
    md_->set_integrator(RingIntegrator{*band_, omega, dt_, scale, std::move(thermostat)});
    md_->set_evaluator(RingForces{*band_, fast_, slow_});
    md_->build();
}
void Rpmd::initialize(std::vector<Frame> frames, bool infer_images)
{
    if (owner_ || frames.size() != static_cast<size_t>(p_))
        throw std::invalid_argument("Rpmd: supply one initial Frame per bead before run");
    infer_images_ = infer_images;
    initial_ = std::move(frames);
}
const Frame& Rpmd::bead(int index) const
{
    if (!owner_ || index < 0 || index >= p_)
        throw std::out_of_range("Rpmd: invalid bead or run not started");
    return band_->frame(index);
}
void Rpmd::start_ring(const Frame& frame)
{
    const int n = frame.nlocal();
    const bool periodic = frame.box.periodic() != std::array<bool, 3>{};
    const auto reference = units::reduced_reference(frame);
    FrameInputSnapshot fixed;
    fixed.capture(frame, fixed_input);
    for (auto& f : initial_)
    {
        if (periodic && n > 1 && !f.restore_import_order(frame.span(kAtom_tag).data(), n))
            throw std::invalid_argument("Rpmd: match unique tags on all beads");
        if (fixed.changes(f, fixed_input) != InputChange::None)
            throw std::invalid_argument("Rpmd: match bead tags, masses, topology and box");
        require_ring_state(f, n, trap_ != 0, units_.style);
        if (units::reduced_reference(f) != reference)
            throw std::invalid_argument("Rpmd: match the centroid LJ reference on every bead");
    }
    std::vector<double> ids(p_);
    std::iota(ids.begin(), ids.end(), 0.);
    band_ = std::make_unique<ReplicaSet>(frame, IdentityReplication(std::move(ids)));
    if (!initial_.empty())
    {
        for (int b = 0; b < p_; ++b)
            band_->frame(b) = initial_[b];
    }
}
void Rpmd::collect_centroid(Frame& frame, double omega2, double scale, bool interacting)
{
    const int n = frame.nlocal();
    potential_ = spring_ = kinetic_ = 0;
    auto mass = frame.span(kAtom_mass);
    for (int d = 0; d < 3; ++d)
    {
        auto x = frame.span(position[d]);
        auto v = frame.span(velocity[d]);
        auto g = frame.span(force[d]);
        std::fill_n(x.data(), n, 0);
        std::fill_n(v.data(), n, 0);
        std::fill_n(g.data(), n, 0);
        for (int b = 0; b < p_; ++b)
        {
            auto& f = band_->frame(b);
            auto q = f.span(position[d]);
            auto u = f.span(velocity[d]);
            auto a = f.span(force[d]);
            auto prev = band_->frame((b + p_ - 1) % p_).span(position[d]);
            auto& energy = f.meta.get(kEnergy);
            if (!interacting && d == 0)
                energy = 0;
            for (int i = 0; i < n; ++i)
            {
                if (!interacting)
                {
                    a[i] = -trap_ * q[i];
                    energy += .5 * trap_ * q[i] * q[i];
                }
                double delta = q[i] - prev[i];
                spring_ += .5 * scale * mass[i] * omega2 * delta * delta;
                kinetic_ += .5 * scale * mass[i] * u[i] * u[i];
                x[i] += q[i] / p_;
                v[i] += u[i] / p_;
                g[i] += a[i] / p_;
            }
            if (d == 2)
                potential_ += energy;
        }
    }
}
void Rpmd::run(Frame& frame, BigInt steps)
{
    if (failed_)
        throw std::logic_error("Rpmd: an evaluation failed during the last run. Start a new ring");
    if (steps < 0 || steps > std::numeric_limits<BigInt>::max() - steps_)
        throw std::invalid_argument("Rpmd: invalid step count");
    if (owner_ && (owner_ != &frame || written_.changes(frame, FrameInputSnapshot::state_input) != InputChange::None))
        throw std::invalid_argument("Rpmd: continue on the same unchanged Frame");
    const auto reference = units::reduced_reference(frame);
    if (owner_ && units::reduced_reference(band_->frame(0)) != reference)
        throw std::invalid_argument("Rpmd: continue with unchanged LJ reference");
    const int n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("Rpmd: supply atoms");
    const bool periodic = frame.box.periodic() != std::array<bool, 3>{};
    require_ring_state(frame, n, trap_ != 0, units_.style);
    const bool interacting = !fast_.empty() || !slow_.empty();
    if (pile_ && !interacting)
        throw std::invalid_argument("Rpmd: local PILE requires set_evaluator or set_slow_evaluator");
    if (!owner_)
        start_ring(frame);
    // Only the force evaluator sees wrapped positions during propagation.
    // At run boundaries Frame images carry the exact lift, including long links.
    if (periodic)
        lift_ring(*band_, owner_ == nullptr && !initial_.empty() && infer_images_);
    const auto system = units::for_frame(units_, frame);
    const double scale = system.kinetic_energy.scale();
    const double omega2 = p_ * ATV::path::internal::pimd_spring(temperature_, p_, 1., system) / scale;
    if (interacting)
    {
        if (!md_)
            assemble(system, std::sqrt(omega2), scale);
        failed_ = true;
        md_->run(*centroid_, steps);
        failed_ = false;
    }
    else if (steps)
    {
        internal::RpmdModes(*band_, std::sqrt(omega2), dt_ * steps, trap_, scale).advance(0);
    }
    collect_centroid(frame, omega2, scale, interacting);
    if (!std::isfinite(total_energy()))
        throw std::runtime_error("Rpmd: nonfinite Hamiltonian");
    if (periodic)
    {
        for (int b = 0; b < p_; ++b)
            wrap(band_->frame(b));
        wrap(frame);
    }
    frame.meta.get(kEnergy) = potential_ / p_;
    steps_ += steps;
    owner_ = &frame;
    initial_.clear();
    written_.capture(frame, FrameInputSnapshot::state_input);
}
} // namespace ATV::cpu::path
