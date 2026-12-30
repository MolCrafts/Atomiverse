#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/montecarlo/internal/gibbs_volume.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/units/frame.h"

#include <cmath>
#include <limits>
#include <unordered_set>

namespace ATV::cpu::mc
{
namespace
{
class TransferMove final : public Mover
{
  public:
    TransferMove(Frame& second, Gibbs::Trial& move) : second_(second), move_(move) {}

    [[nodiscard]] std::string name() const override { return "gibbs_transfer"; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }

    void launch(const LaunchContext& ctx) override
    {
        auto& rng = *ctx.runtime.mc.rng;
        auto& proposal = *ctx.runtime.mc.proposal;
        std::uniform_real_distribution<double> unit;
        move_.donor = unit(rng) < 0.5 ? 0 : 1;
        auto& from = move_.donor == 0 ? ctx.frame : second_;
        auto& to = move_.donor == 0 ? second_ : ctx.frame;
        if (!from.nlocal())
        {
            proposal.begin(Transaction::Verb::None, from);
            return;
        }

        // Panagiotopoulos, Mol. Phys. 61, 813 (1987). For this same particle
        // q_forward = 1/(2 Na Vb) and q_reverse = 1/(2 (Nb+1) Va).
        const int tail = from.nlocal() - 1;
        const int slot = to.nlocal();
        proposal.begin(Transaction::Verb::Insert, to);
        proposal.set_log_proposal_ratio(std::log(from.nlocal()) - std::log(slot + 1) +
                                        (std::log(to.box.volume()) - std::log(from.box.volume())));
        const int victim = std::uniform_int_distribution<int>(0, tail)(rng);
        const auto point = to.box.to_cartesian({unit(rng), unit(rng), unit(rng)});
        to.copy_row_from(from, slot, victim);
        move_.tag = to.span(kAtom_tag)[slot];
        move_.position = {point[0], point[1], point[2]};
        to.span(kAtom_x)[slot] = static_cast<StorageReal>(point[0]);
        to.span(kAtom_y)[slot] = static_cast<StorageReal>(point[1]);
        to.span(kAtom_z)[slot] = static_cast<StorageReal>(point[2]);
        if (!to.block("atoms").unset("image"))
        {
            auto image = to.span(kAtom_image);
            for (int d = 0; d < 3; ++d)
                image(slot, d) = 0;
        }
        if (victim != tail)
            from.copy_row(victim, tail);
        from.set_nlocal(tail);
        to.set_nlocal(slot + 1);
    }

  private:
    Frame& second_;
    Gibbs::Trial& move_;
};

class JointPolicy final : public OutcomePolicy
{
  public:
    JointPolicy(double temperature, Gibbs::Trial& move) : temperature_(temperature), move_(move) {}

    [[nodiscard]] const char* name() const override { return "gibbs_metropolis"; }

    void on_start(const LoopState& s) override
    {
        const double thermal = s.runtime.units.thermal_energy(temperature_);
        if (!std::isfinite(thermal) || thermal <= 0 || !std::isfinite(1 / thermal))
            throw std::invalid_argument("Gibbs requires finite positive thermal energy and inverse");
        beta_ = 1 / thermal;
    }

    Outcome after_stages(const LoopState& s) override
    {
        const auto& proposal = *s.runtime.mc.proposal;
        if (proposal.verb() == Transaction::Verb::None)
            return Outcome::Rollback;
        if (!move_.delta_energy)
            throw std::logic_error("Gibbs trial requires the joint energy change");
        const double ratio = proposal.require_log_proposal_ratio() - beta_ * *move_.delta_energy;
        move_.log_ratio = ratio;
        if (ratio >= 0 || std::log(std::uniform_real_distribution<double>{}(*s.runtime.mc.rng)) < ratio)
            return Outcome::Commit;
        return Outcome::Rollback;
    }

  private:
    double temperature_;
    Gibbs::Trial& move_;
    double beta_{};
};

void index_owners(Frame& frame)
{
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
}
} // namespace

Gibbs::Gibbs(double temperature, std::uint64_t seed, std::optional<VolumeExchange> volume)
    : MC(seed, EmptyPlan{}), volume_(volume)
{
    if (!std::isfinite(temperature) || temperature <= 0)
        throw std::invalid_argument("Gibbs requires a finite positive temperature");
    if (!volume_)
    {
        on(sampling::Phase::propose).add(TransferMove{state_[1], move_});
    }
    else
    {
        const double p = volume_->probability;
        if (!(p > 0 && p <= 1))
            throw std::invalid_argument("Gibbs requires volume_probability in (0, 1]");
        internal::GibbsVolumeMove exchange{state_[1], move_.delta_volume, volume_->dv_max};
        if (p == 1)
        {
            on(sampling::Phase::propose).add(std::move(exchange));
        }
        else
        {
            on(sampling::Phase::propose)
                .add(MoveSelector{}.add(std::move(exchange), p).add(TransferMove{state_[1], move_}, 1 - p));
        }
    }
    set_outcome(JointPolicy{temperature, move_});
}

Evaluate& Gibbs::configurable(int box)
{
    if (box < 0 || box > 1)
        throw std::invalid_argument("Gibbs box index must be 0 or 1");
    if (is_built())
        throw std::logic_error("Gibbs registration is frozen after the first run");
    return plans_[box];
}

void Gibbs::set_units(std::string_view style)
{
    for (int box = 0; box < 2; ++box)
        configurable(box).set_units(style);
    MC::set_units(style);
}

std::int64_t Gibbs::validate(const Frame& a, const Frame& b) const
{
    if (units::reduced_reference(a) != units::reduced_reference(b))
        throw std::invalid_argument("Gibbs requires matching reduced references");
    for (const auto* key : {"vx", "vy", "vz", "charge", "image"})
    {
        if (a.block("atoms").unset(key) != b.block("atoms").unset(key))
            throw std::invalid_argument(std::string("Gibbs requires matching atom fields: ") + key);
    }
    const auto& left = a.block("atoms").columns();
    const auto& right = b.block("atoms").columns();
    if (left.size() != right.size() ||
        !std::equal(left.begin(), left.end(), right.begin(), [](const auto& x, const auto& y) {
            return x.first == y.first && (x.second.flags() & kColMigrate) && (y.second.flags() & kColMigrate) &&
                   x.second.dtype() == y.second.dtype() && x.second.cols() == y.second.cols();
        }))
        throw std::invalid_argument("Gibbs requires matching migrating atom columns");

    std::unordered_set<TagInt> seen;
    seen.reserve(static_cast<std::size_t>(a.nlocal()) + b.nlocal());
    std::int64_t next = std::max(a.meta.get(kNextTag), b.meta.get(kNextTag));
    const Frame* frames[]{&a, &b};
    for (int box = 0; box < 2; ++box)
    {
        const auto& frame = *frames[box];
        if (units::has_frame_units(frame))
            units::require_frame_units(frame, plans_[box].units().style);
        if (frame.has_bonded() || frame.blocks.size() != 1)
            throw std::invalid_argument("Gibbs requires unbonded atoms without extra blocks");
        const auto volume = frame.box.volume();
        if (!std::isfinite(volume) || volume <= 0 || frame.box.periodic() != std::array{true, true, true})
            throw std::invalid_argument("Gibbs requires fully periodic cells with positive finite volume");
        if (frame.block("atoms").unset("tag") || frame.block("atoms").unset("mass"))
            throw std::invalid_argument("Gibbs requires explicit atoms.tag and atoms.mass");
        const auto tags = frame.span(kAtom_tag);
        const auto masses = frame.span(kAtom_mass);
        for (int row = 0; row < frame.nlocal(); ++row)
        {
            if (!seen.insert(tags[row]).second || tags[row] == std::numeric_limits<TagInt>::max())
                throw std::invalid_argument("Gibbs requires globally unique tags with room for the next tag");
            next = std::max(next, static_cast<std::int64_t>(tags[row]) + 1);
            if (!std::isfinite(masses[row]) || masses[row] <= 0)
                throw std::invalid_argument("Gibbs requires finite positive atom masses");
        }
        if (!has_list_[box])
            throw std::invalid_argument("Gibbs requires set_neighbor for both boxes");
    }
    if (volume_ && !std::isfinite(a.box.volume() + b.box.volume()))
        throw std::invalid_argument("Gibbs requires finite total volume");
    return next;
}

void Gibbs::validate_components() const
{
    require_mover();
    for (const auto& plan : plans_)
    {
        if (!plan.is_built())
            throw std::logic_error("Gibbs requires both evaluation plans");
    }
}

void Gibbs::BoxPlan::score(Frame& frame, bool fixed_population, bool needs_tag_index)
{
    if (!live_)
    {
        frame.set_nghost(0);
        if (needs_tag_index)
            index_owners(frame);
        if (!fixed_population)
        {
            run(frame);
            return;
        }
        begin_run_(frame);
    }
    // Evaluate checks the skin against both particle and cell displacements
    // on every pass, refreshing the images when the list is still valid.
    step_once(0);
}

void Gibbs::BoxPlan::on_rollback()
{
    // The snapshot restores the old ghost rows. If the trial rebuilt the
    // halo, its send lists and neighbor indices refer to different rows.
    if (live_ && backend_->context().md.reneighbor)
        backend_->context().md.reneighbor_requested = true;
}

void Gibbs::score()
{
    for (int box = 0; box < 2; ++box)
    {
        auto& frame = state_[box];
        plans_[box].score(frame, volume_ && volume_->probability == 1, needs_tag_index_[box]);
        if (!std::isfinite(frame.meta.get(kEnergy)))
            throw std::runtime_error("Gibbs evaluator returned nonfinite energy");
    }
}

void Gibbs::prepare_sampling_(Runtime& runtime, Frame& frame)
{
    score();
    start_outcome_(frame, runtime.context());
}

bool Gibbs::advance_step_(Runtime& runtime, Frame& frame, BigInt step)
{
    // Evaluate can release tag indices and overwrite forces, virials and
    // ghosts. A single-box transaction patch cannot restore both outputs.
    auto previous = state_;
    if (!volume_ || volume_->probability < 1)
    {
        for (auto& box : state_)
        {
            box.set_nghost(0);
            box.grow(box.nlocal() + 1);
        }
    }
    move_ = {};
    if (volume_)
        transaction_().reserve_rows(frame, frame.nlocal());
    runtime.step_stage(slot_of(sampling::Phase::propose), step);
    if (transaction_().verb() != Transaction::Verb::None)
    {
        score();
        move_.delta_energy = (state_[0].meta.get(kEnergy) - previous[0].meta.get(kEnergy)) +
                             (state_[1].meta.get(kEnergy) - previous[1].meta.get(kEnergy));
    }
    move_.accepted = decide_outcome_(frame, step, runtime.context()) == Outcome::Commit;
    if (move_.accepted)
    {
        ++batch_accepts_;
    }
    else
    {
        for (auto& plan : plans_)
            plan.on_rollback();
        state_ = std::move(previous);
    }
    return true;
}

void Gibbs::run(Frame& a, Frame& b, BigInt n_trials)
{
    if (&a == &b || n_trials < 0 || n_trials > std::numeric_limits<BigInt>::max() - attempts_)
        throw std::invalid_argument("Gibbs requires distinct Frames and a nonnegative trial budget within range");
    const auto next = validate(a, b);
    if (!is_built())
    {
        for (int box = 0; box < 2; ++box)
        {
            plans_[box].build();
            needs_tag_index_[box] = plans_[box].requires_tag_index();
        }
        build();
    }

    // Stage the whole batch, including the shared MC random stream.
    state_ = {a, b};
    batch_accepts_ = 0;
    auto random = rng_stream_();
    const detail::ScopeExit restore([&] { rng_stream_() = random; });
    {
        const detail::ScopeExit finish([this] {
            for (auto& plan : plans_)
                plan.flush_live_();
            flush_live_();
        });
        MC::run(state_[0], n_trials);
    }
    // Rejection of a whole batch on the published pair must also preserve
    // its allocations, row revisions and tag indices. Never use these
    // revisions to cache energies: a coordinate edit leaves them unchanged.
    if (n_trials == 0 || batch_accepts_ != 0 || published_ != std::array{a.row_revision(), b.row_revision()})
    {
        for (auto& frame : state_)
        {
            frame.meta.set(kNextTag, next);
            index_owners(frame);
        }
        a = std::move(state_[0]);
        b = std::move(state_[1]);
        published_ = {a.row_revision(), b.row_revision()};
    }
    random = rng_stream_();
    if (n_trials)
        last_ = move_;
    accepts_ += batch_accepts_;
    attempts_ += n_trials;
}
} // namespace ATV::cpu::mc
