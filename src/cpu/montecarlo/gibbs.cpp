#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/cpu/units/frame.h"

#include <cmath>
#include <limits>
#include <unordered_set>

namespace ATV::cpu::mc
{
namespace
{
// Panagiotopoulos, Mol. Phys. 61, 813 (1987). The forward density
// 1/(2 Na Vb) and reverse 1/(2 (Nb+1) Va) refer to the SAME particle.
// No mass or chemical potential enters this one joint decision.
struct TransferPolicy
{
    double beta;
    std::array<double, 2> log_volume;

    void decide(Gibbs::Transfer& move, int from_count, int to_count, double delta, std::mt19937_64& rng) const
    {
        const double ratio = std::log(from_count) - std::log(to_count + 1) +
                             (log_volume[1 - move.donor] - log_volume[move.donor]) - beta * delta;
        move.delta_energy = delta;
        move.log_ratio = ratio;
        move.accepted = ratio >= 0 || std::log(std::uniform_real_distribution<double>{}(rng)) < ratio;
    }
};

void transfer(Frame& from, Frame& to, Gibbs::Transfer& move, std::mt19937_64& rng)
{
    const int tail = from.nlocal() - 1;
    const int victim = std::uniform_int_distribution<int>(0, tail)(rng);
    const int slot = to.nlocal();
    std::uniform_real_distribution<double> unit;
    const auto point = to.box.to_cartesian({unit(rng), unit(rng), unit(rng)});
    from.set_nghost(0);
    to.set_nghost(0);
    to.grow(slot + 1);
    to.copy_row_from(from, slot, victim);
    move.tag = to.span(kAtom_tag)[slot];
    move.position = {point[0], point[1], point[2]};
    to.span(kAtom_x)[slot] = static_cast<StorageReal>(point[0]);
    to.span(kAtom_y)[slot] = static_cast<StorageReal>(point[1]);
    to.span(kAtom_z)[slot] = static_cast<StorageReal>(point[2]);
    auto image = to.span(kAtom_image);
    for (int d = 0; d < 3; ++d)
        image(slot, d) = 0;
    if (victim != tail)
        from.copy_row(victim, tail);
    from.set_nlocal(tail);
    to.set_nlocal(slot + 1);
}

void index_owners(Frame& frame)
{
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
}
} // namespace

Gibbs::Gibbs(double temperature, std::uint64_t seed) : temperature_(temperature), rng_(seed)
{
    if (!std::isfinite(temperature) || temperature <= 0)
        throw std::invalid_argument("Gibbs requires a finite positive temperature");
}

Evaluate& Gibbs::configurable(int box)
{
    if (box < 0 || box > 1)
        throw std::invalid_argument("Gibbs box index must be 0 or 1");
    if (built_)
        throw std::logic_error("Gibbs registration is frozen after the first run");
    return plans_[box];
}

void Gibbs::set_units(std::string_view style)
{
    for (int box = 0; box < 2; ++box)
        configurable(box).set_units(style);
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
    return next;
}

void Gibbs::run(Frame& a, Frame& b, BigInt n_trials)
{
    if (&a == &b || n_trials < 0 || n_trials > std::numeric_limits<BigInt>::max() - attempts_)
        throw std::invalid_argument("Gibbs requires distinct Frames and a nonnegative trial budget within range");
    const double thermal = plans_[0].units().thermal_energy(temperature_);
    if (!std::isfinite(thermal) || thermal <= 0 || !std::isfinite(1 / thermal))
        throw std::invalid_argument("Gibbs requires finite positive thermal energy and inverse");
    const auto next = validate(a, b);
    const TransferPolicy policy{1 / thermal, {std::log(a.box.volume()), std::log(b.box.volume())}};
    std::array<Frame, 2> state{a, b};
    if (!built_)
    {
        for (auto& plan : plans_)
            plan.build();
        built_ = true;
    }

    // Stage the entire batch. Evaluate may release an unused tag index and
    // overwrite forces, virial and ghosts even on a subsequently rejected trial.
    auto score = [&](std::array<Frame, 2>& pair) {
        for (int box = 0; box < 2; ++box)
        {
            auto& frame = pair[box];
            frame.set_nghost(0);
            index_owners(frame);
            plans_[box].run(frame);
            if (!std::isfinite(frame.meta.get(kEnergy)))
                throw std::runtime_error("Gibbs evaluator returned nonfinite energy");
        }
    };
    score(state);
    auto random = rng_;
    auto latest = last_;
    BigInt accepted = 0;
    for (BigInt i = 0; i < n_trials; ++i)
    {
        const int d = std::uniform_real_distribution<double>{}(random) < 0.5 ? 0 : 1;
        latest = Transfer{d, {}, {}, {}};
        if (!state[d].nlocal())
            continue;
        auto trial = state;
        transfer(trial[d], trial[1 - d], *latest, random);
        score(trial);
        const double delta = (trial[0].meta.get(kEnergy) - state[0].meta.get(kEnergy)) +
                             (trial[1].meta.get(kEnergy) - state[1].meta.get(kEnergy));
        policy.decide(*latest, state[d].nlocal(), state[1 - d].nlocal(), delta, random);
        if (latest->accepted)
        {
            state = std::move(trial);
            ++accepted;
        }
    }
    // Rejection of a whole batch on the published pair must also preserve
    // its allocations, row revisions and tag indices. Never use these
    // revisions to cache energies: a coordinate edit leaves them unchanged.
    if (n_trials == 0 || accepted != 0 || published_ != std::array{a.row_revision(), b.row_revision()})
    {
        for (auto& frame : state)
        {
            frame.meta.set(kNextTag, next);
            index_owners(frame);
        }
        a = std::move(state[0]);
        b = std::move(state[1]);
        published_ = {a.row_revision(), b.row_revision()};
    }
    rng_ = random;
    last_ = latest;
    accepts_ += accepted;
    attempts_ += n_trials;
}
} // namespace ATV::cpu::mc
