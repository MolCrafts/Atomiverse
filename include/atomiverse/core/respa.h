/// @file core/respa.h
/// @brief rRESPA schedule of an MD run: number of levels, loop count per level,
///        the level of each force kind and the timestep of each level.
///        Backend-neutral, physics-free.
///
/// Level defaults and ordering rules of r-RESPA. A pair term belongs to one
/// level: there is no inner/middle/outer pair split.
#pragma once

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"

namespace ATV::md
{

/// @brief Force kinds that can be placed on a level.
enum class RespaTerm : int
{
    bond,
    angle,
    dihedral,
    improper,
    pair,
    kspace,
    efield,  ///< Constant electric field, outermost by default.
    addforce ///< Constant type-selected load, outermost by default.
};

/// @brief One action of a rRESPA step, in recursion order.
struct RespaEvent
{
    enum class Kind
    {
        load,      ///< `copy_flevel_f`: the level's stored forces into f.
        integrate, ///< `initial_integrate_respa` + `post_integrate_respa`.
        neighbor,  ///< Outermost level: neighbor decide / rebuild.
        refresh,   ///< Innermost level: forward comm of the drifted atoms.
        force,     ///< `force_clear`, the level's forces, `post_force_respa`.
        final,     ///< `final_integrate_respa`.
        store,     ///< `copy_f_flevel`: f into the level's store.
    };
    Kind kind;
    int level; ///< 0-based level.
    int iloop; ///< Pass of this level within one pass of the next level out.
};

/// @brief Parse the level specification `N n1 ... n(N-1) [keyword level ...]`.
///
/// Levels are numbered from 1 (innermost) to N (outermost) at the interface;
/// `level()` and `loop()` answer in 0-based indices for the driver.
class Respa
{
  public:
    /// @brief Construct the schedule from adjacent-level subdivision counts.
    /// @param loop `n1 ... n(N-1)`: level k+1 runs `loop[k]` times per step
    ///             of level k+2. N = `loop.size() + 1` levels.
    explicit Respa(std::vector<int> loop) : loop_(std::move(loop))
    {
        if (loop_.empty())
            throw std::invalid_argument("run_style respa needs at least two levels (one loop count)");
        for (int n : loop_)
        {
            if (n < 1)
                throw std::invalid_argument("run_style respa loop counts must be at least 1");
        }
        loop_.push_back(1);
        requested_.fill(-1);
    }

    /// @brief Assign a force kind to a level.
    /// @param term Force kind to assign.
    /// @param level 1 (innermost) to N (outermost).
    void set_level(RespaTerm term, int level)
    {
        if (level < 1 || level > levels())
            throw std::invalid_argument("run_style respa level must lie between 1 and " + std::to_string(levels()));
        requested_[index(term)] = level - 1;
    }

    /// @brief Read the number of integration levels.
    /// @return N, the number of levels.
    [[nodiscard]] int levels() const { return static_cast<int>(loop_.size()); }
    /// @brief Read the subdivision count.
    /// @param level Zero-based level index.
    /// @return Steps of `level` (0-based) per step of the next level out;
    ///         1 for the outermost level.
    [[nodiscard]] int loop(int level) const { return loop_.at(level); }
    /// @brief Resolve the level assigned to a force kind.
    /// @param term Force kind to locate.
    /// @return The 0-based level that computes `term`.
    [[nodiscard]] int level(RespaTerm term) const { return resolved()[index(term)]; }

    /// @brief The levels must not decrease in the order bond, angle, dihedral,
    ///        improper, pair, kspace. Checked once all keywords are given, so
    ///        their order does not matter.
    void check() const
    {
        const auto r = resolved();
        for (int k = 1; k <= index(RespaTerm::kspace); ++k)
        {
            if (r[k] < r[k - 1])
            {
                throw std::invalid_argument("run_style respa: levels must not decrease in the order "
                                            "bond, angle, dihedral, improper, pair, kspace");
            }
        }
    }
    /// @brief Locate the level advanced once per run timestep.
    /// @return 0-based outermost level.
    [[nodiscard]] int outermost() const { return levels() - 1; }

    /// @brief Timestep of one level.
    /// @param level 0-based level.
    /// @param dt Outermost timestep [run time units].
    /// @return Timestep at the requested level [run time units].
    [[nodiscard]] double step(int level, double dt) const
    {
        for (int k = levels() - 2; k >= level; --k)
            dt /= loop_[k];
        return dt;
    }

    /// @brief One step in recursion order from the outermost level. The caller
    ///        then sums the levels and runs end_of_step.
    /// @return Ordered operations for one outer timestep.
    [[nodiscard]] std::vector<RespaEvent> step_events() const
    {
        std::vector<RespaEvent> events;
        recurse(outermost(), events);
        return events;
    }

  private:
    void recurse(int level, std::vector<RespaEvent>& events) const
    {
        using K = RespaEvent::Kind;
        events.push_back({K::load, level, 0});
        for (int iloop = 0; iloop < loop(level); ++iloop)
        {
            events.push_back({K::integrate, level, iloop});
            // Neighbor decision at the outermost level, forward comm at the
            // innermost one, nothing in between.
            if (level == outermost())
            {
                events.push_back({K::neighbor, level, iloop});
            }
            else if (level == 0)
            {
                events.push_back({K::refresh, level, iloop});
            }
            if (level > 0)
                recurse(level - 1, events);
            events.push_back({K::force, level, iloop});
            events.push_back({K::final, level, iloop});
        }
        events.push_back({K::store, level, 0});
    }

    static int index(RespaTerm term) { return static_cast<int>(term); }

    using Levels = std::array<int, static_cast<int>(RespaTerm::addforce) + 1>;

    // Respa::Respa defaults: angle follows bond, dihedral follows angle,
    // improper follows dihedral, pair goes outermost, kspace follows pair.
    [[nodiscard]] Levels resolved() const
    {
        auto r = requested_;
        for (int k = 0; k <= index(RespaTerm::kspace); ++k)
        {
            if (r[k] < 0)
                r[k] = k == 0 ? 0 : k == index(RespaTerm::pair) ? outermost() : r[k - 1];
        }
        // Additive biases are independent of the interaction hierarchy.
        for (const auto term : {RespaTerm::efield, RespaTerm::addforce})
        {
            if (r[index(term)] < 0)
                r[index(term)] = outermost();
        }
        return r;
    }

    std::vector<int> loop_;
    Levels requested_{};
};

/// @brief Level of every op of an MD plan under `respa`: -1 runs on every
///        level, k >= 0 on level k only.
///
/// A force-field term (`Component::respa_term()`) computes on its level. A
/// component that `supports_respa()` steps every level in the integration and
/// pre-force phases and acts on the outermost level in the force and post-force
/// phases (the default). Any other component of those phases is refused: it has
/// no level, and it must not run silently on the wrong level. Neighbor and
/// end-of-step phases run once per step, as under Verlet.
/// @param plan Compiled MD phases and their mounted components.
/// @param respa Validated integration schedule.
/// @return Level indices by phase and operation, with -1 for all levels.
/// @throws std::invalid_argument naming the first refused component.
template <class Component>
std::vector<std::vector<int>> respa_op_levels(const Plan<Component>& plan, const Respa& respa)
{
    std::vector<std::vector<int>> levels(plan.slots.size());
    for (std::size_t s = 0; s < plan.slots.size(); ++s)
    {
        const auto& slot = plan.slots[s];
        levels[s].assign(slot.ops.size(), -1);
        const auto phase = static_cast<Phase>(slot.phase);
        const bool every_level = phase == Phase::initial_integrate || phase == Phase::post_integrate ||
                                 phase == Phase::pre_force || phase == Phase::final_integrate;
        const bool one_level = phase == Phase::force || phase == Phase::post_force;
        if (!every_level && !one_level)
            continue;
        for (std::size_t o = 0; o < slot.ops.size(); ++o)
        {
            const auto& c = *slot.ops[o].component;
            const std::optional<RespaTerm> term = c.respa_term();
            if (one_level && term)
            {
                levels[s][o] = respa.level(*term);
            }
            else if (c.supports_respa())
            {
                levels[s][o] = one_level ? respa.outermost() : -1;
            }
            else
            {
                throw std::invalid_argument(c.name() + " (" + phase_names(Phase{})[s] +
                                            " phase) is not compatible with run_style respa; "
                                            "remove it or run with velocity Verlet");
            }
        }
    }
    return levels;
}

} // namespace ATV::md
