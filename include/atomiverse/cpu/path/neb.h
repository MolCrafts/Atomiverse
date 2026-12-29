/// @file cpu/path/neb.h
/// @brief Nudged elastic band: the coupling component and the band optimizer.
///
/// Both classes are components of `PathDriver`, which only advances N coupled replicas until all
/// converge: `NebCoupling` binds to its `couple` slot.
///
/// References:
///   G. Henkelman, B. P. Uberuaga, H. Jónsson, "A climbing image nudged elastic band
///   method for finding saddle points and minimum energy paths", J. Chem. Phys. 113,
///   9901 (2000).
///   G. Henkelman, H. Jónsson, "Improved tangent estimate in the nudged elastic band
///   method for finding minimum energy paths and saddle points", J. Chem. Phys. 113,
///   9978 (2000).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"

#include "atomiverse/cpu/replica/internal/band_rows.h"

namespace ATV::cpu::path
{

/// @brief The NEB force: project out, spring back, and let one image climb.
///
/// Reads every replica's *true* force (whatever evaluator ran at the `force` phase) and
/// **overwrites** it with the NEB force. After this component the forces in the frames are not the
/// gradient of any energy; their zero is a minimum energy path.
///
/// Positions, forces and tangents below use only mobile rows of atoms.fixed.
/// Fixed reactions are cleared, while energies include every atom.
/// For interior image `i`, with unit tangent `τ`:
/// @code
///   F = F_true - (F_true·τ)τ        (perpendicular part of the true force)
///     + k(|R_{i+1}-R_i| - |R_i-R_{i-1}|) τ    (spring, parallel only)
/// @endcode
/// Keeping the *parallel* true force would let the band slide down into the minima; keeping the
/// *perpendicular* spring force would cut the corner around the saddle.
///
/// The **climbing image**, the one with the highest energy, gets `F = F_true - 2(F_true·τ)τ` and no
/// spring: it moves uphill along the path while relaxing perpendicular to it, onto the saddle. Without
/// it the band straddles the saddle and the barrier is an interpolation.
///
/// The two **endpoints are frozen** (force zeroed): they are the reactant and product,
/// given, not searched for.
class NebCoupling : public cpu::PathCoupling
{
  public:
    /// @param spring_k Spring constant along the band [eV/Å²].
    /// @param climbing Enable the climbing image (CI-NEB). Off = plain NEB, which
    ///        converges to a band *near* the saddle but never onto it.
    /// @param climb_after Iterations of plain NEB before the climb switches on. Climbing
    ///        from a raw linear interpolation is unstable — the highest image of a bad
    ///        initial band is often nowhere near the saddle, and inverting its force
    ///        sends it uphill in the wrong direction entirely. Standard practice is to
    ///        relax first, then climb.
    explicit NebCoupling(double spring_k, bool climbing = true, int climb_after = 5)
        : k_(spring_k), climbing_(climbing), climb_after_(climb_after)
    {
    }

    [[nodiscard]] std::string name() const override { return "neb_coupling"; }
    /* role via Potential/kind base */

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::path::Phase::couple, 0)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Index of the climbing image in the most recent iteration (-1 if not
    ///        climbing yet). The saddle, once converged.
    [[nodiscard]] int climbing_image() const { return climb_idx_; }

  private:
    friend class EvaluatedBand;
    cpu::internal::BandRows rows_;
    bool undefined_tangent_ = false;
    double k_;
    bool climbing_;
    int climb_after_;
    int climb_idx_ = -1;

    std::vector<double> tangent_; ///< Scratch, sized in build().
};

/// @brief L-BFGS over the whole band at once.
///
/// The band's coordinate vector is the concatenation of every image, so the optimizer's
/// dimension is `n_images × 3N` for N mobile atoms and it sees the chain as one system. That is the second
/// caller that justified extracting `LbfgsHistory` from `cpu::minimizer::LBFGS`, where
/// the two-loop recursion had been welded to a single Frame.
///
/// Convergence is **per image** (`ReplicaSet::set_converged`), which the driver ANDs. It
/// is judged on the forces this iteration evaluated — i.e. on the geometry *before* this
/// iteration's step — so a converged band always takes one final, tiny step it did not
/// strictly need. That is the honest cost of deciding convergence in the phase named for
/// it rather than in the middle of the one that moves the atoms.
class BandLBFGS : public cpu::Optimizer
{
  public:
    /// @param memory Curvature pairs to retain.
    /// @param max_step Cap on any single coordinate's displacement [Å]. NEB forces are
    ///        not the gradient of anything, so a line search has no energy to search on;
    ///        a trust-radius cap is the standard substitute.
    /// @param ftol Convergence: max |NEB force| on any interior image [eV/Å].
    explicit BandLBFGS(int memory = 8, double max_step = 0.05, double ftol = 0.05)
        : memory_(memory), max_step_(max_step), ftol_(ftol)
    {
    }

    [[nodiscard]] std::string name() const override { return "band_lbfgs"; }
    /* role via Optimizer base */

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::path::Phase::search_direction, 0),
                ATV::make_binding(ATV::path::Phase::convergence_check, 0)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Largest NEB-force magnitude over the interior images [eV/Å].
    [[nodiscard]] double max_force() const { return max_force_; }

  private:
    friend class EvaluatedBand;
    cpu::internal::BandRows rows_;
    int memory_;
    double max_step_;
    double ftol_;

    std::unique_ptr<cpu::minimizer::LbfgsHistory> hist_;
    std::vector<double> x_;               ///< Band coordinates, concatenated.
    std::vector<double> g_;               ///< Band gradient = -(NEB force).
    std::vector<double> dir_;             ///< Search direction.
    std::vector<double> image_max_force_; ///< Per-image max |F| from this iteration.
    double max_force_ = 0.0;
};

} // namespace ATV::cpu::path
