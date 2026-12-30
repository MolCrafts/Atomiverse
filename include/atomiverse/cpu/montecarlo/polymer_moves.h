/// @file cpu/montecarlo/polymer_moves.h
/// @brief Geometry proposals for flexible, fixed-connectivity polymers.
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/mover.h"

namespace ATV::cpu::mc
{

/// Shared rotation kernel for the tag-selected polymer moves below.
class PolymerRotationMove : public Mover
{
  public:
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void launch(const LaunchContext& ctx) override;

  protected:
    enum class Kind
    {
        Torsion,
        EndMer,
        Libration,
        DimerFlip,
        Pivot
    };
    PolymerRotationMove(Kind kind, std::vector<std::vector<TagInt>> paths, double max_angle);

  private:
    Kind kind_;
    std::vector<std::vector<TagInt>> paths_;
    double max_angle_;
};

/// For each (fixed, moving) bond, rotate the moving side around the bond.
class TorsionMove : public PolymerRotationMove
{
  public:
    TorsionMove(const std::vector<std::array<TagInt, 2>>& bonds, double max_angle);
};

/// For each (fixed, axis, end) path, rotate a terminal bead about the first bond.
class EndMerRotationMove : public PolymerRotationMove
{
  public:
    EndMerRotationMove(const std::vector<std::array<TagInt, 3>>& paths, double max_angle);
};

/// Rotate the center and its attached branches about the line through its
/// two fixed neighbors. Requires flexible angles at the cuts.
class LibrationMove : public PolymerRotationMove
{
  public:
    LibrationMove(const std::vector<std::array<TagInt, 3>>& paths, double max_angle);
};

/// Rotate two adjacent beads and their branches about the line through the
/// two exterior anchors, keeping each of the three path bond lengths.
class DimerFlipMove : public PolymerRotationMove
{
  public:
    DimerFlipMove(const std::vector<std::array<TagInt, 4>>& paths, double max_angle);
};

/// Rotate the moving side of a cut bond about a random isotropic axis
/// through the fixed bead. Requires flexible angles at the pivot.
class PivotMove : public PolymerRotationMove
{
  public:
    PivotMove(const std::vector<std::array<TagInt, 2>>& bonds, double max_angle);
};

/// Slithering snake on fully flexible linear homopolymers. A selected
/// ordered chain must be a whole bonded component. Coordinates shift by
/// one place and the new endpoint bond is drawn from a Cartesian Gaussian.
class ReptationMove : public Mover
{
  public:
    ReptationMove(std::vector<std::vector<TagInt>> chains, double bond_sigma);
    [[nodiscard]] std::string name() const override { return "reptation"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void launch(const LaunchContext& ctx) override;

  private:
    std::vector<std::vector<TagInt>> chains_;
    double bond_sigma_;
};

/// @brief Transfer a terminal bead between equivalent linear homopolymers.
/// Each chain retains at least two beads. Optional uniform bending angles
/// must cover every interior bead. Dihedrals and impropers are unsupported.
class GeneralizedReptationMove : public Mover
{
  public:
    /// @brief Construct an isotropic Cartesian transfer proposal.
    /// @param bond_sigma Positive standard deviation per axis [run length].
    explicit GeneralizedReptationMove(double bond_sigma);
    [[nodiscard]] std::string name() const override { return "generalized_reptation"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] bool changes_connectivity() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    std::vector<int> endpoints_;
    double bond_sigma_;
};

/// @brief Local or uniformly sampled complete closure branch of a concerted or parallel rotation.
class PolymerClosureMove : public Mover
{
  public:
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void launch(const LaunchContext& ctx) override;

    /// @brief Number of choices on the last forward proposal.
    /// @return Count (one in local mode), absent for an invalid trial.
    [[nodiscard]] std::optional<int> forward_count() const { return forward_; }
    /// @brief Number of choices on the last reverse proposal.
    /// @return Count (one in local mode), absent for an invalid trial.
    [[nodiscard]] std::optional<int> reverse_count() const { return reverse_; }
    /// @brief Last proposal correction before the energy term.
    /// @return Dimensionless log ratio, absent for an invalid trial.
    [[nodiscard]] std::optional<double> log_proposal_ratio() const { return ratio_; }

  protected:
    PolymerClosureMove(std::vector<std::vector<TagInt>> paths, double max_angle, bool parallel, bool all_roots = false);

  private:
    std::vector<std::vector<TagInt>> paths_;
    double max_angle_;
    bool parallel_, all_roots_;
    std::optional<int> forward_, reverse_;
    std::optional<double> ratio_;
};

/// @brief Change one driver torsion and solve five dependent torsions. A path has
/// eight atoms. Its first two and last two atoms remain fixed.
class ConRotMove : public PolymerClosureMove
{
  public:
    /// @brief Select one path and rotate its driver bond.
    /// @param paths Ordered bonded atom tags.
    /// @param max_angle Maximum absolute driver rotation in radians.
    /// @param all_roots Draw uniformly among admissible roots instead of following the local branch.
    ConRotMove(const std::vector<std::array<TagInt, 8>>& paths, double max_angle, bool all_roots = false);
};

/// @brief Concerted rotation of a four-bead window between frozen stems.
/// Supply linear chains with immutable atoms.group_mask (0 mobile, 1 or 2
/// frozen lamella) and fixed connectivity and population throughout the run.
/// Use a separate mover for each live sampler.
class InterphaseRotationMove : public Mover
{
  public:
    /// @brief Construct a uniform driver with complete closure sampling.
    /// @param max_angle Maximum absolute rotation in radians, in (0, pi].
    explicit InterphaseRotationMove(double max_angle);
    [[nodiscard]] std::string name() const override { return "interphase_rotation"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { active_ = false; }

    [[nodiscard]] bool requires_fixed_connectivity() const override { return true; }

    /// @brief Read the configured driver rotation limit.
    /// @return Maximum absolute rotation in radians.
    [[nodiscard]] double max_angle() const { return max_angle_; }
    /// @brief Count mobile segments returning to the same lamella.
    /// @return Number of loops at build time.
    [[nodiscard]] int loop_count() const { return loops_; }
    /// @brief Count mobile segments joining different lamellae.
    /// @return Number of ties at build time.
    [[nodiscard]] int tie_count() const { return ties_; }
    /// @brief Count forward roots after image filtering.
    /// @return Number of choices, absent for an invalid trial.
    [[nodiscard]] std::optional<int> forward_count() const { return forward_; }
    /// @brief Count reverse roots after image filtering.
    /// @return Number of choices, absent for an invalid trial.
    [[nodiscard]] std::optional<int> reverse_count() const { return reverse_; }
    /// @brief Last geometric correction, including the root multiplicities.
    /// @return Dimensionless log ratio before energy, absent for an invalid trial.
    [[nodiscard]] std::optional<double> log_proposal_ratio() const { return ratio_; }

  private:
    double max_angle_;
    bool active_ = false;
    int loops_ = 0, ties_ = 0, population_ = 0;
    std::vector<std::array<TagInt, 8>> windows_;
    std::vector<Vec3> original_, rotated_;
    std::optional<int> forward_, reverse_;
    std::optional<double> ratio_;
};

/// @brief Change one driver torsion and solve three dependent torsions. Each
/// six-atom path ends with two bonds fixing the moving tail's orientation.
class ParallelRotationMove : public PolymerClosureMove
{
  public:
    /// @brief Select one path and rotate its driver bond.
    /// @param paths Ordered bonded atom tags.
    /// @param max_angle Maximum absolute driver rotation in radians.
    /// @param all_roots Draw uniformly among admissible roots instead of following the local branch.
    ParallelRotationMove(const std::vector<std::array<TagInt, 6>>& paths, double max_angle, bool all_roots = false);
};

/// @brief Swap positions and periodic images while preserving identity and topology.
/// Both atoms must be unbonded or each have one bond of the same type to a
/// common third atom. For bonded sites the tag swap must preserve each typed
/// term and its multiplicity. Each affected term must use distinct owned
/// atoms. Only endpoints of angles and proper dihedrals may participate,
/// and either path may reverse. Improper slots are ordered. Unbonded
/// sites must have no higher-order terms.
class AtomIdentityExchangeMove : public Mover
{
  public:
    /// @brief Draw uniformly from a fixed list on each trial.
    /// @param pairs Pairs of distinct owned atom tags (dimensionless).
    explicit AtomIdentityExchangeMove(std::vector<std::array<TagInt, 2>> pairs);
    [[nodiscard]] std::string name() const override { return "atom_identity_exchange"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void launch(const LaunchContext& ctx) override;

  private:
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void build(const BuildContext& ctx) override;
    std::vector<std::array<TagInt, 2>> pairs_;
};

/// @brief Grow a bonded path from its first tag.
/// Only consecutive path tags may share a bond. Each bond must be unique.
class CBMCMove : public Mover
{
  public:
    /// @brief Configure one randomly selected path per attempt.
    /// @param paths Alternative ordered paths of distinct bonded atom tags.
    /// @param trials Candidate count per moving bead.
    /// @param bond_sigma Cartesian Gaussian width in run length units.
    /// @param bias_beta Selection bias in inverse run energy units.
    /// @param move_branches Translate singly attached trees with moving tags.
    CBMCMove(std::vector<std::vector<TagInt>> paths, int trials, double bond_sigma, double bias_beta,
             bool move_branches = false);
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void launch(const LaunchContext& ctx) override;

    /// @brief Dimensionless statistics of a completed proposal, in growth order.
    struct Proposal
    {
        std::vector<double> forward, reverse;         ///< Stage-major probabilities.
        std::vector<int> chosen;                      ///< Zero-based forward indices. Reverse uses zero.
        std::vector<double> log_forward, log_reverse; ///< Log sums of weights.
        double log_ratio;                             ///< Log reverse over forward proposal density.
    };

    /// @brief Inspect the latest attempt until the next launch.
    /// @return Proposal even on Metropolis rejection, or null if incomplete.
    [[nodiscard]] const Proposal* last_proposal() const { return complete_ ? &proposal_ : nullptr; }

  protected:
    enum class Endpoint
    {
        Free,
        Fixed
    };
    CBMCMove(std::vector<std::vector<TagInt>> paths, int trials, double bond_sigma, double bias_beta,
             bool move_branches, Endpoint endpoint);

  private:
    std::vector<std::vector<TagInt>> paths_;
    int trials_;
    double bond_sigma_;
    double bias_beta_;
    bool fixed_endpoint_;
    bool move_branches_;
    void build(const BuildContext& ctx) override;
    std::vector<int> parent_, moving_;
    std::vector<Vec3> deltas_, original_;
    std::vector<std::array<ImageInt, 3>> original_images_;
    std::vector<std::size_t> offsets_;
    std::vector<double> log_weights_;
    Proposal proposal_{};
    bool complete_ = false;
};

/// @brief Regrow a bonded path interior with fixed endpoints.
/// Conditional Gaussian trials account for the fixed endpoint at every step.
class ExtendedCBMCMove : public CBMCMove
{
  public:
    /// @brief Configure one randomly selected path per attempt.
    /// @param paths Alternative ordered paths of distinct bonded atom tags.
    /// @param trials Candidate count per moving bead.
    /// @param bond_sigma Cartesian Gaussian width in run length units.
    /// @param bias_beta Selection bias in inverse run energy units.
    /// @param move_branches Translate singly attached trees with moving tags.
    ExtendedCBMCMove(std::vector<std::vector<TagInt>> paths, int trials, double bond_sigma, double bias_beta,
                     bool move_branches = false);
};

} // namespace ATV::cpu::mc
