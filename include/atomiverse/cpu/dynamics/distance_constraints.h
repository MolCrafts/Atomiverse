/// @file cpu/dynamics/distance_constraints.h
/// @brief cpu::md::DistanceConstraints — holonomic distance constraints
///        (SHAKE, RATTLE, LINCS).
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <array>
#include <cmath>
#include <stdexcept>

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/shake_chain.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/component/constraint.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::cpu::md
{

/// @brief Shared SHAKE/RATTLE/LINCS distance-constraint solver.
///
/// SHAKE predicts the next positions from the current coordinates, half-step
/// velocities and physical forces, solves the coupled distance constraints,
/// and adds the reaction forces in `post_force` before the final half-kick.
/// Before Verlet, SHAKE repairs any residual drift after a velocity rescale.
/// Nosé–Hoover rechecks the transformed bond after the initial kick.
/// RATTLE corrects positions and half-step velocities in `post_integrate`,
/// then projects velocities onto the constraint tangent space after the final
/// half-kick. On one rank an initial run(frame, 0) projects the input state
/// before neighbor setup. Small coupled blocks use direct solves except for position
/// sweeps on branched stars and ill-conditioned blocks.
///
/// LINCS (FixLincs) runs RATTLE's two stages and shares its bindings, virial
/// convention and initial virial, but replaces the projection sweeps
/// with the matrix expansion of Hess et al., J. Comput.
/// Chem. 18, 1463 (1997): with \(S = \mathrm{diag}(1/\sqrt{1/m_i + 1/m_j})\)
/// and \(B\) the unit reference bond directions,
/// \((S B M^{-1} B^T S)^{-1} = (I - A)^{-1} \approx \sum_{n \le
/// \mathrm{order}} A^n\). The position stage projects the new bonds onto the
/// reference directions, then repeats the rotational length correction
/// \(p = \sqrt{2 d^2 - l^2}\) until every `|r|^2/d^2 - 1` meets the
/// tolerance; the velocity stage refines the same expansion on
/// `r.(v_i - v_j) = 0`. The expansion converges only while the spectral
/// radius of \(A\) is below one; a cluster that does not converge within
/// `max_iter` sweeps throws.
///
/// SHAKE tallies its reaction force times the current bond vector. RATTLE
/// converts its accumulated position impulse with 2/(dt^2*ftm2v) and the
/// reference bond vectors. Both supply all six constraint-virial components
/// before pressure/barostat evaluation. At initialization SHAKE predicts a
/// full-step drift (dt^2/2); RATTLE solves differentiated constraints to seed
/// the reaction virial when no position impulse exists yet.
///
/// ## Why it is not tied to water
///
/// SETTLE solves the same problem *analytically*, but only for a three-atom rigid
/// body. RATTLE is iterative and general: it holds any set of distances rigid. A
/// rigid water is simply three distance constraints — the two O-H bonds plus the
/// H-H distance, which is what encodes the H-O-H angle. Hence
/// `constrain_bond()` + `constrain_angle()`: an angle constraint is a distance
/// constraint between the 1 and 3 atoms of the triplet.
///
/// ## Degrees of freedom
///
/// Each constraint removes one. Rigid water: 9 - 3 = 6 DOF per molecule. The
/// component reports this through `ConstraintProvider::n_constraints()`, and the
/// driver folds it into `ctx.md.n_dof_global` **before any thermostat builds** —
/// without which `T = 2 KE/(Ndof kB)` is computed against 9N/3 too many DOF and a
/// rigid-water run sits ~33 % below its setpoint while the thermostat happily drives
/// it there.
///
/// ## Ordering, and the shadow array
///
/// Bindings:
///
/// | Phase | Order | What |
/// |---|---|---|
/// | `initial_integrate` | −500 | snapshot each local constraint's reference bond vector |
/// | `post_integrate` | 0 | position stage |
/// | `post_force` | +120 | apply constraints after site redistribution and publish virial |
/// | `final_integrate` | +200 | RATTLE velocity stage only |
///
/// The snapshot is not optional. SHAKE/RATTLE corrects along the **reference** bond
/// vector — the one from before the unconstrained move — and `VelocityVerlet` fuses
/// the half-kick and the drift into a single `launch()`. By the time any `+order`
/// component runs, the pre-move positions are gone. So the component keeps the
/// reference bond vectors of its local constraints, taken at `initial_integrate`
/// @ −500, ahead of every integrator.
///
/// ## Clusters
///
/// Constraints sharing an atom form a cluster (a CH3 group, a rigid water); at
/// `build()` the global table is grouped by cluster with union-find. Each stage
/// iterates every cluster to convergence on its own, so a cluster solved
/// redundantly on two ranks takes the same iterations from the same inputs,
/// and clusters run in parallel under OpenMP. The local list (clusters with an
/// owned atom) is re-resolved only when rows move (migration, halo rebuild,
/// sort).
///
/// ## Multi-rank
///
/// Works by redundancy: **every rank holding any atom of a cluster solves that
/// cluster redundantly** and applies the corrections to its own rows. Identical inputs
/// give identical Lagrange multipliers, so each owner ends up with exactly the
/// correction its owning rank computed, and no reverse exchange is needed.
///
/// Two things that route needs, and that the engine did not have:
///
/// 1. **A global constraint table.** A water's bonds and angle all live on the oxygen
///    (smallest tag / centre atom), so the rank owning the O discovers the cluster and
///    a rank owning only an H discovers *nothing* — yet that rank is the one
///    responsible for correcting that H. The table is therefore gathered once at
///    `build()`; it is tiny and static. Inverse masses ride along, because a ghost row
///    carries x/y/z/tag/charge only and its `mass` is never communicated.
///
/// 2. **Fresh ghost positions AND velocities at the two stages.** The engine's single
///    forward halo fires at `pre_neighbor` and carries positions only, so at
///    `post_integrate` the ghost data is a step stale and ghost velocities never exist
///    at all. After the integrator dirties owned rows this component posts
///    `ctx.md.comm->forward_comm(*this)`: XSHAKE at `post_integrate` (PBC shift
///    \(p_d L_d\) [Å]), VP at `final_integrate` (velocities [Å / run time unit], no shift).
class DistanceConstraints : public cpu::Constraint,
                            public cpu::ConstraintProvider,
                            public cpu::ForwardPacker,
                            public cpu::TimestepConsumer
{
  public:
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double dt) override
    {
        if (!std::isfinite(dt) || dt <= 0.0)
            throw std::invalid_argument("DistanceConstraints: timestep must be finite and positive");
        dt_ = dt;
    }

    /// @brief Smallest meaningful relative residual for the configured Frame
    /// storage precision. A tighter request cannot survive the write back to
    /// the position/velocity columns and is rejected instead of iterating to
    /// the cap forever.
    static constexpr double storage_tolerance_floor() noexcept
    {
        return 64.0 * std::numeric_limits<StorageReal>::epsilon();
    }

    /// @brief Precision-aware default: 1e-10 for double storage, the explicit
    /// representability floor for float storage.
    static constexpr double default_tolerance() noexcept
    {
        return storage_tolerance_floor() > 1.0e-10 ? storage_tolerance_floor() : 1.0e-10;
    }

    /// @brief Solver: force-level SHAKE, Gauss–Seidel RATTLE, or LINCS
    ///        (matrix expansion in RATTLE's two stages).
    enum class Algorithm
    {
        Shake,
        Rattle,
        Lincs
    };

    /// @param dt Timestep [run time units] — the position stage feeds its correction back into
    ///        the velocities as `dx/dt`, so it must match the integrator's.
    /// @param tolerance Relative tolerance on `|r|^2/d^2 - 1`. The default is
    ///        `default_tolerance()`; values below `storage_tolerance_floor()`
    ///        throw because the Frame columns cannot represent the requested result.
    /// @param max_iter Iteration cap; exceeding it throws rather than silently
    ///        returning an unconstrained molecule.
    /// @param algorithm Solver and stage selection.
    /// @param expansion_order LINCS matrix-expansion order (number of
    ///        \(A^n\) terms beyond the identity) [dimensionless]; >= 1 for
    ///        `Algorithm::Lincs`, unused by SHAKE and RATTLE.
    explicit DistanceConstraints(double dt, double tolerance, int max_iter, Algorithm algorithm,
                                 int expansion_order = 0);

    /// @brief Hold every bond of type `bond_type` at length `length`.
    /// @param bond_type Bond type index as stored in the frame's topology.
    /// @param length Constrained distance [Angstrom].
    void constrain_bond(int bond_type, double length);

    /// @brief Hold the 1-3 distance of every angle of type `angle_type`.
    ///
    /// This is how an angle is constrained: freeze the distance between the two
    /// outer atoms. For water, `d_13 = 2 r_OH sin(theta/2)`.
    /// @param angle_type Angle type index as stored in the frame's topology.
    /// @param distance_13 Constrained 1-3 distance [Angstrom].
    void constrain_angle(int angle_type, double distance_13);

    std::string name() const override
    {
        return algorithm_ == Algorithm::Lincs ? "lincs" : velocity_projection_ ? "rattle" : "shake";
    }

    /// @brief Structural slot: a Constraint, NOT an Integrator. Tagging it as an
    /// Integrator would let a Plan with a constraint and no integrator pass
    /// `cpu::md::MD::validate_components()` and run with nothing propagating the motion.
    /* role via Constraint base */

    /// @brief Write-set: it projects both coordinates and velocities.

    const cpu::ConstraintProvider* as_constraint() const override { return this; }

    /// @brief Number of scalar constraints, globally (one per held distance).
    int n_constraints(const cpu::Context& ctx, const cpu::Frame& frame) const override;

    /// @brief One constraint per held distance, on the type of the row that
    ///        owns it (the bond's owner, the angle's centre).
    void count_constraints_by_type(const cpu::Context& ctx, const cpu::Frame& frame,
                                   std::vector<BigInt>& by_type) const override;

    /// @brief Velocities read across a domain boundary during projection.
    /// @return The three velocity columns. A forward pass refreshes them
    ///         after the kick because the integrator changes the owners.
    std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_each_step(kAtom_vx, "DistanceConstraints"),
                                              GhostField::read_each_step(kAtom_vy, "DistanceConstraints"),
                                              GhostField::read_each_step(kAtom_vz, "DistanceConstraints")};
        return fields;
    }

    std::vector<DefaultBinding> default_bindings() const override
    {
        // Recheck the full-step velocity after end-of-step thermostats
        // and before VelocityVerlet fuses the next half-kick and drift.
        if (!velocity_projection_)
        {
            return {ATV::make_binding(ATV::md::Phase::initial_integrate, -500),
                    ATV::make_binding(ATV::md::Phase::post_force, 120)};
        }
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, -500),
                ATV::make_binding(ATV::md::Phase::post_integrate, 0),
                ATV::make_binding(ATV::md::Phase::post_force, 120),
                ATV::make_binding(ATV::md::Phase::final_integrate, 200)};
    }
    void initialize_forces(const cpu::LaunchContext& ctx) override;

    void build(const cpu::BuildContext& ctx) override;
    /// @brief Unlink the solver from the integrator's drift stage.
    /// @param ctx Runtime and Frame of the completed run.
    void destroy(const cpu::DestroyContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Forward packer mode; F communicates accumulated physical forces.
    enum class CommMode
    {
        XSHAKE,
        VP,
        V,
        F,
        PREDICTED
    };

    /// @brief Select the packer mode (XSHAKE adds the lattice translation H·pbc [Å]).
    /// @param mode Packer mode.
    void set_comm_mode(CommMode mode) { comm_mode_ = mode; }

    /// @brief Three doubles per atom (x/y/z [Å] or vx/vy/vz [Å / run time unit]).
    /// @return 3.
    int comm_forward() const override { return 3; }

    /// @brief Pack sendlist rows. XSHAKE adds the lattice translation H·pbc [Å]; VP/V do not.
    /// @param n Number of local rows in `list` [dimensionless].
    /// @param list Local row indices to pack.
    /// @param buf Output buffer.
    /// @param pbc_flag 1 when this swap crosses a periodic image.
    /// @param pbc Per-axis image flags in `{-1,0,+1}`.
    /// @return Number of doubles written.
    int pack_forward_comm(int n, const int* list, double* buf, int pbc_flag, const int* pbc) override;

    /// @brief Unpack received rows into ghost slots `[first, first+n)`.
    /// @param n Number of ghost rows [dimensionless].
    /// @param first First destination row index.
    /// @param buf Packed doubles.
    void unpack_forward_comm(int n, int first, const double* buf) override;

    /// @brief Iterations taken by the last position stage (diagnostics); for
    ///        LINCS, the length-correction sweeps after the projection.
    int last_position_iters() const { return last_pos_iters_; }
    /// @brief Iterations taken by the last velocity stage (diagnostics).
    int last_velocity_iters() const { return last_vel_iters_; }

  private:
    friend class NoseHooverNH;
    using ShakeChain = ATV::md::internal::ShakeChain<DistanceConstraints>;
    friend ShakeChain;
    DistanceConstraints* next_shake_ = nullptr;
    /// A constraint as discovered from the topology: two global TAGS and a distance.
    struct Spec
    {
        TagInt ti = 0;
        TagInt tj = 0;
        double distance = 0.0;
    };

    /// One held distance, keyed by global tag.
    ///
    /// Tags, not rows: the table is GLOBAL (every rank holding any atom of a cluster
    /// needs the whole cluster), and rows are a per-rank, per-rebuild accident. The
    /// inverse masses are baked in because a ghost row carries x/y/z/tag/charge only —
    /// a ghost's `mass` is never communicated.
    struct Constraint
    {
        TagInt ti = 0;
        TagInt tj = 0;
        double d2 = 0.0;     ///< target squared distance [A^2]
        double inv_mi = 0.0; ///< 1/m_i [1/amu]
        double inv_mj = 0.0;
    };

    /// Rule: hold every bond/angle of this type at this distance.
    struct Rule
    {
        int type = 0;
        double distance = 0.0;
    };

    /// @brief Walk THIS RANK's owned topology and emit one Spec per matching
    ///        bond/angle. Two callers: `n_constraints()` and `build()`.
    std::vector<Spec> discover_local_(const cpu::Context& ctx, const cpu::Frame& frame) const;

    /// @brief Rebuild this rank's cluster list when rows moved (migration,
    ///        halo rebuild, re-sort); a no-op on ordinary steps.
    void refresh_local_(const cpu::LaunchContext& ctx);

    /// @brief Snapshot each local constraint's reference bond vector.
    void snapshot_(const cpu::LaunchContext& ctx);

    /// @brief Iterate a cluster and return the last measured residual.
    template <class Equation, class Apply>
    double project_cluster_(int begin, int end, bool position, int& iter, Equation equation, Apply apply);

    void index_paths_();
    struct PathRow
    {
        int offset; // relative to the cluster, independent of local atom rows
        double pivot, lower, rhs;
    };
    std::vector<PathRow> path_rows_;
    std::vector<int> path_start_, local_path_start_;

    /// @brief Project positions, with a half-step impulse only after drift.
    void solve_positions_(const cpu::LaunchContext& ctx, bool drift);

    /// @brief RATTLE velocity stage, cluster by cluster.
    void solve_velocities_(const cpu::LaunchContext& ctx);

    /// @brief Build the LINCS coupling graph of this rank's clusters and
    ///        size the solver scratch; called when rows moved.
    void build_lincs_coupling_();

    /// @brief LINCS position stage: projection plus length corrections.
    void solve_lincs_positions_(const cpu::LaunchContext& ctx);

    /// @brief LINCS velocity stage: expansion-refined tangent projection.
    void solve_lincs_velocities_(const cpu::LaunchContext& ctx);

    /// @brief One truncated-expansion solve of `(I - A) sol = rhs` for the
    ///        local constraints `[k0, k1)`; `lincs_rhs_` holds the right-hand
    ///        side on entry and is consumed.
    void lincs_expand_(int k0, int k1);

    using Velocity = ATV::md::internal::ShakeVelocity;
    struct DiagonalDrift
    {
        const Mat3* cell; // null for a fixed box
        const double (&strain)[3];
        const double (&step)[3];
    };
    struct TriclinicDrift
    {
        const Mat3& cell;
        const Mat3& remap;
        double dt;
    };
    using Prediction = std::variant<Velocity, DiagonalDrift, TriclinicDrift>;
    void solve_shake_(const cpu::LaunchContext& ctx, const Prediction& prediction);
    /// @brief Moves the velocities by the converged SHAKE displacement.
    void apply_shake_impulse_(int n_own, const Prediction& prediction);
    /// @brief Adds the converged SHAKE reaction to the forces and tallies its virial.
    void apply_shake_reaction_(int n_own, double dtfsq);
    void initial_virial_(const cpu::LaunchContext& ctx);
    std::array<double, 6> constraint_virial_{};
    Algorithm algorithm_;
    bool velocity_projection_; ///< RATTLE and LINCS: velocity stage present
    int expansion_order_;      ///< LINCS expansion order; 0 otherwise
    double dt_;
    double tol_;
    int max_iter_;
    std::vector<Rule> bond_rules_;
    std::vector<Rule> angle_rules_;

    /// Global table, keyed by tag and grouped by cluster: a cluster is a
    /// connected set of constraints (shared atoms), e.g. a CH3 group. Clusters
    /// share no atom, so each converges on its own — the redundant solve on
    /// every rank holding a cluster takes the same iterations from the same
    /// inputs, and clusters can run in parallel.
    std::vector<Constraint> constraints_;
    std::vector<int> cluster_offset_; ///< CSR over constraints_
    std::unordered_map<TagInt, int> cluster_of_tag_;

    /// This rank's clusters (those with an OWNED atom), resolved to rows. CSR:
    /// local cluster c owns local constraints [local_offset_[c],
    /// local_offset_[c+1]).
    std::vector<int> local_offset_;
    std::vector<int> local_i_, local_j_;
    std::vector<double> local_d2_, local_imi_, local_imj_;
    /// Reference (constraint-satisfying) bond vectors, taken before the
    /// integrator moves anything: SHAKE corrects along them, and by
    /// post_integrate the pre-move positions are gone.
    std::vector<double> ref_sx_, ref_sy_, ref_sz_;
    /// LINCS only. Constraint k couples to the constraints sharing an atom
    /// with it: CSR `[lincs_offset_[k], lincs_offset_[k+1])` over
    /// `lincs_neighbor_`, with the static factor
    /// `-S_k S_n c_k c_n / m_shared` in `lincs_static_`; `lincs_coef_` is
    /// that factor times the current `B_k.B_n`. The rest is per-constraint
    /// scratch, sized here so the stages allocate nothing.
    std::vector<int> lincs_offset_, lincs_neighbor_;
    std::vector<double> lincs_static_, lincs_coef_;
    std::vector<double> lincs_s_;                        ///< S_k [amu^1/2]
    std::vector<double> lincs_bx_, lincs_by_, lincs_bz_; ///< unit directions
    std::vector<double> lincs_rhs_, lincs_tmp_, lincs_sol_;
    std::vector<double> lincs_lambda_; ///< accumulated S_k sol_k per stage
    /// SHAKE force-stage scratch: predicted next positions per row and the
    /// accumulated multiplier per local constraint.
    std::vector<std::array<double, 3>> shake_predicted_;
    std::vector<double> shake_lambda_;
    std::vector<char> cluster_seen_; ///< scratch, one flag per global cluster
    BondedTupleCache rows_cache_;    ///< row-identity staleness only

    int last_pos_iters_ = 0;
    int last_vel_iters_ = 0;
    CommMode comm_mode_ = CommMode::XSHAKE;
    cpu::Frame* frame_ = nullptr;
    /// x, y, z, vx, vy, vz of `frame_`, resolved once per launch for the
    /// forward packer.
    StorageReal* col_[6] = {};
    AccReal* force_col_[3] = {};
};

} // namespace ATV::cpu::md
