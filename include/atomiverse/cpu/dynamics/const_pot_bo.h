/// @file cpu/dynamics/const_pot_bo.h
/// @brief Constant-potential Born–Oppenheimer electrode charge solve.
///
/// Gaussian elastance matrix \(A\), dense Cholesky **or** CG, optional
/// electroneutrality, and optional Kolafa ASPC charge predictor for CG
/// warm-start. Component on `cpu::md::MD` at `pre_force`; writes electrode
/// charges to `kAtom_charge`. Not a Driver category and not part of `KSpace*`.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/electrode_neutrality.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/dynamics/electrode_rows.h"
#include "atomiverse/cpu/electrodes/charge_aspc.h"
#include "atomiverse/cpu/electrodes/internal/gaussian_ewald_2d.h"

namespace ATV::python
{
struct ConstPotBinding;
}

namespace ATV::cpu
{
class ElastanceObserver;
namespace md
{

/// @brief One electrode group: all atoms of a given type, controlled either
///        at fixed applied potential \(\Psi\) [V] (const-Ψ, default) or at
///        fixed total charge \(Q\) [e] (const-Q).
struct ElectrodeGroup
{
    int type = 0;     ///< Atom type (matches `kAtom_type`).
    double psi = 0.0; ///< Applied electrostatic potential [V] (const-Ψ).
    /// Per-group Gaussian width [1/Å]; 0 = inherit the shared solver `eta`.
    double eta = 0.0;
    bool const_charge = false; ///< True: control total charge, \(\Psi\) floats.
    double q_target = 0.0;     ///< Prescribed total charge [e] (const-Q only).
};

/// @brief Constant-potential BO charge solver (dense Cholesky or CG + ASPC).
///
/// The default width is a constructor argument, everything else has a setter
/// that checks its values and drops the matrix when it depends on them.
/// Optional Thomas–Fermi metallicity (Scalfi et al. 2020):
/// `set_thomas_fermi` hardens the elastance diagonal.
///
/// Parallel plates:
/// @code
/// cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
/// conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
/// conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
/// conp.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);
/// conp.set_predictor(2);              // ASPC warm-start (0 = cold)
/// conp.set_xy_image_range(200);
/// conp.set_thomas_fermi(2.0, 0.0593); // l_TF [Å], Au FCC sites [1/Å³]
/// sim.on(md::Phase::pre_force).add(std::move(conp));
/// @endcode
///
/// Constant-charge control: prescribe each electrode's **total charge** instead
/// of its potential; the per-site distribution is solved self-consistently and
/// the uniform group potential \(\Psi_e\) is the response:
/// @code
/// cpu::md::ConstPotBO conq(2.0);
/// conq.add_electrode_charge(/*type=*/1, /*Q [e]=*/-0.5);
/// conq.add_electrode_charge(/*type=*/2, /*Q [e]=*/+0.5);
/// sim.on(md::Phase::pre_force).add_ref(conq, -50);
/// // after a step: conq.electrode_potential(1) − conq.electrode_potential(0)
/// @endcode
///
/// Finite-field + single electrode (Dufils-style): one wall, free total
/// charge, external field on the BO RHS \((AQ)_i=\Psi_i-b_i+\mathbf{E}\cdot\mathbf{r}_i\).
/// Compose with `FixEfield` for forces:
/// @code
/// cpu::md::ConstPotBO conp(2.0);
/// conp.add_electrode(1, 0.0);
/// conp.set_field(0.0, 0.0, 0.1); // [V/Å]
/// conp.set_neutrality(ATV::md::ElectrodeNeutrality::None);
/// sim.on(md::Phase::pre_force).add_ref(conp, -50);
/// sim.set_evaluator(cpu::md::FixEfield{0.0, 0.0, 0.1});
/// @endcode
/// Register each owned kAtom_type once across both control modes. All sites
/// of that type form one group. Duplicate or absent types fail at build.
/// Prescribed totals override neutrality. Site tags fix membership at build.
/// Use set_rebuild_matrix_every_step(true) for moving electrodes or a changing cell.
class ConstPotBO : public cpu::Component
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @param eta Gaussian charge width \(\eta\) [1/Å] (shared default for
    ///            every electrode group registered without its own width).
    explicit ConstPotBO(double eta);
    /// @brief Globally neutral xy-periodic constant-potential solve with open z.
    /// Both Cholesky (default) and CG solve for neutral variations around the
    /// uniform charge that balances the ions. Cold CG starts at that uniform charge.
    /// The slab energy includes Thomas–Fermi self energy when enabled. Add
    /// ChargingWork once for the fixed-voltage potential.
    /// @param eta Default electrode width [1/Å].
    /// @param alpha Ewald split [1/Å].
    /// @param cutoff Minimum image-sum radius [Å].
    /// @param accuracy Dimensionless Gaussian tail threshold.
    ConstPotBO(double eta, double alpha, double cutoff, double accuracy);
    /// @brief Inspect the last slab elastance in ascending tag order.
    /// @return Row-major matrix in run energy per charge squared.
    [[nodiscard]] const std::vector<double>& last_matrix() const { return A_; }
    /// @brief Inspect the common neutrality shift.
    /// @return Mean site error in run energy per charge under neutrality projection, zero otherwise.
    ///         With \(b\) from ion_potentials(), the error is \(AQ+b-\Psi\) in finite cells
    ///         and \(AQ+b-\Psi-E_z z\) at unwrapped heights in open-z slabs.
    [[nodiscard]] double potential_offset() const { return offset_; }
    /// @brief Inspect the projected solve error.
    /// @return Maximum absolute potential error after removing the shift.
    [[nodiscard]] double constrained_residual() const { return projected_error_; }
    /// @brief Inspect the ionic contribution in electrode tag order.
    /// @return Site potentials in run energy per charge. Finite cells include the applied
    ///         potential \(-\mathbf{E}\cdot\mathbf{r}\). Open-z slabs exclude it.
    [[nodiscard]] const std::vector<double>& ion_potentials() const { return b_; }

    /// @brief Register one electrode group (type + applied potential) using
    ///        the shared Gaussian width `eta`.
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    void add_electrode(int type, double psi);

    /// @brief Register one electrode group with its **own** Gaussian width
    ///        \(\eta_e\) (several electrodes \(V,\eta\); dissimilar wall
    ///        materials). Mixed pairs use
    ///        \(\eta_{ij}=\eta_i\eta_j/\sqrt{\eta_i^2+\eta_j^2}\).
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    /// @param eta Gaussian width for this group [1/Å]; must be > 0.
    void add_electrode(int type, double psi, double eta);

    /// @brief Register one **constant-charge** electrode group: the group's
    ///        total charge is constrained to `q_total` and distributed
    ///        self-consistently over the sites; the uniform group potential
    ///        \(\Psi_e\) is the response (read via `electrode_potential`). When
    ///        any const-Q group is registered the neutrality
    ///        projection is skipped — the prescribed totals are the charge
    ///        control (choose targets summing to \(-q_{\mathrm{elyt}}\) for
    ///        global neutrality).
    /// @param type Atom type of electrode sites.
    /// @param q_total Finite total charge on the group [e].
    void add_electrode_charge(int type, double q_total);

    [[nodiscard]] std::string name() const override { return "const_pot_bo"; }

    /// @brief The slab contributes all Coulomb forces.
    /// @return True for the four-argument constructor.
    [[nodiscard]] bool provides_force() const override { return alpha_ > 0; }
    /// @brief The slab contributes electrostatic energy.
    /// @return True for the four-argument constructor.
    [[nodiscard]] bool provides_energy() const override { return alpha_ > 0; }

    /// @brief Refresh initial charges and forces after interaction or solver changes.
    /// @return Revision of the electrode interaction parameters.
    [[nodiscard]] std::uint64_t force_revision() const override { return force_revision_; }

    /// @brief Declares the mid-step charge rewrite; `launch` posts
    ///        `ChargePacker` through `ctx.md.comm->forward_comm`.
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Before pair/kspace force so they see updated charges; after Zero*.
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    void build(const BuildContext& ctx) override;
    /// @brief Restart the slab charge history after an external Frame edit.
    /// @param changes External changes detected between runs.
    /// @param ctx Current run and Frame.
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    /// @brief Electrode sites are re-resolved by tag after atom sorting.
    /// @return true.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void destroy(const DestroyContext& ctx) override;

    /// @brief Total charge on electrode group `ie` [e] after last launch.
    /// @param ie Electrode index in registration order.
    [[nodiscard]] double total_charge(std::size_t ie) const;

    /// @brief \(\Psi_{\mathrm{last}}-\Psi_{\mathrm{first}}\) [V]
    ///        (two-electrode convenience). Uses `electrode_potential`, so
    ///        const-Q groups report their **solved** potential after launch.
    [[nodiscard]] double delta_psi() const;

    /// @brief Electrode potential \(\Psi_e\) [V] of group `ie`: the applied
    ///        value for const-Ψ groups, the **solved** response for const-Q
    ///        groups after the last launch (applied/zero before any solve).
    /// @param ie Electrode index in registration order.
    [[nodiscard]] double electrode_potential(std::size_t ie) const;

    /// @brief Integral capacitance \(|Q_{\mathrm{last}}| / |\Delta\Psi|\) [e/V]
    ///        for a two-electrode capacitor (uses first/last electrode groups).
    [[nodiscard]] double capacitance() const;

    /// @brief \(\lvert\sum_i Q_i\rvert\) [e] over all electrode sites, including ion charge in slab mode.
    [[nodiscard]] double neutrality_residual() const;

    /// @brief Inspect the raw error of the last charge solve.
    /// @return Infinity norm of the site errors defined in potential_offset(), in run energy per charge.
    [[nodiscard]] double solve_residual() const { return residual_; }

    /// @brief Number of electrode atoms in the last solve.
    [[nodiscard]] int n_electrode() const { return static_cast<int>(elec_atoms_.size()); }

    /// @brief CG iterations used on the last launch (0 if dense Cholesky).
    /// @return Primary CG count, zero for a single slab site. The slab retains
    /// the last successful count after driver release until the next build.
    /// Changing the predictor order leaves this count unchanged.
    [[nodiscard]] int last_iters() const { return last_iters_; }

    /// @brief Whether the last CG launch used an ASPC warm-start guess.
    /// @return True if ASPC seeded the solve. Changing the predictor order
    /// immediately resets this flag to false.
    [[nodiscard]] bool last_used_predictor() const { return last_used_predictor_; }

    /// @brief Physical ASPC guess supplied to the last slab CG solve.
    /// @return Charges [e] in ascending tag order, empty without a warm slab solve.
    /// Changing the predictor order immediately clears the guess.
    [[nodiscard]] std::vector<double> last_slab_guess() const
    {
        return alpha_ != 0.0 && last_used_predictor_ ? aspc_record_ : std::vector<double>{};
    }

    /// @brief Target \(\sum Q\) used on the last neutrality projection [e]
    ///        (`0` for electrode-only; \(-\sum q_{\mathrm{elyt}}\) for global).
    [[nodiscard]] double neutrality_target() const { return neutrality_target_; }

    /// @brief Diagonal scale ratio of the current elastance matrix.
    /// @return Largest diagonal divided by smallest, or zero without a matrix.
    [[nodiscard]] double matrix_condition() const;

    /// @brief Copy of last electrode charges [e] (length `n_electrode()`).
    [[nodiscard]] const std::vector<double>& charges() const { return Q_; }

    // ── Parameters ───────────────────────────────────────────────────

    /// @brief How \(A Q = \Psi - b\) is solved.
    enum class Solver
    {
        Cholesky,          ///< Dense factorization, kept while \(A\) is unchanged.
        ConjugateGradient, ///< Iterative, can start from the predicted charges.
    };

    /// @brief Shared Gaussian width [1/Å] of the groups registered without their own.
    [[nodiscard]] double eta() const noexcept { return eta_; }

    /// @brief Choose the charge constraint of the fixed-potential groups.
    ///        Default `Electrodes`, or `System` (Scalfi) for the slab solve,
    ///        which accepts nothing else.
    /// @param neutrality Constraint on \(\sum_i Q_i\).
    void set_neutrality(ATV::md::ElectrodeNeutrality neutrality);
    /// @brief Constraint on the electrode charges.
    [[nodiscard]] ATV::md::ElectrodeNeutrality neutrality() const noexcept { return neutrality_; }

    /// @brief Accumulate Hellmann–Feynman-style forces of the electrolyte
    ///        point charges on the electrode atoms after the solve (fixed-\(Q\)
    ///        slice of \(-\nabla U\)). Movable walls and pistons need them.
    /// @param write Whether to add the forces.
    void set_write_electrode_forces(bool write);
    /// @brief Whether forces on the electrode atoms are added.
    [[nodiscard]] bool write_electrode_forces() const noexcept { return write_electrode_forces_; }

    /// @brief Half-range \(R\) of the 2D \(xy\) image block summed directly
    ///        into the elastance for planar PBC (0 = primary cell only,
    ///        min-image), i.e. the real-space Madelung image sum of a plate
    ///        capacitor.
    ///
    /// This is a **convergence knob**: the truncated square-image sum
    /// approaches the exact 2D-periodic elastance only as
    /// \(O(1/R)\), because each pair misses a lattice tail
    /// \(\simeq \pi z_{ij}^{2}/(R\,L\,A_{\mathrm{cell}})\). Required \(R\)
    /// therefore grows with \((z/L)^2\). Measured against a converged
    /// reference:
    /// - 20 Å electrode gap over a 4.07 Å lateral cell — \(R=200\) is still
    ///   ~1.2 % off, \(R=1280\) is 0.18 % off;
    /// - two 2×2 walls in a 4 Å cell at a 5 Å gap — residual charge error
    ///   1.5 % at \(R=100\), 1.2 % at 200, 0.09 % at 1600.
    ///
    /// Choose \(R\) from the accuracy you need — there is no "large enough"
    /// value. Cost \(\propto N_{\mathrm{elec}}^2 \times R^2\).
    /// @param range Image half-range, >= 0.
    void set_xy_image_range(int range);
    /// @brief Half-range of the explicit \(xy\) image sum.
    [[nodiscard]] int xy_image_range() const noexcept { return xy_image_range_; }

    /// @brief Build \(A\) again on every launch, for electrodes that move.
    /// @param rebuild Default false: the electrodes are frozen.
    void set_rebuild_matrix_every_step(bool rebuild) noexcept { rebuild_matrix_every_step_ = rebuild; }
    /// @brief Whether every launch builds the matrix.
    [[nodiscard]] bool rebuild_matrix_every_step() const noexcept { return rebuild_matrix_every_step_; }

    /// @brief Include the uniform field in the charge solve. The open-z slab
    ///        uses unwrapped heights. Add FixEfield once for the applied
    ///        energy and force on all charges.
    /// @param Ex Field along x [run field units], zero for a slab.
    /// @param Ey Field along y [run field units], zero for a slab.
    /// @param Ez Field along z [run field units, V/Å in metal].
    void set_field(double Ex, double Ey, double Ez);
    [[nodiscard]] double Ex() const noexcept { return Ex_; } ///< Field along x [V/Å].
    [[nodiscard]] double Ey() const noexcept { return Ey_; } ///< Field along y [V/Å].
    [[nodiscard]] double Ez() const noexcept { return Ez_; } ///< Field along z [V/Å].

    /// @brief Select the linear solver. Default Cholesky.
    /// @param solver Dense factorization or conjugate gradient.
    void set_solver(Solver solver);
    /// @brief Selected linear solver.
    [[nodiscard]] Solver solver() const noexcept { return solver_; }

    /// @brief Convergence of the conjugate gradient.
    /// Tightening the tolerance refreshes finite-cell CG constraint responses
    /// on the next solve. Slab CG checks the recomputed reduced residual with
    /// an additional absolute cap of 1e-12 in run energy per charge. Failure
    /// throws before writing the charges to the Frame.
    /// @param tol Bound on \(\lVert A Q - \mathrm{rhs}\rVert_2
    ///            / \lVert\mathrm{rhs}\rVert_2\), > 0.
    void set_convergence(double tol);
    /// @brief Relative residual bound of the conjugate gradient.
    [[nodiscard]] double tol() const noexcept { return tol_; }

    /// @brief Limit the conjugate-gradient iterations of one solve. A solve
    ///        that needs more throws.
    /// @param max_iter Iterations, >= 1.
    void set_max_iter(int max_iter);
    /// @brief Conjugate-gradient iteration limit.
    [[nodiscard]] int max_iter() const noexcept { return max_iter_; }

    /// @brief Kolafa ASPC predictor for the start vector of the conjugate
    ///        gradient. The history is collected with either solver.
    /// Slabs project predicted physical charges onto the current compensating total.
    /// Changing the order, including disabling prediction, immediately clears
    /// history, last_used_predictor() and last_slab_guess() but preserves last_iters().
    /// Setting the current order again preserves history and all diagnostics.
    /// @param order \(K\) from 1 to 30 uses \(K+1\) physical steps. Zero disables prediction.
    void set_predictor(int order);
    /// @brief ASPC order, 0 without prediction.
    [[nodiscard]] int predictor_order() const noexcept { return aspc_.order(); }
    /// @brief Count converged slab charges or unconstrained finite-cell solutions.
    /// @return Stored vectors, including the spare slot (up to K+2), zero when disabled.
    [[nodiscard]] int predictor_history_size() const { return aspc_.history_size(); }

    /// @brief Thomas–Fermi hardness \(A_{ii}\mathrel{+}= 4\pi k_e
    ///        l_{\mathrm{TF}}^{2} d\) with one site density for all electrodes.
    ///        Replaces any per-site volumes.
    /// @param l_tf Screening length \(l_{\mathrm{TF}}\) [Å]. 0 is the perfect metal.
    /// @param site_density Site number density \(d\) [1/Å³], > 0 unless
    ///        `l_tf` is 0. Au FCC with \(a_0=4.07\) Å gives
    ///        \(d = 4/a_0^3 \approx 0.0593\).
    void set_thomas_fermi(double l_tf, double site_density);
    /// @brief Thomas–Fermi hardness \(A_{ii}\mathrel{+}= 4\pi k_e
    ///        l_{\mathrm{TF}}^{2}/v_i\) with one volume per site (Scalfi et al. 2020).
    /// @param l_tf Screening length \(l_{\mathrm{TF}}\) [Å], >= 0.
    /// @param site_volume Static volumes \(v_i\) [Å³] in owned input-row order.
    ///        With positive screening, build checks for one entry per owned atom
    ///        and finite positive electrode volumes. Other rows are ignored.
    ///        Volumes replace the common density and follow tags across sorts.
    void set_thomas_fermi(double l_tf, std::vector<double> site_volume);
    /// @brief Thomas–Fermi screening length [Å].
    [[nodiscard]] double l_tf() const noexcept { return l_tf_; }
    /// @brief Common site density [1/Å³], 0 with per-site volumes.
    [[nodiscard]] double site_density() const noexcept { return site_density_; }
    /// @brief Volumes by owned input row [Å³], empty with a common density.
    [[nodiscard]] const std::vector<double>& site_volume() const noexcept { return site_volume_; }

  private:
    friend class cpu::ElastanceObserver;
    friend struct ATV::python::ConstPotBinding;
    double eta_;
    ATV::md::ElectrodeNeutrality neutrality_ = ATV::md::ElectrodeNeutrality::Electrodes;
    bool write_electrode_forces_ = false;
    bool rebuild_matrix_every_step_ = false;
    int xy_image_range_ = 0;
    double Ex_ = 0.0, Ey_ = 0.0, Ez_ = 0.0;
    Solver solver_ = Solver::Cholesky;
    double tol_ = 1e-10;
    int max_iter_ = 500;
    std::uint64_t force_revision_ = 0;
    double l_tf_ = 0.0;
    double site_density_ = 0.0;
    std::vector<double> site_volume_;
    TagIndex volume_rows_; ///< Python input rows before the MD handle restores engine order.
    /// @brief Refuse an option that only the finite-cell solve has.
    void require_finite_cell_(const char* option) const;
    [[nodiscard]] bool neutral_() const noexcept { return neutrality_ != ATV::md::ElectrodeNeutrality::None; }
    [[nodiscard]] bool use_cg_() const noexcept { return solver_ == Solver::ConjugateGradient; }

    double alpha_ = 0, cutoff_ = 0, accuracy_ = 0, offset_ = 0, projected_error_ = 0;
    using Kernel = electrodes::internal::GaussianEwald2D;
    static constexpr double kSlabPotentialTolerance = 1e-12;
    std::optional<Kernel> slab_;
    std::vector<Kernel::Position> positions_, cached_sites_;
    std::vector<double> widths_;
    std::vector<electrodes::internal::SlabPair> site_pairs_;
    struct SlabPartial
    {
        double energy{};
        std::array<double, 6> virial{};
        std::vector<Kernel::Position> forces;
    };
    std::vector<SlabPartial> partials_;
    double lx_ = 0, ly_ = 0;
    void prepare_slab_(const Frame& frame);
    void refresh_slab_(const Frame& frame, const Kernel& slab);
    void project_slab_(double* matrix, double* scratch) const;
    void launch_slab_(const LaunchContext& ctx, const Kernel& slab, bool use_history);
    /// @brief Electrode charges, offset and residuals for the current ion charges.
    void solve_slab_(const Frame& frame, const Kernel& slab, bool use_history);
    /// @brief Rows of the electrode-ion table that fit its storage limit.
    [[nodiscard]] std::size_t cached_mixed_rows_(std::size_t ions) const;
    void slab_forces_(const LaunchContext& ctx, const Kernel& slab);
    /// @brief Energy, virial and forces of every `blocks`-th row, starting at row `block`.
    void slab_block_(SlabPartial& part, int block, int blocks, const StorageReal* q, int count, const Kernel& slab,
                     bool forces) const;
    void reflect_(double* x) const;
    std::size_t matrix_generation_ = 0;
    units::Conversion potential_units_;
    units::Conversion field_units_;
    double qqrd2e_ = 1.0; ///< The run's qqrd2e, cached at build().
    /// `ConstPotMaZe` (mass-zero constrained dynamics) reuses the elastance
    /// build / RHS / write-back internals instead of duplicating them.
    friend class ConstPotMaZe;

    std::vector<ElectrodeGroup> groups_;

    // Maps: electrode local index → frame atom row; group id per electrode atom.
    std::vector<int> elec_atoms_;
    std::vector<int> build_rows_; ///< Original row of each tag-ordered site for static volumes.
    ElectrodeRows sites_;         ///< tag order; rows follow sorts
    std::vector<int> elec_group_;
    std::vector<double> psi_vec_; ///< \(\Psi_i\) per electrode atom [V].
    std::vector<double> eta_vec_; ///< \(\eta_i\) per electrode atom [1/Å].
    /// Per-group potentials after the last solve [run energy/charge]: applied for const-Ψ,
    /// solved response for const-Q. Empty before the first solve.
    std::vector<double> solved_psi_;
    std::vector<double> Q_;                      ///< Solved charges [e].
    std::vector<double> b_;                      ///< Electrolyte potential [V].
    std::vector<double> A_;                      ///< Row-major elastance [V/e].
    std::vector<double> A_work_;                 ///< Factorization workspace.
    std::vector<double> total_Q_;                ///< Per-group totals [e].
    std::vector<int> constrained_;               ///< Prescribed groups in registration order.
    std::vector<int> column_;                    ///< Constraint per site, -1 if unconstrained.
    std::vector<std::vector<double>> responses_; ///< Columns of A^-1 D.
    std::vector<double> schur_;                  ///< Cholesky factor of D^T A^-1 D.
    std::vector<double> multipliers_;
    std::vector<char> is_elec_;                    ///< Current row mask after tag refresh.
    std::vector<std::array<double, 3>> ion_field_; ///< Point-ion field by site.
    bool matrix_ready_ = false;
    double residual_ = 0.0;
    int last_iters_ = 0;
    bool last_used_predictor_ = false;

    electrodes::ChargeASPC aspc_{0};
    std::vector<double> cg_r_, cg_p_, cg_product_, cg_guess_;
    /// Unconstrained finite-cell solution to record, or projected slab guess.
    std::vector<double> aspc_record_;

    void collect_electrodes_(const cpu::Frame& frame);
    void build_matrix_(const cpu::Frame& frame);
    void factor_matrix_();
    /// @brief Adds the Thomas-Fermi hardness to the diagonal of the elastance.
    void add_thomas_fermi_(const Frame& frame);
    void build_rhs_(const cpu::Frame& frame);
    void solve_(bool use_history);
    /// @brief CG solve \(A x = b\) (row-major SPD \(A\)), starting from \(x\).
    /// @return Iteration count.
    int cg_solve_(const std::vector<double>& A, int n, const std::vector<double>& b, std::vector<double>& x,
                  bool cold_slab = false);
    void write_charges_(cpu::Frame& frame) const;
    void add_electrode_forces_(cpu::Frame& frame) const;

    double neutrality_target_ = 0.0;
};

} // namespace md
} // namespace ATV::cpu
