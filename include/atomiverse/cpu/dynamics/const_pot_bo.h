/// @file cpu/dynamics/const_pot_bo.h
/// @brief Constant-potential Born–Oppenheimer electrode charge solve (E1/E2).
///
/// Gaussian elastance matrix \(A\), dense Cholesky **or** CG, optional
/// electroneutrality (LAMMPS ELECTRODE `symm on` / MetalWalls BO), and
/// optional Kolafa ASPC charge predictor for CG warm-start (MetalWalls E2).
/// Component on `cpu::md::MD` at `pre_force`; writes electrode charges to
/// `kAtom_charge`. Not a Driver category and not part of `KSpace*`.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/dynamics/electrode_rows.h"
#include "atomiverse/cpu/electrodes/charge_aspc.h"
#include "atomiverse/cpu/electrodes/internal/gaussian_ewald_2d.h"

namespace ATV {
namespace cpu {
class ElastanceObserver;
namespace md {

/// @brief One electrode group: all atoms of a given type, controlled either
///        at fixed applied potential \(\Psi\) [V] (const-Ψ, default) or at
///        fixed total charge \(Q\) [e] (const-Q, LAMMPS `electrode/conq`).
struct ElectrodeGroup {
    int type = 0;     ///< Atom type (matches `kAtom_type`).
    double psi = 0.0; ///< Applied electrostatic potential [V] (const-Ψ).
    /// Per-group Gaussian width [1/Å]; 0 = inherit the shared solver `eta`.
    double eta = 0.0;
    bool const_charge = false; ///< True: control total charge, \(\Psi\) floats.
    double q_target = 0.0;     ///< Prescribed total charge [e] (const-Q only).
};

/// @brief Constant-potential BO charge solver (dense Cholesky or CG + ASPC).
///
/// Parameters are constructor arguments and public members — no Config bag.
/// Optional Thomas–Fermi metallicity (map E7 / Scalfi et al. 2020): set
/// `l_tf` [Å] and `site_density` [1/Å³] to harden the elastance diagonal.
///
/// Parallel-plate (E1):
/// @code
/// cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
/// conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
/// conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
/// conp.electroneutrality = true;
/// conp.use_cg = true;            // iterative path
/// conp.predictor_order = 2;      // ASPC warm-start (0 = cold)
/// conp.xy_image_range = 200;
/// conp.l_tf = 2.0;            // [Å]; 0 = perfect metal
/// conp.site_density = 0.0593; // [1/Å³] Au FCC
/// sim.on(md::Phase::pre_force).add(std::move(conp));
/// @endcode
///
/// Constant-charge control (LAMMPS ELECTRODE `fix electrode/conq` twin):
/// prescribe each electrode's **total charge** instead of its potential; the
/// per-site distribution is solved self-consistently and the uniform group
/// potential \(\Psi_e\) is the response:
/// @code
/// cpu::md::ConstPotBO conq(2.0);
/// conq.add_electrode_charge(/*type=*/1, /*Q [e]=*/-0.5);
/// conq.add_electrode_charge(/*type=*/2, /*Q [e]=*/+0.5);
/// sim.on(md::Phase::pre_force).add_ref(conq, -50);
/// // after a step: conq.electrode_potential(1) − conq.electrode_potential(0)
/// @endcode
///
/// Finite-field + single electrode (E3, Dufils-style): one wall, free total
/// charge, external field on the BO RHS \((AQ)_i=\Psi_i-b_i+\mathbf{E}\cdot\mathbf{r}_i\).
/// Compose with `FixEfield` for forces:
/// @code
/// cpu::md::ConstPotBO conp(2.0);
/// conp.add_electrode(1, 0.0);
/// conp.Ez = 0.1;                 // [V/Å]
/// conp.electroneutrality = false;
/// sim.on(md::Phase::pre_force).add_ref(conp, -50);
/// sim.set_evaluator(cpu::md::FixEfield{0.0, 0.0, 0.1});
/// @endcode
/// Register each owned kAtom_type once across both control modes. All sites
/// of that type form one group. Duplicate or absent types fail at build.
/// Prescribed totals override neutrality. Site tags fix membership at build.
/// Set rebuild_matrix_every_step for moving electrodes or a changing cell.
class ConstPotBO : public cpu::Component {
  public:
    /// @brief A LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    bool requires_full_frame() const override { return true; }
    /// @param eta Gaussian charge width \(\eta\) [1/Å] (shared default for
    ///            every electrode group registered without its own width).
    explicit ConstPotBO(double eta);
    /// @brief Globally neutral, dense xy-periodic constant-potential solve with open z.
    /// @param eta Default electrode width [1/Å].
    /// @param alpha Ewald split [1/Å].
    /// @param cutoff Minimum image-sum radius [Å].
    /// @param accuracy Dimensionless Gaussian tail threshold.
    ConstPotBO(double eta, double alpha, double cutoff, double accuracy);
    /// @brief Inspect the last slab elastance in ascending tag order.
    /// @return Row-major matrix in run energy per charge squared.
    const std::vector<double>& last_matrix() const { return A_; }
    /// @brief Inspect the common neutrality shift.
    /// @return Mean AQ+b-Psi in run energy per charge.
    double potential_offset() const { return offset_; }
    /// @brief Inspect the projected slab solve error.
    /// @return Maximum absolute potential error after removing the shift.
    double constrained_residual() const { return projected_error_; }
    /// @brief Inspect the ionic contribution in electrode tag order.
    /// @return Slab potentials in run energy per charge.
    const std::vector<double>& ion_potentials() const { return b_; }

    /// @brief Register one electrode group (type + applied potential) using
    ///        the shared Gaussian width `eta`.
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    ConstPotBO& add_electrode(int type, double psi) &;
    ConstPotBO add_electrode(int type, double psi) &&;

    /// @brief Register one electrode group with its **own** Gaussian width
    ///        \(\eta_e\) (MetalWalls multi-electrode \(V,\eta\); dissimilar
    ///        wall materials). Mixed pairs use
    ///        \(\eta_{ij}=\eta_i\eta_j/\sqrt{\eta_i^2+\eta_j^2}\).
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    /// @param eta Gaussian width for this group [1/Å]; must be > 0.
    ConstPotBO& add_electrode(int type, double psi, double eta) &;
    ConstPotBO add_electrode(int type, double psi, double eta) &&;

    /// @brief Register one **constant-charge** electrode group (LAMMPS
    ///        ELECTRODE `fix electrode/conq` twin): the group's total charge
    ///        is constrained to `q_total` and distributed self-consistently
    ///        over the sites; the uniform group potential \(\Psi_e\) is the
    ///        response (read via `electrode_potential`). When any const-Q
    ///        group is registered the `electroneutrality` projection is
    ///        skipped — the prescribed totals are the charge control (choose
    ///        targets summing to \(-q_{\mathrm{elyt}}\) for global
    ///        neutrality).
    /// @param type Atom type of electrode sites.
    /// @param q_total Finite total charge on the group [e].
    ConstPotBO& add_electrode_charge(int type, double q_total) &;
    ConstPotBO add_electrode_charge(int type, double q_total) &&;

    std::string name() const override { return "const_pot_bo"; }

    /// @brief The slab contributes all Coulomb forces.
    /// @return True for the four-argument constructor.
    bool provides_force() const override { return alpha_ > 0; }
    /// @brief The slab contributes electrostatic energy.
    /// @return True for the four-argument constructor.
    bool provides_energy() const override { return alpha_ > 0; }

    /// @brief Declares the mid-step charge rewrite; `launch` posts
    ///        `ChargePacker` through `ctx.md.comm->forward_comm`.
    bool updates_owned_charges() const override { return true; }

    std::vector<DefaultBinding> default_bindings() const override {
        // Before pair/kspace force so they see updated charges; after Zero*.
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    /// @brief Electrode sites are re-resolved by tag after atom sorting.
    /// @return true.
    bool requires_tag_index() const override { return true; }
    void destroy(const DestroyContext& ctx) override;

    /// @brief Total charge on electrode group `ie` [e] after last launch.
    /// @param ie Electrode index in registration order.
    double total_charge(std::size_t ie) const;

    /// @brief \(\Psi_{\mathrm{last}}-\Psi_{\mathrm{first}}\) [V]
    ///        (two-electrode convenience). Uses `electrode_potential`, so
    ///        const-Q groups report their **solved** potential after launch.
    double delta_psi() const;

    /// @brief Electrode potential \(\Psi_e\) [V] of group `ie`: the applied
    ///        value for const-Ψ groups, the **solved** response for const-Q
    ///        groups after the last launch (applied/zero before any solve).
    /// @param ie Electrode index in registration order.
    double electrode_potential(std::size_t ie) const;

    /// @brief Integral capacitance \(|Q_{\mathrm{last}}| / |\Delta\Psi|\) [e/V]
    ///        for a two-electrode capacitor (uses first/last electrode groups).
    double capacitance() const;

    /// @brief \(\lvert\sum_i Q_i\rvert\) [e] over all electrode sites, including ion charge in slab mode.
    double neutrality_residual() const;

    /// @brief \(\lVert AQ-(\Psi-b+\mathbf{E}\cdot\mathbf{r})\rVert_\infty\) after last
    ///        solve (includes Lagrange shift when electroneutrality is on).
    double solve_residual() const { return residual_; }

    /// @brief Number of electrode atoms in the last solve.
    int n_electrode() const { return static_cast<int>(elec_atoms_.size()); }

    /// @brief CG iterations used on the last launch (0 if dense Cholesky).
    /// @return Iteration count of the primary \(A Q = \mathrm{rhs}\) CG.
    int last_iters() const { return last_iters_; }

    /// @brief Whether the last CG launch used an ASPC warm-start guess.
    /// @return True if `predict()` succeeded before the last solve.
    bool last_used_predictor() const { return last_used_predictor_; }

    /// @brief Target \(\sum Q\) used on the last neutrality projection [e]
    ///        (`0` for electrode-only; \(-\sum q_{\mathrm{elyt}}\) for global).
    double neutrality_target() const { return neutrality_target_; }

    /// @brief Diagonal scale ratio of the current elastance matrix.
    /// @return Largest diagonal divided by smallest, or zero without a matrix.
    double matrix_condition() const;

    /// @brief Copy of last electrode charges [e] (length `n_electrode()`).
    const std::vector<double>& charges() const { return Q_; }

    // ── Public parameters (mutable after construction) ───────────────
    /// Shared Gaussian width [1/Å] for groups registered without their own
    /// \(\eta_e\) (2-arg `add_electrode`). Per-group widths override it.
    double eta = 1.979;
    bool electroneutrality =
        true; ///< Project electrode net charge (see global_*).
    /// When true with `electroneutrality`, enforce global neutrality
    /// \(\sum_i Q_i = -\sum_j q_j^{\mathrm{electrolyte}}\) (MetalWalls /
    /// Scalfi). When false (default), enforce electrode-only \(\sum Q_i=0\).
    bool global_electroneutrality = false;
    /// When true, after the charge solve accumulate Hellmann–Feynman-style
    /// forces on electrode atoms from electrolyte point charges (fixed-\(Q\)
    /// slice of \(-\nabla U\)). Required for movable walls / piston coupling.
    bool write_electrode_forces = false;
    /// Half-range \(R\) of the 2D \(xy\) image block summed directly into the
    /// elastance for planar PBC (0 = primary cell only, min-image), i.e. the
    /// LAMMPS ELECTRODE madelung / plate_cap real-space image sum. This is a
    /// **convergence knob**: the truncated square-image sum approaches the
    /// exact 2D-periodic (Ewald / MetalWalls `num_pbc 2`) elastance only as
    /// \(O(1/R)\), because each pair misses a lattice tail
    /// \(\simeq \pi z_{ij}^{2}/(R\,L\,A_{\mathrm{cell}})\). Required \(R\)
    /// therefore grows with \((z/L)^2\). Measured against MetalWalls c8ad175d:
    /// - 20 Å electrode gap over a 4.07 Å lateral cell — \(R=200\) is still
    ///   ~1.2 % off, \(R=1280\) is 0.18 % off
    ///   (`regressions/md/thomas-fermi/REFERENCE.md`);
    /// - two 2×2 walls in a 4 Å cell at a 5 Å gap — residual charge error
    ///   1.5 % at \(R=100\), 1.2 % at 200, 0.09 % at 1600
    ///   (`regressions/md/constant-potential`).
    ///
    /// Choose \(R\) from the accuracy you need — there is no "large enough"
    /// value. Cost \(\propto N_{\mathrm{elec}}^2 \times R^2\).
    int xy_image_range = 0;
    /// Rebuild \(A\) every launch (movable electrodes). v1 walls are frozen;
    /// leave false for geometry-static electrodes.
    bool rebuild_matrix_every_step = false;
    /// Finite-field components [V/Å] on the BO RHS (Dufils single-electrode /
    /// 3D PBC). Zero leaves the E1 parallel-plate path unchanged. Compose
    /// with `FixEfield` for electrolyte forces — this member only updates \(Q\).
    double Ex = 0.0;
    double Ey = 0.0;
    double Ez = 0.0;

    /// @brief Use conjugate-gradient on \(A Q = \Psi-b\) instead of dense
    ///        Cholesky (MetalWalls iterative path). Required for ASPC gain.
    bool use_cg = false;
    /// @brief CG residual tolerance on \(\lVert A Q - \mathrm{rhs}\rVert_2
    ///        / \lVert\mathrm{rhs}\rVert_2\).
    double cg_tol = 1e-10;
    /// @brief Hard cap on CG iterations; throws if exceeded.
    int max_cg_iters = 500;
    /// @brief Kolafa ASPC order \(K\) for charge warm-start. `0` disables
    ///        prediction (cold start every step). MetalWalls hard-codes
    ///        \(K=5\) (six stored charge vectors); \(K=2\) is the cheapest
    ///        useful setting.
    int predictor_order = 0;
    /// Thomas–Fermi screening length \(l_{\mathrm{TF}}\) [Å]. Zero recovers
    /// perfect-metal BO (MetalWalls / Scalfi). Requires `site_density` > 0
    /// when positive.
    double l_tf = 0.0;
    /// Electrode site number density \(d\) [1/Å³] for the TF hardness
    /// \(A_{ii}\mathrel{+}= 4\pi k_e l_{\mathrm{TF}}^{2} d\). Au FCC with
    /// \(a_0=4.07\) Å gives \(d = 4/a_0^3 \approx 0.0593\).
    double site_density = 0.0;
    /// Per-site Voronoi / atomic volumes \(v_i\) [Å³] **indexed by frame
    /// row** — the MetalWalls `voronoi_volume` companion (Scalfi et al.
    /// 2020; typically from `cpu::VoronoiVolume` on the bulk electrode
    /// crystal). When non-empty the TF hardness is per-site,
    /// \(A_{ii}\mathrel{+}= 4\pi k_e l_{\mathrm{TF}}^{2}/v_i\); size must
    /// equal the frame's `nlocal` and every electrode row needs \(v_i>0\)
    /// (non-electrode rows are ignored). Exactly one of `site_density` /
    /// `site_volume` may be set when `l_tf > 0`.
    std::vector<double> site_volume;

  private:
    friend class cpu::ElastanceObserver;
    double alpha_ = 0, cutoff_ = 0, accuracy_ = 0, offset_ = 0,
           projected_error_ = 0;
    using Kernel = electrodes::internal::GaussianEwald2D;
    std::optional<Kernel> slab_;
    std::vector<Kernel::Position> positions_, cached_sites_;
    std::vector<double> widths_;
    std::vector<electrodes::internal::SlabPair> site_pairs_;
    struct SlabPartial {
        double energy;
        std::array<double, 6> virial;
        std::vector<Kernel::Position> forces;
    };
    std::vector<SlabPartial> partials_;
    double lx_ = 0, ly_ = 0;
    void prepare_slab_(const Frame&);
    void refresh_slab_(const Frame&);
    void project_slab_(double* matrix, double* scratch) const;
    void launch_slab_(const LaunchContext&);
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
    ElectrodeRows sites_; ///< tag order; rows follow sorts
    std::vector<int> elec_group_;
    std::vector<double> psi_vec_; ///< \(\Psi_i\) per electrode atom [V].
    std::vector<double> eta_vec_; ///< \(\eta_i\) per electrode atom [1/Å].
    /// Per-group potentials after the last solve [run energy/charge]: applied for const-Ψ,
    /// solved response for const-Q. Empty before the first solve.
    std::vector<double> solved_psi_;
    std::vector<double> Q_;        ///< Solved charges [e].
    std::vector<double> b_;        ///< Electrolyte potential [V].
    std::vector<double> A_;        ///< Row-major elastance [V/e].
    std::vector<double> A_work_;   ///< Factorization workspace.
    std::vector<double> total_Q_;  ///< Per-group totals [e].
    std::vector<int> constrained_; ///< Prescribed groups in registration order.
    std::vector<int> column_; ///< Constraint per site, -1 if unconstrained.
    std::vector<std::vector<double>> responses_; ///< Columns of A^-1 D.
    std::vector<double> schur_; ///< Cholesky factor of D^T A^-1 D.
    std::vector<double> multipliers_;
    std::vector<char> is_elec_; ///< Current row mask after tag refresh.
    std::vector<std::array<double, 3>> ion_field_; ///< Point-ion field by site.
    bool matrix_ready_ = false;
    double residual_ = 0.0;
    int last_iters_ = 0;
    bool last_used_predictor_ = false;

    electrodes::ChargeASPC aspc_{0};
    std::vector<double> cg_r_, cg_p_, cg_product_, cg_guess_;
    /// Unconstrained \(A Q = \Psi-b\) solution recorded for ASPC (before
    /// electroneutrality projection). Empty when ASPC is off.
    std::vector<double> aspc_record_;

    void collect_electrodes_(const cpu::Frame& frame);
    void build_matrix_(const cpu::Frame& frame);
    void build_rhs_(const cpu::Frame& frame);
    void solve_(bool use_history);
    /// @brief CG solve \(A x = b\) (row-major SPD \(A\)), starting from \(x\).
    /// @return Iteration count.
    int cg_solve_(const std::vector<double>& A, int n,
                  const std::vector<double>& b, std::vector<double>& x);
    void write_charges_(cpu::Frame& frame) const;
    void write_electrode_forces_(cpu::Frame& frame) const;

    double neutrality_target_ = 0.0;
};

} // namespace md
} // namespace cpu
} // namespace ATV
