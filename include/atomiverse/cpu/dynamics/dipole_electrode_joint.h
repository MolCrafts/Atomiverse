/// @file cpu/dynamics/dipole_electrode_joint.h
/// @brief Coupled PIM induced dipoles ⊕ constant-potential electrode \(Q\).
///
/// Alternating finite-cell iteration or direct neutral Ewald solve. Component on `cpu::md::MD` at `pre_force` —
/// **not** a Driver category and **not** inside `KSpace*`. Writes electrode
/// charges to `kAtom_charge`. Parameters are ctor args and setters (no
/// Config bag).
#pragma once

#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/longrange/ewald_sum.h"
#include <complex>
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/electrode_rows.h"

namespace ATV::cpu
{
struct PairList;
class Box; // frame/box.h — Spans holds a non-owning pointer
namespace md
{
struct ForceRows;
struct PairTotals;

/// @brief Joint electrode \(Q\) + electrolyte induced-dipole Component.
///
/// Parallel-plate cell:
/// @code
/// cpu::md::DipoleElectrodeJoint joint(/*eta=*/2.0, /*alpha=*/{0,0,0,1.0,1.5});
/// joint.add_electrode(1, 0.0);
/// joint.add_electrode(2, 1.0);
/// joint.set_thole(0.39);
/// sim.on(md::Phase::pre_force).add(std::move(joint));
/// @endcode
class DipoleElectrodeJoint : public cpu::Component, public cpu::NeighborConsumer
{
  public:
    /// @brief Electrostatic boundary for the neutral direct solve.
    enum class Boundary
    {
        conducting, ///< Conducting 3D periodic Ewald.
        slab        ///< Periodic xy and open z, requiring a half neighbor list.
    };
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @param eta Gaussian electrode width \(\eta\) [1/Å].
    /// @param alpha_by_type Isotropic polarizability [Å³] by `kAtom_type`
    ///        index. Electrode types should have \(\alpha=0\). Types outside
    ///        the vector → \(\alpha=0\).
    DipoleElectrodeJoint(double eta, std::vector<double> alpha_by_type);
    /// @brief Neutral Ewald solve including forces and charging work.
    /// @param eta Gaussian width [1/Å].
    /// @param alpha_by_type Polarizabilities [Å³], zero for electrodes.
    /// @param beta Ewald split [1/Å].
    /// @param cutoff Real image radius [Å].
    /// @param accuracy Reciprocal Gaussian truncation factor.
    /// @param boundary Conducting 3D (default) or slab with open z.
    DipoleElectrodeJoint(double eta, std::vector<double> alpha_by_type, double beta, double cutoff, double accuracy,
                         Boundary boundary = Boundary::conducting);
    /// @brief Electrostatic boundary of the direct solve.
    /// @return The Ewald boundary, or `std::nullopt` for the finite-cell iteration.
    [[nodiscard]] std::optional<Boundary> boundary() const noexcept
    {
        if (std::holds_alternative<std::monostate>(waves_))
            return std::nullopt;
        return std::holds_alternative<Slab>(waves_) ? Boundary::slab : Boundary::conducting;
    }
    /// @brief Does this mode tally electrostatic forces?
    /// @return True for the periodic constructor.
    [[nodiscard]] bool provides_force() const override { return boundary().has_value(); }
    /// @brief Ewald uses a global matrix on one process.
    /// @return True for either Ewald boundary.
    [[nodiscard]] bool requires_full_frame() const override { return provides_force(); }
    /// @brief Request a half list only for open-z electrostatics.
    /// @return This consumer in slab mode, otherwise null.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return boundary() == Boundary::slab ? this : nullptr;
    }
    /// @brief Required real-space list coverage.
    /// @return Image cutoff [Å].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    /// @brief Read the shifted positions of periodic images.
    /// @return Per-step coordinate requirements of the slab sum.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Last applied potential work.
    /// @return Minus potential times charge in run energy units (periodic mode).
    [[nodiscard]] double charging_work() const { return work_; }

    /// @brief Register one electrode group (type + applied potential).
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    void add_electrode(int type, double psi);

    [[nodiscard]] std::string name() const override { return "dipole_electrode_joint"; }

    /// @brief Declares the mid-step charge rewrite: under MPI DD the MD
    /// solver posts `ChargePacker` through `ctx.md.comm->forward_comm`.
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    /// @brief Electrode sites are re-resolved by tag after atom sorting.
    /// @return true.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void destroy(const DestroyContext& ctx) override;

    /// @brief Total charge on electrode group `ie` [e] after last launch.
    [[nodiscard]] double total_charge(std::size_t ie) const;

    /// @brief \(\lvert\sum_i Q_i\rvert\) [e] over electrode sites, including permanent ions in periodic mode.
    [[nodiscard]] double neutrality_residual() const;

    /// @brief \(\lVert A Q - (\Psi - b)\rVert_\infty\) after last outer iter. Periodic mode reports projected potential error.
    [[nodiscard]] double charge_residual() const { return charge_residual_; }

    /// @brief Max \(|\Delta\mu|\) [e·Å] of the last outer iteration. Periodic mode reports stationarity error in field units.
    [[nodiscard]] double dipole_residual() const { return dipole_residual_; }

    /// @brief Outer joint iterations used on the last launch.
    [[nodiscard]] int last_joint_iters() const { return last_joint_iters_; }

    /// @brief Whether the joint loop met `tol()` on the last launch.
    [[nodiscard]] bool last_joint_converged() const { return last_joint_converged_; }

    /// @brief Induced dipoles of the last launch in ascending order of the atom
    ///        tags, because a driver may sort the rows of the Frame.
    /// @return Packed xyz of every owned atom [e·Å].
    [[nodiscard]] std::vector<double> last_mu() const;

    /// @brief Number of electrode atoms in the last solve.
    [[nodiscard]] int n_electrode() const { return static_cast<int>(elec_atoms_.size()); }

    /// @brief Gaussian width \(\eta\) of the electrode sites [1/Å].
    [[nodiscard]] double eta() const noexcept { return eta_; }

    /// @brief Isotropic polarizabilities [Å³] by type index.
    [[nodiscard]] const std::vector<double>& alpha_by_type() const noexcept { return alpha_by_type_; }

    /// @brief Project the electrode charges on \(\sum_i Q_i = 0\) (default) or not.
    ///        The periodic solve is always neutral.
    /// @param neutral Whether the projection runs.
    void set_electroneutrality(bool neutral);
    /// @brief Whether neutrality is enforced (including permanent charges for Ewald).
    [[nodiscard]] bool electroneutrality() const noexcept { return electroneutrality_; }

    /// @brief Half-range of the explicit 2D \(xy\) image sum.
    /// @param range Images on each side, 0 for the minimum image (default).
    ///        The periodic solve accepts nothing else.
    void set_xy_image_range(int range);
    /// @brief Half-range of the explicit \(xy\) image sum.
    [[nodiscard]] int xy_image_range() const noexcept { return xy_image_range_; }

    /// @brief Build \(A\) again on every launch, for electrodes that move.
    /// @param rebuild Default false: the electrodes are frozen.
    void set_rebuild_matrix_every_step(bool rebuild) noexcept { rebuild_matrix_every_step_ = rebuild; }
    /// @brief Whether every launch builds the matrix.
    [[nodiscard]] bool rebuild_matrix_every_step() const noexcept { return rebuild_matrix_every_step_; }

    /// @brief Thole damping of the interaction between polarizable sites.
    /// @param a Dimensionless width \(a\) >= 0, 0 for undamped multipoles.
    void set_thole(double a);
    /// @brief Thole damping width.
    [[nodiscard]] double thole_a() const noexcept { return thole_a_; }

    /// @brief Convergence of the joint solve.
    /// @param tol Bound on the last change of the charges [e] and of the
    ///        dipoles [e·Å], > 0. In the periodic solve it bounds the
    ///        stationarity errors.
    /// @param dipole_tol Bound for the dipole iteration at fixed charges
    ///        [e·Å], > 0. Follows `tol` when absent.
    void set_convergence(double tol, std::optional<double> dipole_tol = {});
    /// @brief Convergence bound of the joint loop.
    [[nodiscard]] double tol() const noexcept { return tol_; }
    /// @brief Convergence bound of the dipole iteration [e·Å].
    [[nodiscard]] double dipole_tol() const noexcept { return dipole_tol_; }

    /// @brief Limit the iterations. A solve that needs more throws.
    /// @param max_iter Joint iterations, >= 1.
    /// @param dipole_max_iter Dipole iterations in each of them, >= 1. Twice
    ///        `max_iter` when absent.
    void set_max_iter(int max_iter, std::optional<int> dipole_max_iter = {});
    /// @brief Joint iteration limit.
    [[nodiscard]] int max_iter() const noexcept { return max_iter_; }
    /// @brief Iteration limit of the dipoles at fixed charges.
    [[nodiscard]] int dipole_max_iter() const noexcept { return dipole_max_iter_; }

  private:
    double eta_;
    std::vector<double> alpha_by_type_;
    bool electroneutrality_ = true;
    int xy_image_range_ = 0;
    bool rebuild_matrix_every_step_ = false;
    double thole_a_ = 0.39;
    double tol_ = 1e-10;
    double dipole_tol_ = 1e-10;
    int max_iter_ = 50;
    int dipole_max_iter_ = 100;
    using Phase = std::complex<double>;
    struct Slab
    {
        explicit Slab(double tolerance) : accuracy(tolerance) {}
        double accuracy, span = 0;
        std::optional<longrange::SlabQuadrature> grid;
        std::vector<double> height, zero_real;
        std::vector<Phase> planar, normal;
    };
    std::variant<std::monostate, longrange::EwaldSum, Slab> waves_;
    std::array<bool, 3> periodic_axes_{};
    double beta_ = 0, cutoff_ = 0, permanent_ = 0, work_ = 0;
    using Vec = std::array<double, 3>;
    Vec cell_{};
    std::vector<int> qi_, mi_;
    std::vector<double> state_, batch_;
    std::vector<Phase> phases_;
    int dimension_ = 0;
    units::Conversion potential_units_;
    units::Conversion field_units_;
    double qqrd2e_ = 1.0; ///< The run's qqrd2e, cached at build().
    std::vector<ElectrodeGroup> groups_;

    std::vector<int> elec_atoms_;

    ElectrodeRows sites_; ///< tag order; rows follow sorts
    std::vector<int> elec_group_;
    std::vector<double> psi_vec_;
    std::vector<double> Q_;
    std::vector<double> b_;
    std::vector<double> A_;
    std::vector<double> A_work_;
    std::vector<double> total_Q_;
    std::vector<char> is_elec_;
    std::vector<double> last_mu_;     ///< packed xyz by row [e·Å]
    std::vector<TagInt> dipole_tags_; ///< tag of every row of last_mu_
    bool matrix_ready_ = false;

    double charge_residual_ = 0.0;
    double dipole_residual_ = 0.0;
    int last_joint_iters_ = 0;
    bool last_joint_converged_ = false;

    /// Cached Frame column pointers for one launch (budget-safe: resolve once).
    struct Spans
    {
        const StorageReal* x = nullptr;
        const StorageReal* y = nullptr;
        const StorageReal* z = nullptr;
        StorageReal* charge = nullptr;
        const int* type = nullptr;
        int n = 0;
        const cpu::Box* box = nullptr;
        const PairList* list = nullptr;
        const int* owner = nullptr;
        const double* height = nullptr;

        [[nodiscard]] Vec position(int i) const { return {x[i], y[i], z[i]}; }
    };

    void collect_electrodes_(const cpu::Frame& frame);
    /// @brief Whether `last_mu_` still belongs to the rows of @p frame.
    [[nodiscard]] bool dipoles_match_(const cpu::Frame& frame) const;
    /// @brief Drop the dipoles and record the rows of @p frame.
    void reset_dipoles_(const cpu::Frame& frame);
    void build_matrix_(const cpu::Frame& frame);
    void build_rhs_(const Spans& s, const std::vector<double>& mu);
    /// @brief `bi` plus the potential of every dipole at electrode row `ia`.
    [[nodiscard]] double add_dipole_potential_(const Spans& s, const std::vector<double>& mu, int ia, double bi) const;
    void solve_Q_();
    void write_charges_(const Spans& s) const;
    void prepare_periodic_(const BuildContext& ctx);
    void periodic_(const LaunchContext& ctx);
    void prepare_slab_(const Frame& frame, Slab& slab) const;
    void refresh_slab_(const LaunchContext& ctx, Slab& slab, Spans& s) const;
    template <class Visit>
    void for_each_wave_(const Spans& s, bool reuse, Visit&& visit);
    /// @brief Gives every electrode charge and dipole its row in the joint matrix.
    void index_unknowns_(const Spans& s);
    /// @brief Element of the symmetric joint matrix, of which A_ holds the lower half.
    [[nodiscard]] double& curvature_(int i, int j);
    [[nodiscard]] Vec moment_(int i) const;
    template <class Visit>
    void for_each_real_pair_(const Spans& s, Visit&& visit) const;
    template <class Visit>
    void for_each_bulk_image_(Vec r, bool self, Visit&& visit) const;
    void real_curvature_(const Spans& s);
    void wave_curvature_(const Spans& s);
    void solve_periodic_();
    /// @brief Stores charges, group totals and residuals of the solution; returns its energy.
    double stationary_energy_();
    void real_forces_(const ForceRows* forces, const Spans& s, PairTotals& totals) const;
    void wave_forces_(const ForceRows* forces, const Spans& s, PairTotals& totals);
    /// @brief Inner PIM SCC; updates `last_mu_`. Returns max |\(\Delta\mu\)|.
    double scc_mu_(const Spans& s);
    /// @brief Field of all charges on the polarizable rows.
    [[nodiscard]] std::vector<double> permanent_field_(const Spans& s, const std::vector<double>& alpha) const;
    /// @brief Adds the damped field of the dipoles `mu` on the polarizable rows.
    void add_dipole_field_(const Spans& s, const std::vector<double>& alpha, const std::vector<double>& mu,
                           std::vector<double>& field) const;
    [[nodiscard]] double alpha_of_(int type) const;
    [[nodiscard]] double pair_A_(double r, double eta_i, double eta_j) const;
    [[nodiscard]] double pair_b_(double r, double q, double eta_i) const;
};

} // namespace md
} // namespace ATV::cpu
