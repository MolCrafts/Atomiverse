/// @file cpu/dynamics/qeq.h
/// @brief QEq / fluctuating-charge equilibration.
///
/// Electronegativity-equalization charges for electrolyte / molecular systems
/// (Rappé–Goddard 1991 QEq). Deliberately **not** the constant-potential
/// electrode solvers (`ConstPotBO` / `ConstPotCG` / `ConstPotMaZe` solve
/// fixed-Ψ Gaussian electrodes); QEq equilibrates every parameterized atom
/// against its own electronegativity. Component on `cpu::md::MD` at `pre_force`
/// — never a Driver category, never inside `KSpace*`. Writes `kAtom_charge`.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/quantity.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"

namespace ATV::cpu::md
{

/// @brief Charge equilibration minimizing
/// \(E(q)=\sum_i(\chi_i q_i + \tfrac12\eta_i q_i^2)
///   + \sum_{i<j,\,r\le r_c} k_C q_i q_j / r_{ij}\)
/// subject to \(\sum_i q_i = q_{\mathrm{tot}}\).
///
/// The optional shielded model replaces the pair term by a tapered
/// interaction with zero lower radius (Aktulga et al., 2012). It solves
/// all atoms on one process at zero net charge without an external field.
/// By default coupling is \(k_C/r\) inside a hard cutoff, where the prepared run
/// Coulomb constant supplies the energy/charge² conversion. The hardness
/// diagonal \(\eta_i\), RHS \(-\chi_i\), and the two-vector constraint
/// \(q = s - ((\Sigma s - q_{\mathrm{tot}})/\Sigma t)\,t\) where
/// \(H s = -\chi\) and \(H t = -\mathbf 1\). Each pair couples through its
/// nearest image. In a driver the pairs come from the mounted
/// `NeighborList`, the distances are refreshed on every launch, and paired
/// Jacobi-PCG solves the system.
///
/// @code
/// cpu::md::QEq qeq(/*cutoff [length]=*/10.0);
/// qeq.set_type(/*type=*/1, /*chi [energy/charge]=*/5.343, /*eta [energy/charge²]=*/10.126);
/// qeq.set_type(2, 8.741, 13.364);
/// sim.set_neighbor(cpu::NeighborList<>{10.0});
/// sim.on(md::Phase::pre_force).add(std::move(qeq));
/// @endcode
class QEq : public cpu::Component, public cpu::NeighborConsumer
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr GhostField fields[]{
            GhostField::read_stable(kAtom_tag, "QEq"), GhostField::read_each_step(kAtom_x, "QEq"),
            GhostField::read_each_step(kAtom_y, "QEq"), GhostField::read_each_step(kAtom_z, "QEq")};
        return fields;
    }
    /// @brief Construct a neutral model.
    /// @param cutoff Coulomb coupling cutoff \(r_c\) [length] (> 0).
    explicit QEq(double cutoff);

    /// @brief Constrain the sum of all atom charges.
    /// @param cutoff Inclusive Coulomb cutoff [length].
    /// @param qtot Target charge [charge].
    QEq(double cutoff, double qtot);

    /// @brief Solve at fixed geometry, without a driver. The hardness matrix
    /// must be positive definite. The pairs come from a list of the Frame's
    /// own. Paired PCG solves a diagonally dominant matrix of more than 16
    /// atoms, Cholesky any other point system. Shielded systems always use PCG.
    /// Only the charge column changes.
    /// @param frame Complete geometry with force-field types. Annotated
    /// frames receive charges in their original units.
    /// @param style units of the parameters and result accessors.
    /// @return Nothing. Read charges() and qeq_energy() after the solve.
    void run(cpu::Frame& frame, std::string_view style);

    /// @brief Register electronegativity / hardness for one atom type.
    ///        Every type present in the frame must be registered (no
    ///        fallback — `build()` throws on an unparameterized type).
    /// @param type Atom type id (matches `kAtom_type`).
    /// @param chi Electronegativity \(\chi\) [energy/charge] (parameter-file column 2).
    /// @param eta Hardness \(\eta\) [energy/charge²] (> 0; param file col 3).
    /// @param gamma Positive shielding parameter [1/length] for every type,
    ///        or omitted for every type. Use the full hardness diagonal.
    void set_type(int type, double chi, double eta, std::optional<double> gamma = std::nullopt);

    [[nodiscard]] std::string name() const override { return "qeq"; }

    /// @brief QEq rewrites owned `kAtom_charge` at `pre_force`, then posts
    ///        `ChargePacker` through `ctx.md.comm->forward_comm`.
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Before pair/kspace force components so they see equilibrated
        // charges; same slot as the const-potential electrode solvers.
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    /// @brief Invalidate the initial forces when borrowed parameters change.
    /// @return Generation of the charge model.
    [[nodiscard]] std::uint64_t force_revision() const override { return revision_; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { mounted_ = false; }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

    /// @brief Equilibrated charges [charge] in frame-row order (last solve).
    [[nodiscard]] const std::vector<double>& charges() const { return q_; }

    /// @brief QEq objective \(\sum\chi q + \tfrac12 q^{\mathsf T}Hq\) at the
    ///        last solve [energy] (the run's energy unit).
    [[nodiscard]] double qeq_energy() const { return energy_; }

    /// @brief \(\sum_i q_i\) after the last solve [charge] (equals `qtot`).
    [[nodiscard]] double net_charge() const;

    /// @brief PCG updates per right-hand side in the last solve.
    /// @return Counts for −χ and −1, both zero after a Cholesky solve.
    [[nodiscard]] std::array<int, 2> pcg_iterations() const { return iterations_; }

    /// @brief Number of atoms in the last solve.
    [[nodiscard]] int n_solved() const { return static_cast<int>(q_.size()); }

    /// @return Coupling cutoff [length].
    [[nodiscard]] double cutoff() const noexcept { return cutoff_; }

    /// @brief Replace the constrained total charge.
    /// @param qtot Finite target \(q_{\mathrm{tot}}\) [charge], nonzero for
    ///        a net-charged system.
    void set_total_charge(double qtot);
    /// @return Constrained total charge [charge].
    [[nodiscard]] double qtot() const noexcept { return qtot_; }

  private:
    std::uint64_t revision_ = 0;
    bool mounted_ = false;
    double cutoff_;
    double qtot_;
    struct TypeParam
    {
        int type = 0;
        double chi = 0;                  ///< [energy/charge]
        double eta = 0;                  ///< [energy/charge²]
        std::optional<double> shielding; ///< gamma^(-3/2)
    };
    std::vector<TypeParam> params_;

    std::vector<double> chi_i_; ///< Per-atom χ [energy/charge].
    std::vector<double> eta_i_; ///< Per-atom η [energy/charge²].
    std::vector<double> s_, t_; ///< Two right-hand sides, then solutions.
    std::vector<double> q_;     ///< Solved charges [charge].
    std::array<int, 2> iterations_{};
    double energy_ = 0.0;
    double coulomb_ = 1.0;

    using Pair = std::array<double, 2>;
    std::vector<double> inverse_eta_, shielding_;
    double hardness_scale_ = 1.;
    struct History
    {
        TagInt tag;
        std::array<double, 4> s;
        std::array<double, 3> t;
    };
    std::vector<History> history_;
    bool predicted_ = false;

    std::vector<std::size_t> offsets_;
    std::vector<int> partners_;
    std::vector<double> weights_;
    std::vector<Pair> residual_, direction_, product_;

    void collect_params_(const cpu::Frame& frame);
    [[nodiscard]] bool shielded_() const { return !params_.empty() && params_.front().shielding.has_value(); }
    void prepare_(const cpu::Frame& frame, const units::UnitSystem& run);
    [[nodiscard]] double coupling_(int i, int j, double r_sq) const;
    void multiply_edges_();
    void collect_edges_(const cpu::Frame& frame, units::Conversion length);
    [[nodiscard]] bool diagonally_dominant_() const;
    void dense_solve_();
    Pair initial_guess_();
    double pcg_update_(int d, double rho);
    void pcg_solve_(const auto& multiply_off_diagonal);
    void write_(cpu::Frame& frame, units::Conversion restore = {});
};

} // namespace ATV::cpu::md
