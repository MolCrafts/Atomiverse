/// @file cpu/dynamics/qeq.h
/// @brief QEq / fluctuating-charge equilibration (LAMMPS `fix qeq/point` twin).
///
/// Electronegativity-equalization charges for electrolyte / molecular systems
/// (Rappé–Goddard 1991 QEq, MetalWalls capability map §2 "fluctuating-charge /
/// QEq"). Deliberately **not** the constant-potential electrode solvers
/// (`ConstPotBO` / `ConstPotCG` / `ConstPotMaZe` solve fixed-Ψ Gaussian
/// electrodes); QEq equilibrates every parameterized atom against its own
/// electronegativity. Component on `cpu::md::MD` at `pre_force` — never a
/// Driver category, never inside `KSpace*`. Writes `kAtom_charge`.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/quantity.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Charge equilibration minimizing
/// \(E(q)=\sum_i(\chi_i q_i + \tfrac12\eta_i q_i^2)
///   + \sum_{i<j,\,r\le r_c} k_C q_i q_j / r_{ij}\)
/// subject to \(\sum_i q_i = q_{\mathrm{tot}}\).
///
/// Coupling is \(k_C/r\) inside a hard cutoff, where the prepared run
/// Coulomb constant supplies the energy/charge² conversion. The hardness
/// diagonal \(\eta_i\), RHS \(-\chi_i\), and the two-vector constraint
/// \(q = s - ((\Sigma s - q_{\mathrm{tot}})/\Sigma t)\,t\) where
/// \(H s = -\chi\) and \(H t = -\mathbf 1\). Distances use the frame box
/// minimum image. Paired Jacobi-PCG on a covering geometric half list,
/// dense Cholesky otherwise. Both refresh distances on every launch.
///
/// Parameters are constructor arguments and public members — no Config bag:
/// @code
/// cpu::md::QEq qeq(/*cutoff [length]=*/10.0);
/// qeq.set_type(/*type=*/1, /*chi [energy/charge]=*/5.343, /*eta [energy/charge²]=*/10.126);
/// qeq.set_type(2, 8.741, 13.364);
/// sim.on(md::Phase::pre_force).add(std::move(qeq));
/// @endcode
class QEq : public cpu::Component {
  public:
    /// @brief A LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    bool requires_full_frame() const override { return true; }
    bool requires_tag_index() const override { return true; }
    std::span<const GhostField> declare_ghosts() const override {
        static constexpr GhostField fields[]{
            GhostField::read_stable(kAtom_tag, "QEq"),
            GhostField::read_each_step(kAtom_x, "QEq"),
            GhostField::read_each_step(kAtom_y, "QEq"),
            GhostField::read_each_step(kAtom_z, "QEq")};
        return fields;
    }
    /// @brief Construct a neutral model.
    /// @param cutoff Coulomb coupling cutoff \(r_c\) [length] (> 0).
    explicit QEq(double cutoff);

    /// @brief Constrain the sum of all atom charges.
    /// @param cutoff Inclusive Coulomb cutoff [length].
    /// @param qtot Target charge [charge].
    QEq(double cutoff, double qtot);

    /// @brief Solve at fixed geometry by paired PCG or Cholesky. The hardness
    /// matrix must be positive definite. Only the charge column changes.
    /// @param frame Complete geometry with force-field types. Annotated
    /// frames receive charges in their original units.
    /// @param style LAMMPS units of the parameters and result accessors.
    /// @return Nothing. Read charges() and qeq_energy() after the solve.
    void run(cpu::Frame& frame, std::string_view style);

    /// @brief Register electronegativity / hardness for one atom type.
    ///        Every type present in the frame must be registered (no
    ///        fallback — `build()` throws on an unparameterized type).
    /// @param type Atom type id (matches `kAtom_type`).
    /// @param chi Electronegativity \(\chi\) [energy/charge] (LAMMPS qeq param file col 2).
    /// @param eta Hardness \(\eta\) [energy/charge²] (> 0; param file col 3).
    /// @return This model for chaining.
    QEq& set_type(int type, double chi, double eta) &;
    QEq set_type(int type, double chi, double eta) &&;

    std::string name() const override { return "qeq"; }

    /// @brief QEq rewrites owned `kAtom_charge` at `pre_force`, then posts
    ///        `ChargePacker` through `ctx.md.comm->forward_comm`.
    bool updates_owned_charges() const override { return true; }

    std::vector<DefaultBinding> default_bindings() const override {
        // Before pair/kspace force components so they see equilibrated
        // charges; same slot as the const-potential electrode solvers.
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    /// @brief Equilibrated charges [charge] in frame-row order (last solve).
    const std::vector<double>& charges() const { return q_; }

    /// @brief QEq objective \(\sum\chi q + \tfrac12 q^{\mathsf T}Hq\) at the
    ///        last solve [energy] (the run's energy unit).
    double qeq_energy() const { return energy_; }

    /// @brief \(\sum_i q_i\) after the last solve [charge] (equals `qtot`).
    double net_charge() const;

    /// @brief PCG updates per right-hand side in the last solve.
    /// @return Counts for −χ and −1, both zero for a direct solve.
    std::array<int, 2> pcg_iterations() const { return iterations_; }

    /// @brief Number of atoms in the last solve.
    int n_solved() const { return static_cast<int>(q_.size()); }

    // ── Public parameters (mutable after construction) ───────────────
    double cutoff = 10.0; ///< Coupling cutoff [length].
    /// Constrained total charge \(q_{\mathrm{tot}}\) [charge]. LAMMPS `fix qeq`
    /// always drives \(\sum q\to 0\); nonzero models a net-charged system.
    double qtot = 0.0;

  private:
    struct TypeParam {
        int type;
        double chi; ///< [energy/charge]
        double eta; ///< [energy/charge²]
    };
    std::vector<TypeParam> params_;

    std::vector<double> chi_i_;  ///< Per-atom χ [energy/charge].
    std::vector<double> eta_i_;  ///< Per-atom η [energy/charge²].
    std::vector<double> factor_; ///< Lower triangle of H, overwritten by L.
    std::vector<double> s_, t_;  ///< Two right-hand sides, then solutions.
    std::vector<double> q_;      ///< Solved charges [charge].
    std::array<int, 2> iterations_{};
    double energy_ = 0.0;
    double coulomb_ = 1.0;

    void collect_params_(const cpu::Frame& frame);
    void validate_() const;
    void prepare_(const cpu::Frame& frame);
    void dense_solve_(const cpu::Frame& frame, std::vector<double>& factor,
                      units::Conversion length = {});
    using Pair = std::array<double, 2>;
    struct Edge {
        int i, j;
        double weight;
    };
    std::vector<Edge> edges_;
    std::vector<Pair> residual_, direction_, product_;
    bool periodic_solve_(const cpu::Frame& frame, units::Conversion length);
    void resize_pcg_(std::size_t n);
    void pcg_solve_(const auto& for_each_edge);
    void sparse_solve_(const LaunchContext& ctx);
    void write_(cpu::Frame& frame, units::Conversion restore = {});
};

} // namespace md
} // namespace cpu
} // namespace ATV
