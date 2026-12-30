#pragma once

#include "atomiverse/core/minimize/distance.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/component/optimizer.h"
#include <array>
#include <map>
#include <optional>
#include <span>

namespace ATV::cpu::minimizer
{
/// @brief Three Cartesian components of angle reaction per atom [force].
inline constexpr ColKey<AccReal> kAngleReaction{"atoms", "angle_reaction", kDynamicFieldId, ColDType::Acc};

/// @brief Fixed-cell minimization with selected bond lengths and angles.
/// Physical forces remain in fx/fy/fz. Stress includes both constraint reactions.
/// Use with DistanceConverged and optional atoms.fixed on one rank.
class ProjectedGradient final : public Optimizer
{
  public:
    /// @brief Select constraints by Frame bond and angle types.
    /// @param targets Bond type to positive distance [run length].
    /// @param scale Initial descent scale [length/force].
    /// @param max_step Maximum trial displacement per atom [length] before projection.
    /// @param tolerance Maximum fractional length error and absolute angle error [rad].
    /// @param projections Newton correction budget per component.
    /// @param trials Maximum number of backtracking trials.
    /// @param angle_targets Angle type to interior angle [rad], strictly between zero and pi.
    explicit ProjectedGradient(std::map<int, double> targets, double scale = 0.1, double max_step = 0.2,
                               double tolerance = 1e-12, int projections = 32, int trials = 32,
                               std::map<int, double> angle_targets = {});

    /// @brief Bond length constraints.
    /// @return Target length by bond type [run length].
    [[nodiscard]] const std::map<int, double>& targets() const { return targets_; }
    /// @brief Bend constraints.
    /// @return Interior angle by angle type [rad].
    [[nodiscard]] const std::map<int, double>& angle_targets() const { return angle_targets_; }
    /// @brief Initial descent scale.
    /// @return Displacement per unit force [length/force].
    [[nodiscard]] double scale() const { return scale_; }
    /// @brief Trial step bound.
    /// @return Maximum displacement per atom before projection [length].
    [[nodiscard]] double max_step() const { return cap_; }
    /// @brief Projection accuracy.
    /// @return Maximum fractional length error and absolute angle error [rad].
    [[nodiscard]] double tolerance() const { return tol_; }
    /// @brief Projection budget.
    /// @return Maximum Newton corrections per component.
    [[nodiscard]] int projections() const { return projections_; }
    /// @brief Line search budget.
    /// @return Maximum backtracking trials per step.
    [[nodiscard]] int trials() const { return trials_; }

    /// @brief Component identifier.
    /// @return Stable driver name.
    [[nodiscard]] std::string name() const override { return "projected_gradient"; }
    /// @brief Search and post-evaluation stages.
    /// @return Bindings for Minimize.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    /// @brief Resolve topology, reserve workspace and retract the initial state.
    /// @param ctx Run setup.
    void build(const BuildContext& ctx) override;
    /// @brief Search from the last feasible state or publish projected forces.
    /// @param ctx Current minimizer phase.
    void launch(const LaunchContext& ctx) override;

  private:
    void setup_output(const LaunchContext& ctx) override;
    struct Bend
    {
        int k{};
        Vec3 gradient[3], leg[2];
        double value{};
    };
    struct Edge
    {
        int i{}, j{};
        double target{};
        Vec3 r;
        double diag = 0, lambda = 0, residual = 0, direction = 0, product = 0;
        std::optional<std::size_t> bend{};
    };
    template <class Visit>
    void gradients(const Edge& e, Visit visit) const
    {
        if (e.bend)
        {
            const auto& b = bends_[*e.bend];
            visit(e.i, b.gradient[0]);
            visit(e.j, b.gradient[1]);
            visit(b.k, b.gradient[2]);
        }
        else
        {
            visit(e.i, e.r);
            visit(e.j, e.r * -1.);
        }
    }
    std::map<int, double> targets_, angle_targets_;
    std::vector<Bend> bends_;
    double scale_, cap_, tol_;
    int projections_, trials_;
    std::uint64_t revision_ = 0;
    std::vector<Edge> edges_;
    std::vector<int> ends_, mobile_;
    std::vector<Vec3> x_, origin_, force_, step_, reaction_, work_;
    std::vector<std::array<ImageInt, 3>> images_;
    std::optional<double> previous_energy_;
    double max_force_ = 0, slope_ = 0, fixed_residual_ = 0;
    bool project(const Box& box, bool tangent);
    bool project_group(std::span<Edge> group, const Box& box, bool tangent);
    bool measure(std::span<Edge> group, const Box& box, bool tangent);
    void correct(std::span<const Edge> group);
    [[nodiscard]] double gram(const Edge& a, const Edge& b) const;
    double write_reactions(Frame& f);
    bool solve(std::span<Edge> edges);
    void search(const LaunchContext& ctx);
};

/// @brief Require both constraint feasibility and tangent stationarity.
class DistanceConverged final : public Criterion
{
  public:
    /// @brief Set simultaneous stopping thresholds.
    /// @param force Maximum atomic projected force norm [force].
    /// @param tolerance Maximum fractional distance error and absolute angle error [rad].
    explicit DistanceConverged(double force, double tolerance = 1e-12);

    /// @brief Stationarity threshold.
    /// @return Maximum projected force norm per mobile atom [force].
    [[nodiscard]] double force() const { return thresholds_.force; }
    /// @brief Feasibility threshold.
    /// @return Maximum fractional length error and absolute angle error [rad].
    [[nodiscard]] double tolerance() const { return thresholds_.tolerance; }

    /// @brief Convergence requirement.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    /// @brief Driver stop reason.
    /// @return Stable identifier.
    [[nodiscard]] std::string name() const override { return "distance_converged"; }
    /// @brief Verdict-only criterion.
    void launch(const LaunchContext& /*ctx*/) override {}
    /// @brief Judge the published metrics.
    /// @param state Completed iteration.
    /// @return Converged when both bounds hold.
    Verdict verdict(const LoopState& state) override;

  private:
    ATV::minimizer::internal::DistanceThresholds thresholds_;
};
} // namespace ATV::cpu::minimizer
