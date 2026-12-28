#pragma once
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include <vector>

namespace ATV::cpu::path
{
class SaddleConverged;
/// @brief Trust-region search for a first-order saddle on free Cartesian axes.
/// Use atoms.fixed for whole atoms or fixed_axes (integer tag, fixed_x, fixed_y, fixed_z)
/// with one for each frozen axis. Coordinates are packed in atom then xyz order.
/// Mount the forces with `set_evaluator` and any neighbor list with
/// `set_neighbor`.
class EigenvectorFollowing : private internal::StaticForces
{
  public:
    /// @brief Configure the finite differences, step bounds and saddle test.
    /// @param displacement Outer probe distance [length].
    /// @param radius Initial Euclidean step bound [length].
    /// @param max_radius Maximum step bound [length].
    /// @param gradient_tol Free gradient norm limit [force].
    /// @param curvature_tol Negative curvature magnitude threshold [force/length].
    /// @param initial_mode Zero-based ascending eigenvalue ordinal at the start.
    explicit EigenvectorFollowing(double displacement = 1e-3, double radius = .1, double max_radius = .5,
                                  double gradient_tol = 1e-8, double curvature_tol = 1e-8, int initial_mode = 0);

    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;

    /// @brief Search and certify the last accepted point, including on budget exit.
    /// @param frame Physical geometry, energy and forces including reactions.
    /// @param max_iter Maximum accepted moves (zero evaluates only).
    /// @return Number of accepted moves.
    BigInt run(Frame& frame, BigInt max_iter);
    /// @brief Search with an explicit index-one criterion.
    /// @param frame Physical geometry and results in run units.
    /// @param max_iter Accepted move budget [count].
    /// @param criterion Saddle test observing this search.
    /// @return Accepted moves [count].
    BigInt run(Frame& frame, BigInt max_iter, SaddleConverged& criterion);
    /// @brief Saddle test. @return True for a stationary index-one saddle on the followed mode.
    [[nodiscard]] bool converged() const { return converged_; }
    /// @brief Search progress. @return Number of accepted moves.
    [[nodiscard]] BigInt iterations() const { return iterations_; }
    /// @brief Model failures. @return Number of rejected moves.
    [[nodiscard]] BigInt rejections() const { return rejections_; }
    /// @brief Free gradient. @return Euclidean norm [force].
    [[nodiscard]] double gradient_norm() const { return gradient_norm_; }
    /// @brief Followed direction. @return Rayleigh quotient [force/length].
    [[nodiscard]] double curvature() const { return curvature_; }
    /// @brief Free Cartesian Hessian. @return Ascending eigenvalues [force/length].
    [[nodiscard]] const std::vector<double>& spectrum() const { return spectrum_; }
    /// @brief Tracked mode. @return Unit vector in free coordinate order.
    [[nodiscard]] const std::vector<double>& mode() const { return mode_; }

  private:
    friend class SaddleConverged;
    class Step;
    double h_, radius_, max_radius_, gradient_tol_, curvature_tol_;
    int initial_mode_;
    bool converged_ = false;
    BigInt iterations_ = 0, rejections_ = 0;
    double gradient_norm_ = 0, curvature_ = 0;
    std::vector<double> spectrum_, mode_;
};

/// @brief Certify stationarity and one instability along the followed mode.
class SaddleConverged final : public Criterion
{
    friend class EigenvectorFollowing;
    const EigenvectorFollowing& search;

  public:
    /// @brief Borrow a search and its gradient and curvature tolerances.
    /// @param owner Search that outlives this criterion.
    explicit SaddleConverged(const EigenvectorFollowing& owner) : search(owner) {}
    /// @brief Identify the stop reason. @return Criterion name.
    [[nodiscard]] std::string name() const override { return "index_one_saddle"; }
    /// @brief Require this test for convergence. @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    /// @brief No phase work. @param ctx Driver launch context.
    void launch(const LaunchContext& /*ctx*/) override {}
    /// @brief Check the accepted geometry. @param state Loop state.
    /// @return Converged, stop at a wrong stationary point, or continue.
    Verdict verdict(const LoopState& state) override;
};
} // namespace ATV::cpu::path
