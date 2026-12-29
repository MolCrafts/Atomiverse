#pragma once
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace ATV::cuda
{
namespace minimizer
{
class Minimize;
}
/// @brief Require the configurational pressure to reach a target in a cell run.
class PressureConverged final : public Criterion
{
  public:
    /// @brief Set the target and convergence tolerance.
    /// @param target Target in run pressure units.
    /// @param tolerance Absolute tolerance in run pressure units (default 1e-5 eV/Å³).
    explicit PressureConverged(double target = 0, double tolerance = units::kStyleDefault)
        : target_(target), tolerance_(tolerance)
    {
        if (!std::isfinite(target) || !std::isfinite(tolerance) ||
            !(tolerance > 0 || tolerance == units::kStyleDefault))
        {
            throw std::invalid_argument("PressureConverged requires finite "
                                        "target and positive tolerance");
        }
    }
    [[nodiscard]] std::string name() const override { return "pressure_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState& /*state*/) override
    {
        throw std::logic_error("PressureConverged requires CUDA cell relaxation");
    }

  private:
    friend class minimizer::Minimize;
    double target_, tolerance_;
};

/// @brief Require selected diagonal pressures to reach a common target.
class StressConverged final : public Criterion
{
  public:
    /// @brief Set the target and convergence tolerance.
    /// @param target Target in run pressure units.
    /// @param tolerance Absolute tolerance in run pressure units (default 1e-4 eV/Å³).
    /// @param x Check xx.
    /// @param y Check yy.
    /// @param z Check zz.
    explicit StressConverged(double target = 0, double tolerance = units::kStyleDefault, bool x = true, bool y = true,
                             bool z = true)
        : target_(target), tolerance_(tolerance), axes_{x, y, z}
    {
        if (!std::isfinite(target) || !std::isfinite(tolerance) ||
            !(tolerance > 0 || tolerance == units::kStyleDefault) || !(x || y || z))
        {
            throw std::invalid_argument("StressConverged requires finite target, positive tolerance "
                                        "and at least one axis");
        }
    }
    [[nodiscard]] std::string name() const override { return "stress_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState& /*state*/) override
    {
        throw std::logic_error("StressConverged requires CUDA cell relaxation");
    }

  private:
    friend class minimizer::Minimize;
    double target_, tolerance_;
    // NOLINTNEXTLINE(modernize-use-default-member-init,cppcoreguidelines-use-default-member-init): set from arguments.
    bool axes_[3];
};

namespace minimizer
{
namespace internal
{
enum class CellMode
{
    iso,
    aniso,
    joint
};
struct CellState;
struct CellRule
{
    double target = 0, tolerance = 0;
    bool axes[3]{}; // No axes selects the mean pressure.
    Criterion::DevicePolicy bind(const CellState* state) const;
};
struct CellRun
{
    CellState* device = nullptr;
    double pressure = 0, residual = 0;
    ConvergenceMetrics metrics{};
    bool stop_on_nan = false;
};
} // namespace internal
/// @brief Affine cell relaxation driven by the configurational virial.
template <internal::CellMode mode>
class CellRelax final : public Optimizer
{
    using Mode = internal::CellMode;

  public:
    /// @brief Set target and step size.
    /// @param target Target in run pressure units.
    /// @param step Dimensionless gain or joint atomic step [run length].
    // NOLINTNEXTLINE(modernize-avoid-c-style-cast): the default argument has no cast.
    explicit CellRelax(double target = 0, double step = mode == Mode::joint ? 0.01 : 0.05) : P_target_(target)
    {
        ATV::minimizer::internal::require_target_pressure(kName, target);
        if constexpr (mode == Mode::joint)
        {
            ATV::minimizer::internal::require_atom_step(kName, step);
            atom_step_ = step;
        }
        else
        {
            set_cell_step(step);
        }
    }

    /// @brief Choose the cell step s − 1 = alpha0 (P − P_target) / bulk_mod, capped at max_scale.
    /// @param alpha0 Strain gain (dimensionless, > 0; zero keeps the cell of a joint relaxation).
    /// @param max_scale Cap on |s − 1| of an edge (dimensionless, in [0, 1)).
    /// @param bulk_mod Soft bulk modulus [run pressure] (> 0); empty is 1 eV/Å³.
    /// @throws std::invalid_argument when a value is out of range.
    void set_cell_step(double alpha0, double max_scale = 0.05, std::optional<double> bulk_mod = {})
    {
        ATV::minimizer::internal::require_cell_step(kName, alpha0, max_scale, bulk_mod, mode == Mode::joint);
        alpha0_ = alpha0;
        max_scale_ = max_scale;
        bulk_mod_ = bulk_mod;
    }
    /// @brief Choose the orthorhombic edges that may change.
    /// @param x Relax the x edge.
    /// @param y Relax the y edge.
    /// @param z Relax the z edge.
    /// @throws std::invalid_argument when every edge is frozen.
    void set_relaxed_axes(bool x, bool y, bool z)
        requires(mode == Mode::aniso)
    {
        if (!x && !y && !z)
            throw std::invalid_argument("AnisotropicCellRelax: relax at least one axis");
        relaxed_axes_ = {x, y, z};
    }

    /// @return Target pressure [run pressure].
    [[nodiscard]] double P_target() const { return P_target_; }
    /// @return Strain gain (dimensionless).
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @return Cap on |s − 1| of an edge (dimensionless).
    [[nodiscard]] double max_scale() const { return max_scale_; }
    /// @return Soft bulk modulus [run pressure]; empty means 1 eV/Å³.
    [[nodiscard]] std::optional<double> bulk_mod() const { return bulk_mod_; }
    /// @return Edges that may change, in x, y, z order.
    [[nodiscard]] const std::array<bool, 3>& relaxed_axes() const
        requires(mode == Mode::aniso)
    {
        return relaxed_axes_;
    }
    /// @return Largest atom step before scaling [run length].
    [[nodiscard]] double atom_step() const
        requires(mode == Mode::joint)
    {
        return atom_step_;
    }

    [[nodiscard]] std::string name() const override
    {
        return mode == Mode::iso     ? "isotropic_cell_relax"
               : mode == Mode::joint ? "joint_isotropic_relax"
                                     : "anisotropic_cell_relax";
    }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] EvaluationDemand demand() const override { return {true, true, 1}; }
    [[nodiscard]] bool changes_box(int stage) const override
    {
        return stage == slot_of(ATV::minimizer::Phase::line_search);
    }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        using ATV::minimizer::Phase;
        return {make_binding(Phase::search_direction, 0), make_binding(Phase::line_search, 0),
                make_binding(Phase::convergence_check, 0)};
    }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    /// @brief Read the pressure after retrieval.
    /// @return Final mean pressure in run pressure units.
    [[nodiscard]] double pressure() const { return run_.pressure; }
    /// @brief Read the error relative to P_target().
    /// @return Largest active pressure error in run pressure units.
    [[nodiscard]] double pressure_residual() const { return run_.residual; }
    /// @brief Read the maximum atomic force.
    /// @return Largest final force norm in run force units.
    [[nodiscard]] double max_force() const { return run_.metrics.max_force; }

  private:
    friend class Minimize;
    static constexpr const char* kName = mode == Mode::iso     ? "IsotropicCellRelax"
                                         : mode == Mode::joint ? "JointIsotropicRelax"
                                                               : "AnisotropicCellRelax";
    double P_target_;
    double alpha0_ = 0.05;
    double max_scale_ = 0.05;
    std::optional<double> bulk_mod_;
    std::array<bool, 3> relaxed_axes_{true, true, true};
    double atom_step_ = 0; // Only the joint relaxation moves atoms.
    internal::CellRun run_;
};
/// @brief Scale all lattice vectors uniformly.
using IsotropicCellRelax = CellRelax<internal::CellMode::iso>;
/// @brief Relax enabled orthorhombic edges independently.
using AnisotropicCellRelax = CellRelax<internal::CellMode::aniso>;
/// @brief Take a normalized force step before isotropic scaling.
using JointIsotropicRelax = CellRelax<internal::CellMode::joint>;
} // namespace minimizer
} // namespace ATV::cuda
