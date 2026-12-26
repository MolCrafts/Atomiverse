#pragma once
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {
namespace minimizer {
class Minimize;
}
/// @brief Require the configurational pressure to reach a target in a cell run.
class PressureConverged final : public Criterion {
  public:
    /// @brief Set the target and convergence tolerance.
    /// @param target Target in run pressure units.
    /// @param tolerance Absolute tolerance in run pressure units (default 1e-5 eV/Å³).
    explicit PressureConverged(double target = 0,
                               double tolerance = units::kStyleDefault)
        : target_(target), tolerance_(tolerance) {
        if (!std::isfinite(target) || !std::isfinite(tolerance)
            || !(tolerance > 0 || tolerance == units::kStyleDefault))
            throw std::invalid_argument("PressureConverged requires finite "
                                        "target and positive tolerance");
    }
    std::string name() const override { return "pressure_converged"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState&) override {
        throw std::logic_error(
            "PressureConverged requires CUDA cell relaxation");
    }

  private:
    friend class minimizer::Minimize;
    double target_, tolerance_;
};

/// @brief Require selected diagonal pressures to reach a common target.
class StressConverged final : public Criterion {
  public:
    /// @brief Set the target and convergence tolerance.
    /// @param target Target in run pressure units.
    /// @param tolerance Absolute tolerance in run pressure units (default 1e-4 eV/Å³).
    /// @param x Check xx.
    /// @param y Check yy.
    /// @param z Check zz.
    explicit StressConverged(double target = 0,
                             double tolerance = units::kStyleDefault,
                             bool x = true, bool y = true, bool z = true)
        : target_(target), tolerance_(tolerance), axes_{x, y, z} {
        if (!std::isfinite(target) || !std::isfinite(tolerance)
            || !(tolerance > 0 || tolerance == units::kStyleDefault)
            || !(x || y || z))
            throw std::invalid_argument(
                "StressConverged requires finite target, positive tolerance "
                "and at least one axis");
    }
    std::string name() const override { return "stress_converged"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState&) override {
        throw std::logic_error("StressConverged requires CUDA cell relaxation");
    }

  private:
    friend class minimizer::Minimize;
    double target_, tolerance_;
    bool axes_[3];
};

namespace minimizer {
namespace internal {
enum class CellMode { iso, aniso, joint };
struct CellRule {
    enum Kind { pressure, stress, force } kind;
    double target, tolerance;
    bool axes[3]{};
    double max_force{}, rms_force{}, max_disp{}, rms_disp{}, energy{};
};
struct CellState;
struct CellRun {
    std::vector<CellRule> rules;
    CellState* device = nullptr;
    double pressure = 0, residual = 0;
    ConvergenceMetrics metrics{};
    BigInt steps = 0;
    const StopOnNaN* guard = nullptr;
    Verdict verdict = Verdict::Continue;
};
template <CellMode>
struct CellOptions {};
template <>
struct CellOptions<CellMode::aniso> {
    bool relax_x = true, relax_y = true, relax_z = true; ///< Active edges.
};
template <>
struct CellOptions<CellMode::joint> {
    double atom_step =
        0.01; ///< Maximum atomic step before scaling [run length].
};
} // namespace internal
/// @brief Affine cell relaxation driven by the configurational virial.
template <internal::CellMode mode>
class CellRelax final : public Optimizer, public internal::CellOptions<mode> {
    using Mode = internal::CellMode;

  public:
    double P_target;         ///< Target pressure [run pressure].
    double alpha0 = 0.05;    ///< Dimensionless strain gain.
    double max_scale = 0.05; ///< Maximum fractional edge change.
    double bulk_mod =
        units::kStyleDefault; ///< Modulus [run pressure], default 1 eV/Å³.
    /// @brief Set target and step size.
    /// @param target Target in run pressure units.
    /// @param step Dimensionless gain or joint atomic step [run length].
    explicit CellRelax(double target = 0,
                       double step = mode == Mode::joint ? 0.01 : 0.05)
        : P_target(target) {
        if (!std::isfinite(target) || !std::isfinite(step) || step <= 0)
            throw std::invalid_argument("Cell relaxation requires finite "
                                        "pressure and positive finite step");
        if constexpr (mode == Mode::joint)
            this->atom_step = step;
        else
            alpha0 = step;
    }
    std::string name() const override {
        return mode == Mode::iso     ? "isotropic_cell_relax"
               : mode == Mode::joint ? "joint_isotropic_relax"
                                     : "anisotropic_cell_relax";
    }
    bool graph_capturable() const override { return true; }
    bool requires_system_stress() const override { return true; }
    EvaluationDemand demand() const override { return {true, true, 1}; }
    bool changes_box(int stage) const override {
        return stage == slot_of(ATV::minimizer::Phase::line_search);
    }
    std::vector<DefaultBinding> default_bindings() const override {
        using Phase = ATV::minimizer::Phase;
        return {make_binding(Phase::search_direction, 0),
                make_binding(Phase::line_search, 0),
                make_binding(Phase::convergence_check, 0)};
    }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    /// @brief Read the pressure after retrieval.
    /// @return Final mean pressure in run pressure units.
    double pressure() const { return run_.pressure; }
    /// @brief Read the error relative to P_target.
    /// @return Largest active pressure error in run pressure units.
    double pressure_residual() const { return run_.residual; }
    /// @brief Read the maximum atomic force.
    /// @return Largest final force norm in run force units.
    double max_force() const { return run_.metrics.max_force; }

  private:
    friend class Minimize;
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
