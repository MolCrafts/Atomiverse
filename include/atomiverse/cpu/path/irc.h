/// @file cpu/path/irc.h
/// @brief Intrinsic reaction coordinate (Fukui) — CPU.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Fukui IRC from a first-order saddle (1-particle / few-atom Frames).
/// Only the first particle moves. Its mass is taken as one.
class Irc {
  public:
    /// @brief Maximum SD step [coord units].
    double step = 0.01;
    /// @brief Max steps per branch.
    BigInt max_steps = 500;
    /// @brief Stop when |F| < f_tol.
    double f_tol = 1e-3;
    /// @brief Initial displacement along mode [coord].
    double kick = 0.05;

    /// @brief Configure both branches.
    /// @param step Maximum SD step [coord units].
    /// @param max_steps Max steps per branch.
    /// @param f_tol Force magnitude stop threshold.
    /// @param kick Initial displacement along mode [coord].
    explicit Irc(double step = 0.01, BigInt max_steps = 500,
                 double f_tol = 1e-3, double kick = 0.05);

    /// @brief Evaluator writing energy and Cartesian forces in frame units.
    using ForceFn = std::function<void(cpu::Frame&)>;
    /// @brief Select a native evaluator.
    /// @param fn Function evaluated at each sample.
    void set_force_fn(ForceFn fn);
    /// @brief Select the dimensionless one-particle Müller–Brown surface.
    void use_muller_brown();
    /// @brief Follow both signs of a normalized planar mode.
    /// @param saddle Initial coordinates in length units, left unchanged.
    /// @param mode_x Dimensionless x component.
    /// @param mode_y Dimensionless y component.
    void run(const cpu::Frame& saddle, double mode_x = 0.0,
             double mode_y = 1.0);

    /// @brief Read the forward energy history.
    /// @return Energies in frame units starting at the kick, valid until rerun.
    const std::vector<double>& forward_energies() const {
        return result_().forward.energies;
    }
    /// @brief Read the forward endpoint.
    /// @return Last energy in frame units.
    double forward_final_energy() const { return forward_energies().back(); }
    /// @brief Read the forward endpoint force magnitude.
    /// @return First particle force norm in frame force units.
    double forward_final_force_norm() const {
        return result_().forward.final_force_norm;
    }
    /// @brief Count forward updates.
    /// @return Completed moves excluding the kick.
    BigInt forward_updates() const { return forward_energies().size() - 1; }
    /// @brief Check the forward stop condition.
    /// @return True for force convergence, false for budget exhaustion.
    bool forward_converged() const { return result_().forward.converged; }
    /// @brief Copy an evaluated forward image.
    /// @param i Zero-based sample index.
    /// @param out Destination with coordinates, energy and forces in frame units.
    void forward_image(BigInt i, cpu::Frame& out) const {
        image_(result_().forward, i, out);
    }

    /// @brief Read the backward energy history.
    /// @return Energies in frame units starting at the kick, valid until rerun.
    const std::vector<double>& backward_energies() const {
        return result_().backward.energies;
    }
    /// @brief Read the backward endpoint.
    /// @return Last energy in frame units.
    double backward_final_energy() const { return backward_energies().back(); }
    /// @brief Read the backward endpoint force magnitude.
    /// @return First particle force norm in frame force units.
    double backward_final_force_norm() const {
        return result_().backward.final_force_norm;
    }
    /// @brief Count backward updates.
    /// @return Completed moves excluding the kick.
    BigInt backward_updates() const { return backward_energies().size() - 1; }
    /// @brief Check the backward stop condition.
    /// @return True for force convergence, false for budget exhaustion.
    bool backward_converged() const { return result_().backward.converged; }
    /// @brief Copy an evaluated backward image.
    /// @param i Zero-based sample index.
    /// @param out Destination with coordinates, energy and forces in frame units.
    void backward_image(BigInt i, cpu::Frame& out) const {
        image_(result_().backward, i, out);
    }

  private:
    struct Branch {
        std::vector<double> energies;
        std::vector<std::array<double, 6>> samples;
        double final_force_norm = 0;
        bool converged = false;
    };
    struct Result {
        cpu::Frame saddle;
        Branch forward, backward;
    };
    void validate_() const;
    const Result& result_() const;
    void image_(const Branch&, BigInt, cpu::Frame&) const;
    void branch_(cpu::Frame f, double mx, double my, Branch& branch) const;
    ForceFn force_;
    std::shared_ptr<const Result> result_data_;
};

} // namespace path
} // namespace cpu
} // namespace ATV
