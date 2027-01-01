/// @file cpu/path/irc.h
/// @brief Intrinsic reaction coordinate — CPU.
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "atomiverse/cpu/path/internal/static_forces.h"

namespace ATV::cpu
{
namespace vib
{
struct HessianResult;
}
namespace path
{

/// @brief Intrinsic reaction coordinate of all atoms from a first-order saddle.
///
/// The path is the steepest descent in mass-weighted coordinates
/// \(q_i=\sqrt{m_i}\,x_i\), followed to both sides of the saddle. Each step is
/// the constrained optimization of Gonzalez and Schlegel, J. Chem. Phys. 90,
/// 2154 (1989) and J. Phys. Chem. 94, 5523 (1990): the energy is minimized on
/// the sphere of radius step/2 around the point step/2 down the gradient, so
/// the gradients at both ends of the step are tangents of one arc.
///
/// Mount the forces with `set_evaluator` and any neighbor list with
/// `set_neighbor`. Rows with `atoms.fixed` do not move. Distances along the
/// path are in length·mass^(1/2) of the run's units.
class Irc : private internal::StaticForces
{
  public:
    /// @brief Configure both branches.
    /// @param step Longest step along the path [length·mass^(1/2)].
    /// @param max_steps Most steps per branch.
    /// @param f_tol Largest atomic force at which a branch ends [force].
    /// @param kick Displacement along the mode away from the saddle
    ///        [length·mass^(1/2)].
    explicit Irc(double step = 0.01, BigInt max_steps = 500, double f_tol = 1e-3, double kick = 0.05);

    using StaticForces::add_criterion;
    using StaticForces::set_evaluator;
    using StaticForces::set_evaluator_ref;
    using StaticForces::set_neighbor;
    using StaticForces::set_neighbor_ref;
    using StaticForces::set_units;

    /// @brief Follow both signs of a given mode.
    /// @param saddle Geometry and masses of the saddle point, left unchanged.
    /// @param mode Mass-weighted direction of any length, xyz of each atom in
    ///        turn (3N numbers). The energy must fall along both signs.
    void run(const cpu::Frame& saddle, std::span<const double> mode);
    /// @brief Follow both signs of the imaginary mode of a frequency run.
    /// @param saddle Geometry and masses of the saddle point, left unchanged.
    /// @param hessian Result at this geometry, with one imaginary mode.
    void run(const cpu::Frame& saddle, const vib::HessianResult& hessian);

    /// @brief Read the energy of the saddle point.
    /// @return Energy in frame units.
    double saddle_energy() const { return result_().energy; }

    /// @brief Read the forward energies.
    /// @return Energies in frame units starting at the kick, valid until rerun.
    const std::vector<double>& forward_energies() const { return result_().forward.energies; }
    /// @brief Read the forward reaction coordinate.
    /// @return Path length from the saddle at each image [length·mass^(1/2)].
    const std::vector<double>& forward_coordinates() const { return result_().forward.coordinates; }
    /// @brief Read the forward endpoint.
    /// @return Last energy in frame units.
    double forward_final_energy() const { return forward_energies().back(); }
    /// @brief Read the largest force at the forward endpoint.
    /// @return Largest atomic force magnitude in frame units.
    double forward_final_max_force() const { return result_().forward.max_force; }
    /// @brief Count forward updates.
    /// @return Completed moves excluding the kick.
    BigInt forward_updates() const { return std::ssize(forward_energies()) - 1; }
    /// @brief Check the forward stop condition.
    /// @return True for force convergence, false for budget exhaustion.
    bool forward_converged() const { return result_().forward.converged; }
    /// @brief Copy an evaluated forward image.
    /// @param i Zero-based sample index.
    /// @param out Destination with coordinates, energy and forces in frame units.
    void forward_image(BigInt i, cpu::Frame& out) const { image_(result_().forward, i, out); }

    /// @brief Read the backward energies.
    /// @return Energies in frame units starting at the kick, valid until rerun.
    const std::vector<double>& backward_energies() const { return result_().backward.energies; }
    /// @brief Read the backward reaction coordinate.
    /// @return Path length from the saddle at each image [length·mass^(1/2)].
    const std::vector<double>& backward_coordinates() const { return result_().backward.coordinates; }
    /// @brief Read the backward endpoint.
    /// @return Last energy in frame units.
    double backward_final_energy() const { return backward_energies().back(); }
    /// @brief Read the largest force at the backward endpoint.
    /// @return Largest atomic force magnitude in frame units.
    double backward_final_max_force() const { return result_().backward.max_force; }
    /// @brief Count backward updates.
    /// @return Completed moves excluding the kick.
    BigInt backward_updates() const { return std::ssize(backward_energies()) - 1; }
    /// @brief Check the backward stop condition.
    /// @return True for force convergence, false for budget exhaustion.
    bool backward_converged() const { return result_().backward.converged; }
    /// @brief Copy an evaluated backward image.
    /// @param i Zero-based sample index.
    /// @param out Destination with coordinates, energy and forces in frame units.
    void backward_image(BigInt i, cpu::Frame& out) const { image_(result_().backward, i, out); }

  private:
    struct Branch
    {
        std::vector<double> energies, coordinates;
        std::vector<double> samples;      ///< x, y, z, fx, fy, fz columns per image.
        std::vector<StorageReal> charges; ///< One column per image when the evaluator updates charges.
        double max_force = 0;
        bool converged = false;
    };
    struct Result
    {
        cpu::Frame saddle;
        double energy = 0;
        Branch forward, backward;
    };
    class Path;
    void install_defaults() override;
    const Result& result_() const;
    void image_(const Branch& /*branch*/, BigInt /*i*/, cpu::Frame& /*out*/) const;

    double step_, f_tol_, kick_;
    BigInt max_steps_;
    std::shared_ptr<const Result> result_data_;
};

} // namespace path
} // namespace ATV::cpu
