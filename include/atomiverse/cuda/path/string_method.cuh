#pragma once
#include "atomiverse/cpu/path/string_method.h"
#include <memory>
namespace ATV::cuda::path {
/// @brief Fixed-image CUDA string on native double-well or single-particle Müller–Brown surfaces.
class StringMethod final : private cpu::path::StringMethod {
    using Base = cpu::path::StringMethod;

    struct Workspace;
    std::shared_ptr<Workspace> workspace_;

    // Keep the retrieved planes intact. Only image() copies the topology.
    std::vector<double> band_;
    int count_ = 0;

  public:
    using Base::Base;
    using Base::converged;
    using Base::f_tol;
    using Base::max_iter;
    using Base::n_images;
    using Base::step;
    using Base::use_double_well;
    using Base::use_muller_brown;
    /// @brief Relax the complete band with FP64 device arithmetic.
    /// @param start Fixed first image and template.
    /// @param end Fixed last image in matching atom order and units.
    /// @return Number of completed updates.
    BigInt run(const cpu::Frame& start, const cpu::Frame& end);
    /// @brief Inspect one final energy.
    /// @param i Zero-based image index.
    /// @return Physical energy in model units.
    double energy(int i) const;
    /// @brief Find the highest final energy.
    /// @return Maximum physical energy in model units.
    double max_energy() const;
    /// @brief Copy one snapshot from the retrieved band.
    /// @param i Zero-based image index.
    /// @param out Destination Frame with physical forces and energy.
    void image(int i, cpu::Frame& out) const;
    /// @brief Read the projection before the last redistribution.
    /// @param i Interior image index starting at one.
    /// @return Atom-major xyz force components in model units.
    std::vector<double> projected_force(int i) const;
};
} // namespace ATV::cuda::path
