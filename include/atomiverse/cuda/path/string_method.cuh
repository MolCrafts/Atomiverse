#pragma once
#include "atomiverse/cpu/path/string_method.h"
namespace ATV::cuda::path {
/// @brief Fixed-image CUDA string on native double-well or single-particle Müller–Brown surfaces.
class StringMethod final : private cpu::path::StringMethod {
    using Base = cpu::path::StringMethod;

  public:
    using Base::Base;
    using Base::converged;
    using Base::energy;
    using Base::f_tol;
    using Base::image;
    using Base::max_energy;
    using Base::max_iter;
    using Base::n_images;
    using Base::projected_force;
    using Base::step;
    using Base::use_double_well;
    using Base::use_muller_brown;
    /// @brief Relax the complete band with FP64 device arithmetic.
    /// @param start Fixed first image and template.
    /// @param end Fixed last image in matching atom order and units.
    /// @return Number of completed updates.
    int run(const cpu::Frame& start, const cpu::Frame& end);
};
} // namespace ATV::cuda::path
