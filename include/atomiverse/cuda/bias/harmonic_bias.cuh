#pragma once

#include <memory>

#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::bias {

/// @brief Harmonic restraint on a tag-selected, aligned Cartesian RMSD.
class HarmonicBias final : public Potential {
  public:
    /// @brief Take ownership of the reference snapshot.
    /// @param cv Equal-weight reference CV with unique tags.
    /// @param k Positive spring constant [eV/Å² in metal units].
    /// @param center Target RMSD [Å].
    HarmonicBias(std::unique_ptr<cpu::bias::RmsdCV> cv, double k,
                 double center);

    /// @brief Identify this evaluator.
    /// @return Stable component name.
    std::string name() const override { return "harmonic_bias"; }
    /// @brief Classify restraint work with other biases.
    /// @return Modify profiling category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    /// @brief Resolve selected rows and upload the centered reference.
    /// @param ctx Device setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Queue the fit, energy and requested forces.
    /// @param ctx Current evaluation context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Read diagnostics after the final evaluation.
    /// @param ctx Synchronized device context.
    void on_retrieve(const BuildContext& ctx) override;
    /// @brief Release device storage.
    /// @param ctx Device teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Read the last retrieved distance.
    /// @return Aligned RMSD [Å].
    double last_cv() const { return last_cv_; }
    /// @brief Read this restraint's energy contribution.
    /// @return Bias energy [eV in metal units].
    double last_bias_energy() const { return last_u_; }

  private:
    std::unique_ptr<cpu::bias::RmsdCV> cv_;
    double k_, center_;
    double last_cv_ = 0, last_u_ = 0;
    double* data_ = nullptr;
    int* rows_ = nullptr;
};

} // namespace ATV::cuda::bias
