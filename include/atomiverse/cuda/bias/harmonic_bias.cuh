#pragma once

#include <memory>

#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::bias {
namespace internal {
struct Record;
}

/// @brief Harmonic restraint on a built-in distance, angle or signed dihedral.
/// All selected tags must be unique and locally owned. The displacement
/// from the centre is not wrapped across the torsion branch cut.
class HarmonicBias : public Potential {
  public:
    /// @brief Copy the tagged tuple from a built-in collective variable.
    /// @param cv Owned CPU DistanceCV, AngleCV or DihedralCV.
    /// @param k Positive spring constant [energy / CV unit squared].
    /// @param center Window centre [run length unit or radians].
    HarmonicBias(std::unique_ptr<cpu::bias::CollectiveVariable> cv, double k,
                 double center);

    std::string name() const override { return "harmonic_bias"; }
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext&) override;
    void invalidate_inputs(InputChange, const BuildContext&) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;

    /// @brief Last retrieved collective variable.
    /// @return Distance in run length units or angle in radians.
    double last_cv() const { return last_cv_; }
    /// @brief Last retrieved restraint contribution.
    /// @return Energy in run units.
    double last_bias_energy() const { return last_u_; }

  private:
    internal::Record* record_ = nullptr;
    TagInt tags_[4]{};
    int count_;
    double k_, center_;
    double last_cv_ = 0, last_u_ = 0;
};
} // namespace ATV::cuda::bias
