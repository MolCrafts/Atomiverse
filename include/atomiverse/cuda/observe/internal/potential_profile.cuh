#pragma once

#include "atomiverse/cpu/observe/potential_profile.h"
#include "atomiverse/cuda/component/observer.cuh"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda::md::internal
{

/// Device sampler for a borrowed local Python profile. Only publish after
/// the whole driver has retrieved successfully and the GIL is held again.
class PotentialProfile final : public Observer
{
  public:
    explicit PotentialProfile(cpu::PotentialProfile& result) : result_(result) {}
    [[nodiscard]] std::string name() const override { return result_.name(); }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override { return result_.default_bindings(); }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;
    static void validate_box(const cpu::Frame& frame) { cpu::PotentialProfile::area(frame); }
    void publish(cpu::Frame& frame) const;

  private:
    cpu::PotentialProfile& result_;
    thrust::device_vector<double> rows_;
    thrust::device_vector<unsigned char> scratch_;
    std::vector<double> snapshot_;
};
} // namespace ATV::cuda::md::internal
