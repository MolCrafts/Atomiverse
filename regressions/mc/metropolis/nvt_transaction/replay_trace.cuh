#pragma once

#include <vector>

#include "atomiverse/cuda/component/component.cuh"

struct ReplayTrace final : ATV::cuda::Component {
    struct State {
        double x, energy, pair;
        ATV::ImageInt image;
    };
    std::vector<State> states;
    ATV::BigInt offset = 0;
    std::string name() const override { return "replay_trace"; }
    ATV::Role role() const override {
        return ATV::role_bit(ATV::RoleFlag::FrameImmutable);
    }
    void build(const ATV::cuda::BuildContext&) override;
    void launch(const ATV::cuda::LaunchContext&) override;
    void on_retrieve(const ATV::cuda::BuildContext&) override;
    void destroy(const ATV::cuda::DestroyContext&) override;

  private:
    State* device = nullptr;
};
