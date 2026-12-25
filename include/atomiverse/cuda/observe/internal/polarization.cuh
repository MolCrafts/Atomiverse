#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include <memory>

namespace ATV::cuda::md::internal {
struct FreeDevice {
    void operator()(void* ptr) const noexcept;
};

template <class Result>
struct Record;

// Copies retain the retrieved sample. Only build owns a fresh device workspace.
template <class Result>
class Polarization {
  public:
    Polarization() = default;
    Polarization(const Polarization& other) : host(other.host) {}
    Polarization& operator=(const Polarization& other) {
        if (this != &other) {
            release();
            host = other.host;
        }
        return *this;
    }
    Polarization(Polarization&&) noexcept = default;
    Polarization& operator=(Polarization&&) noexcept = default;

    void prepare(const BuildContext& ctx, bool require_volume);
    template <class Finish>
    const Record<Result>* reduce(const LaunchContext& ctx, Finish finish);
    void retrieve();
    void release();

    Result host{};

  private:
    std::unique_ptr<Record<Result>, FreeDevice> device_;
    std::unique_ptr<void, FreeDevice> partials_;
    int blocks_ = 0;
};
} // namespace ATV::cuda::md::internal
