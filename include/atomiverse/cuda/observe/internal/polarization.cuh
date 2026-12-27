#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include <cstddef>
#include <map>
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
    Polarization(Polarization&&) noexcept = default;

    // A captured graph retains the destination address. Assignment from
    // either an lvalue or a temporary replaces only the retrieved sample.
    Polarization& operator=(const Polarization& other) noexcept {
        host = other.host;
        return *this;
    }

    void prepare(const BuildContext& ctx, bool require_volume);
    template <class Finish, class Apply = std::nullptr_t>
    const Record<Result>* reduce(const LaunchContext& ctx, Finish finish,
                                 Apply apply = nullptr);
    void retrieve(const BuildContext& ctx);
    void release(const DestroyContext& ctx);

    Result host{};

  private:
    // Each driver captures a stable address and may have a pending sample.
    std::map<const Context*, std::unique_ptr<Record<Result>, FreeDevice>>
        records_;
};
} // namespace ATV::cuda::md::internal
