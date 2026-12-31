#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_IP_HD __host__ __device__
#else
#define ATV_IP_HD
#endif

namespace ATV::scf::internal
{

/// One-hole rows followed by ordered (a,j,k) rows with at least one core hole.
/// For each a, the first c rows of the hole square are full, the rest width c.
class IpAdcSpace
{
  public:
    struct Double
    {
        int a, j, k;
    };

    IpAdcSpace(int occupied, int virtuals, int core) : occupied_(occupied), core_(core)
    {
        if (core < 1 || core > occupied || virtuals < 1)
            throw std::invalid_argument("IP-ADC requires 1 <= core <= occupied and virtual orbitals");
        const std::int64_t pairs = (2LL * occupied - core) * core;
        if (pairs > (std::numeric_limits<int>::max() - core) / virtuals)
            throw std::overflow_error("IP-ADC dimension exceeds integer range");
        pairs_ = static_cast<int>(pairs);
        dimension_ = core + virtuals * pairs_;
    }

    // Allow numerical noise near zero in real ADC eigenvalues [Ha].
    ATV_IP_HD static constexpr bool eligible_root(double energy) { return energy > -1e-6; }

    [[nodiscard]] ATV_IP_HD int core() const { return core_; }
    [[nodiscard]] ATV_IP_HD int occupied() const { return occupied_; }
    [[nodiscard]] ATV_IP_HD int dimension() const { return dimension_; }

    [[nodiscard]] ATV_IP_HD int index(int a, int j, int k) const
    {
        return core_ + a * pairs_ + (j < core_ ? j * occupied_ : (occupied_ + (j - core_)) * core_) + k;
    }

    [[nodiscard]] ATV_IP_HD Double unpack(int row) const
    {
        const int a = (row - core_) / pairs_;
        const int p = (row - core_) % pairs_;
        const int tail = p - core_ * occupied_;
        if (tail < 0)
            return {a, p / occupied_, p % occupied_};
        return {a, core_ + tail / core_, tail % core_};
    }

  private:
    int occupied_, core_, pairs_, dimension_;
};

} // namespace ATV::scf::internal
#undef ATV_IP_HD
