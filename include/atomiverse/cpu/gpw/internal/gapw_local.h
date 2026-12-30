/// @file One-center electrostatic and exchange-correlation tables.
#pragma once

#include "atomiverse/cpu/gpw/gapw_augmentation.h"
#include "atomiverse/cpu/gpw/internal/gapw_xc.h"
#include <optional>
#include <span>
#include <stdexcept>

namespace ATV::cpu::gpw::internal
{
class GapwLocal
{
  public:
    [[nodiscard]] int count() const { return count_; }
    [[nodiscard]] const GapwXc& xc() const
    {
        if (!xc_)
            throw std::logic_error("GAPW local basis has no XC tables");
        return *xc_;
    }

    /// No term selection prepares both operators for self consistency.
    GapwLocal(const GapwKind& kind, int points, std::optional<GapwTerm> term = std::nullopt);
    ~GapwLocal();
    GapwCenter hartree(std::span<const double> h, std::span<const double> s, std::vector<double>& scratch,
                       std::span<double> q = {}, std::span<double> vh = {}, std::span<double> vs = {}) const;
    void add_grid_adjoint(std::span<const double> dual, std::span<double> vh, std::span<double> vs) const;

  private:
    struct Channel;
    int count_;
    std::size_t modes_ = 0;
    std::vector<Channel> channels;
    std::unique_ptr<const GapwXc> xc_;
};
} // namespace ATV::cpu::gpw::internal
