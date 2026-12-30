/// @file One-center electrostatic and exchange-correlation tables.
#pragma once

#include "atomiverse/cpu/gpw/gapw_augmentation.h"
#include "atomiverse/cpu/gpw/internal/gapw_xc.h"
#include <optional>
#include <span>

namespace ATV::cpu::gpw::internal
{
struct GapwLocal
{
    struct Channel;
    int count;
    std::vector<Channel> channels;
    std::unique_ptr<const GapwXc> xc;

    /// No term selection prepares both operators for self consistency.
    GapwLocal(const GapwKind& kind, int points, std::optional<GapwTerm> term = std::nullopt);
    ~GapwLocal();
    GapwCenter hartree(std::span<const double> h, std::span<const double> s, std::vector<double>& scratch,
                       std::span<double> q = {}, std::span<double> vh = {}, std::span<double> vs = {}) const;
    void add_grid_adjoint(std::span<const double> dual, std::span<double> vh, std::span<double> vs) const;
};
} // namespace ATV::cpu::gpw::internal
