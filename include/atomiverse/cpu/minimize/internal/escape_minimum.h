#pragma once
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::minimizer::internal
{
struct EscapeMinimum final : Criterion
{
    explicit EscapeMinimum(BigInt count, const Frame& start)
        : remaining(count), previous(start.meta.get(kEnergy)), valley(std::size_t{3} * start.nlocal())
    {
    }
    [[nodiscard]] std::string name() const override { return "escape_minimum"; }
    void launch(const LaunchContext& /*ctx*/) override {}
    Verdict verdict(const LoopState& state) override;
    BigInt remaining;
    double previous;
    bool rising = false, descending = false;
    std::vector<StorageReal> valley;
};
} // namespace ATV::cpu::minimizer::internal
