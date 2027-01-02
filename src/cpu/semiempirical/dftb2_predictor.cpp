/// @file src/cpu/semiempirical/dftb2_predictor.cpp
/// @brief DFTB2 charge and spin prediction and correction with Kolafa's ASPC scheme.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/electronic/aspc_predictor.h"

namespace ATV::cpu::semiempirical
{
void DFTB2::set_predictor(int order)
{
    if (range_separation_)
        throw std::invalid_argument("LC-DFTB requires density mixing without a charge predictor");
    if (order < 0)
        throw std::invalid_argument("ASPC order must be non-negative");
    const bool changed = predictor_order() != order;
    workspace_->weights = electronic::kolafa_aspc_weights(order + 2);
    if (changed)
        invalidate_results();
    reset_predictor();
    workspace_->prepare_predictor();
}

std::optional<int> DFTB2::predictor_order() const
{
    const auto& weights = workspace_->weights;
    return weights.empty() ? std::nullopt : std::optional<int>(static_cast<int>(weights.size()) - 2);
}

void DFTB2::reset_predictor() { workspace_->recorded = workspace_->next = 0; }

void DFTB2::Workspace::predict()
{
    const auto depth = weights.size();
    const auto size = prediction.size();
    std::ranges::fill(prediction, 0.0);
    auto slot = next;
    for (double weight : weights)
    {
        slot = (slot + depth - 1) % depth;
        const auto* snapshot = history.data() + slot * size;
        for (std::size_t i = 0; i < size; ++i)
            prediction[i] += weight * snapshot[i];
    }
}

void DFTB2::Workspace::accept(const std::vector<double>& atomic_dq, const std::vector<double>& spins)
{
    const auto& dq = owner->shell_resolved_scc_ ? shell_dq : atomic_dq;
    std::ranges::copy(dq, accepted.begin());
    auto spin = accepted.begin() + static_cast<std::ptrdiff_t>(dq.size());
    if (spins.empty())
    {
        std::fill(spin, accepted.end(), 0.0);
    }
    else
    {
        std::ranges::copy(spins, spin);
    }
}

void DFTB2::Workspace::record(bool predicted)
{
    const auto depth = weights.size();
    const auto size = prediction.size();
    auto* dest = history.data() + next * size;
    if (predicted)
    {
        // Kolafa corrector, depth = K + 2. Blend directly into the ring.
        const double scf = static_cast<double>(depth) / (2 * depth - 1);
        const double pred = static_cast<double>(depth - 1) / (2 * depth - 1);
        for (std::size_t i = 0; i < size; ++i)
            dest[i] = scf * accepted[i] + pred * prediction[i];
    }
    else
    {
        std::ranges::copy(accepted, dest);
        ++recorded;
    }
    next = (next + 1) % depth;
}

} // namespace ATV::cpu::semiempirical
