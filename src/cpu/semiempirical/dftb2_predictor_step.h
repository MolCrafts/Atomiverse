/// @file src/cpu/semiempirical/dftb2_predictor_step.h
/// @brief DFTB2 charge prediction and acceptance for one evaluation.
#pragma once

#include "dftb2_workspace.h"

#include <algorithm>
#include <cstddef>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{
// The state vector is [Δq, m] — the same concatenation ChargeMixer mixes,
// so the closed-shell case simply carries a zero spin half.
class DFTB2::PredictorStep
{
  public:
    PredictorStep(Workspace& w, Frame& f, const LaunchContext* mounted, bool history_step)
        : w_(w), n_at_launch_(f.nlocal()), species_(f.span(kAtom_atomic_number))
    {
        const Runtime* host = mounted ? mounted->runtime.exec.runtime : nullptr;
        const auto& prepared = w.spin_species;
        if (!host || prepared.size() != static_cast<std::size_t>(n_at_launch_) ||
            !std::equal(prepared.begin(), prepared.end(), species_.data()))
            w.prepare_spin(f, mounted != nullptr);
        const auto depth = w.weights.size();
        record_ = (depth > 0) && history_step;
        same_identity_ = record_ && (w.recorded > 0) &&
                         w.predictor_species.size() == static_cast<std::size_t>(n_at_launch_) &&
                         std::equal(w.predictor_species.begin(), w.predictor_species.end(), species_.data());
        warm_ = same_identity_ && w.recorded == depth;
        if (warm_)
            w.predict();
    }

    [[nodiscard]] const double* guess() const { return warm_ ? w_.prediction.data() : nullptr; }

    // Keep the accepted predictor input independent of displaced +U probes.
    void accept() const
    {
        if (record_)
            w_.accept(w_.owner->last_dq_, w_.shells ? w_.shell_in : w_.owner->last_spin_);
    }

    // Record the converged state for the next launch. On a warm step the
    // corrector output is what goes in — recording the raw SCC result would
    // throw away the time-reversibility the corrector buys.
    void record() const
    {
        if (record_)
        {
            if (!same_identity_)
            {
                w_.owner->reset_predictor();
                w_.predictor_species.assign(species_.data(), species_.data() + n_at_launch_);
            }
            w_.record(warm_);
        }
    }

  private:
    Workspace& w_;
    int n_at_launch_;
    Span<int> species_;
    bool record_;
    bool same_identity_;
    bool warm_;
};
} // namespace ATV::cpu::semiempirical
