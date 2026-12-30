/// @file src/cpu/potentials/pim_xl_dipole.cpp
/// @brief Extended-Lagrangian PIM dipoles (iEL/SCF) — warm-started SCC +
///        Niklasson auxiliary propagation (see header for references).
#include "atomiverse/cpu/potentials/pim_xl_dipole.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu
{

PimXlDipole::PimXlDipole(double cutoff, std::vector<double> alpha_by_type, int xl_order)
    : pim_(cutoff, std::move(alpha_by_type)), xl_(xl_order)
{
}

void PimXlDipole::build(const BuildContext& ctx) { pim_.build(ctx); }

void PimXlDipole::reset()
{
    xl_.reset();
    aux_err_ = 0.0;
    last_warm_ = false;
    tags_.clear();
}

bool PimXlDipole::follow_rows_(const Frame& frame)
{
    const int n = frame.nlocal();
    const TagInt* tags = frame.span(kAtom_tag);
    if (std::equal(tags_.begin(), tags_.end(), tags, tags + n))
        return true;
    std::unordered_map<TagInt, int> known;
    for (std::size_t k = 0; k < tags_.size(); ++k)
        known.emplace(tags_[k], history_row_[k]);
    tags_.assign(tags, tags + n);
    history_row_.resize(n);
    bool same = known.size() == static_cast<std::size_t>(n);
    for (int i = 0; same && i < n; ++i)
    {
        const auto it = known.find(tags[i]);
        same = it != known.end();
        if (same)
            history_row_[i] = it->second;
    }
    if (!same)
        std::iota(history_row_.begin(), history_row_.end(), 0);
    return same;
}

void PimXlDipole::launch(const LaunchContext& ctx)
{
    if (ctx.runtime.exec.initializing_forces || ctx.runtime.exec.trial_evaluation)
    {
        // Converge current dipoles without reading or changing the auxiliary
        // trajectory. Atom-count invalidation waits for the next real step.
        aux_err_ = 0.0;
        last_warm_ = false;
        pim_.launch(ctx);
        return;
    }
    const long n = static_cast<long>(ctx.frame.nlocal());
    // The first launch or other atoms (deposition): no history fits, a cold start.
    if (!follow_rows_(ctx.frame))
        xl_.reset();

    aux_err_ = 0.0;
    last_warm_ = false;

    // Warm start: hand the auxiliary dipoles to the SCC as its guess. Keep a
    // copy — `PimInducedDipole::launch` consumes the initial dipoles, and we still
    // need the guess afterwards for the aux-vs-SCC deviation metric.
    std::vector<double> guess;
    if (n > 0 && xl_.ready())
    {
        const auto& aux = xl_.aux(); // n×3
        guess.resize(static_cast<std::size_t>(3 * n));
        for (long i = 0; i < n; ++i)
        {
            for (long c = 0; c < 3; ++c)
            {
                guess[static_cast<std::size_t>(3 * i + c)] =
                    aux(static_cast<std::size_t>(history_row_[i]), static_cast<std::size_t>(c));
            }
        }
        pim_.set_initial_dipoles(guess);
        last_warm_ = true;
    }

    // Converge the SCC (energy + Hellmann–Feynman forces onto Frame).
    pim_.launch(ctx);
    if (n <= 0)
        return;

    // Advance the auxiliary dynamics with this step's converged dipoles:
    //   μ_aux(n+1) = 2 μ_aux(n) − μ_aux(n−1) + κ (μ_scc − μ_aux(n)) + diss.
    const std::vector<double>& mu = pim_.last_mu();
    linalg::RealMatrix d = linalg::RealMatrix::from_shape({static_cast<std::size_t>(n), std::size_t{3}});
    for (long i = 0; i < n; ++i)
    {
        for (long c = 0; c < 3; ++c)
        {
            d(static_cast<std::size_t>(history_row_[i]), static_cast<std::size_t>(c)) =
                mu[static_cast<std::size_t>(3 * i + c)];
        }
    }

    if (last_warm_)
    {
        double err = 0.0;
        for (std::size_t k = 0; k < guess.size(); ++k)
            err = std::max(err, std::fabs(guess[k] - mu[k]));
        aux_err_ = err;
    }

    xl_.advance(d);
}

} // namespace ATV::cpu
