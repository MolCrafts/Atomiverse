/// @file src/cpu/semiempirical/dftb2_workspace_scc.h
/// @brief Register SCC stages and run the charge loop.
#pragma once

#include "dftb2_workspace_state.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/driver/runtime.h"

namespace ATV::cpu::semiempirical
{

inline DFTB2::Workspace::Workspace(DFTB2& method)
    : owner(&method), stages{{{ATV::scc::Phase::shift, "scc_shift", {}},
                              {ATV::scc::Phase::diagonalize, "scc_diagonalize", {}},
                              {ATV::scc::Phase::charges, "scc_charges", {}},
                              {ATV::scc::Phase::mix, "scc_mix", {}},
                              {ATV::scc::Phase::check, "scc_check", {}}}},
      criterion(residual, tolerance)
{
    for (int i = 0; i < 5; ++i)
        owner->on(static_cast<ATV::scc::Phase>(i)).add_ref(stages[i]);
    owner->add_criterion_ref(criterion);
}

template <class Shift, class Diagonalize, class Charges, class Accept, class Mix>
inline SccOutcome DFTB2::Workspace::solve(Runtime* host, int max_iter, double tol, Shift&& shift,
                                          Diagonalize&& diagonalize, Charges&& charges, Accept&& accept, Mix&& mix)
{
    if (max_iter < 0 || !std::isfinite(tol) || !(tol > 0.0))
        throw std::invalid_argument("DFTB2: invalid SCC budget or tolerance");
    if (budget >= 0)
        max_iter = std::min(max_iter, budget);
    tolerance = tol;
    residual = std::numeric_limits<double>::infinity();
    auto start = [&] {
        residual = std::numeric_limits<double>::infinity();
        shift();
    };
    auto finish = [&] {
        if (criterion.accepts())
        {
            accept();
        }
        else
        {
            mix();
        }
    };
    // reference_wrapper keeps the temporary physics closures on this call's
    // stack. The method's stage objects and Plan persist across solves.
    stages[0].set_step(std::ref(start));
    stages[1].set_step(std::ref(diagonalize));
    stages[2].set_step(std::ref(charges));
    stages[3].set_step(std::ref(finish));
    Frame scratch;
    bool standalone = false;
    bool temporary_plan = false;
    auto release = [&] {
        if (temporary_plan)
            host->destroy_plan(owner->plan());
        if (standalone)
            owner->teardown_pass();
        for (auto& stage : stages)
            stage.set_step({});
    };
    const ATV::detail::ScopeExit on_exit(release);
    if (!host)
    {
        owner->setup_pass(scratch);
        standalone = true;
        host = owner->backend_.get();
    }
    else if (host != owner->attached_runtime_)
    {
        temporary_plan = true;
        host->build_plan(owner->plan());
    }
    const auto iterations =
        static_cast<int>(static_cast<Base&>(*owner).run_nested(host->context(), host->frame(), max_iter));
    return {iterations, residual, owner->converged()};
}

} // namespace ATV::cpu::semiempirical
