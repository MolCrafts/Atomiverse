#pragma once

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include "atomiverse/cpu/replica/replica_set.h"

#include <array>
#include <deque>
#include <span>
#include <stdexcept>

namespace ATV::cpu::path::internal
{
// PathDriver switches its active Frame for every force launch. Keep a private
// working Frame and neighbor history for each image across those switches.
class ImageForces final : public Potential
{
  public:
    explicit ImageForces(std::span<StaticForces* const> passes) : passes_(passes) {}

    [[nodiscard]] std::string name() const override { return "image_forces"; }

    void build(const BuildContext& ctx) override
    {
        auto* band = ctx.runtime.path.replicas;
        if (!band || passes_.size() != static_cast<std::size_t>(band->size()))
            throw std::invalid_argument("Path: supply one force pass per image");
        std::deque<StaticForces::Session> sessions;
        for (int i = 0; i < band->size(); ++i)
        {
            if (!passes_[i])
                throw std::invalid_argument("Path: missing image force pass");
            sessions.emplace_back(*passes_[i], band->frame(i));
        }
        sessions_.swap(sessions);
        reusable_ = {};
    }

    void launch(const LaunchContext& ctx) override
    {
        const int i = ctx.runtime.path.active;
        if (i < 0 || static_cast<std::size_t>(i) >= sessions_.size())
            throw std::logic_error("Path: missing active image");
        auto& pass = *passes_[i];
        const bool endpoint = i == 0 || i == ctx.runtime.path.replicas->size() - 1;
        // NEB never moves the endpoints. Their private working Frames retain
        // the physical results even after the band projects the forces away.
        if (endpoint && reusable_[i == 0 ? 0 : 1])
        {
            pass.write_result(ctx.frame);
            return;
        }
        pass.evaluate(ctx.frame, ctx.step);
        if (endpoint && ctx.step <= 1)
            reusable_[i == 0 ? 0 : 1] = reusable_endpoint(pass, ctx.step);
    }

    void destroy(const DestroyContext& /*ctx*/) override
    {
        for (auto& session : sessions_)
            session.close();
        sessions_.clear();
    }

  private:
    static bool reusable_endpoint(const StaticForces& pass, BigInt step)
    {
        // Only time-independent classical terms. Trial reuse alone also
        // admits electronic solves whose initial guess can evolve.
        for (const auto& slot : pass.plan().slots)
        {
            for (const auto& op : slot.ops)
            {
                const auto& term = *op.component;
                if (term.verlet_engine())
                {
                    // Pair kernels can prune the list on its second use.
                    // Preserve the resulting summation order at fixed geometry.
                    if (step == 0)
                        return false;
                    continue;
                }
                if (op.frequency > 1 || !term.trial_invariant() || (term.provides_force() && !term.respa_term()))
                    return false;
            }
        }
        return true;
    }

    std::array<bool, 2> reusable_{};
    std::span<StaticForces* const> passes_;
    std::deque<StaticForces::Session> sessions_;
};
} // namespace ATV::cpu::path::internal
