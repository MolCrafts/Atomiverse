#pragma once

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/minimize/vector_loop.h"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::minimizer::internal
{

using ATV::minimizer::kAtomFixed;

// An absent count leaves the unmasked path free to follow nlocal across migration.
inline std::optional<int> mobile_count(const Frame& f, bool migrating)
{
    const auto fixed = cpu::internal::fixed_atoms(f, migrating);
    if (!fixed)
        return std::nullopt;
    return static_cast<int>(std::count(fixed->data(), fixed->data() + f.nlocal(), 0));
}

// The projected gradient loses the anchor forces needed on rollback.
struct FixedReactions
{
    std::vector<double> force;
    MetaF64x6 stress{};
};

// A launch-local view. The optimizer owns the origin and direction buffers.
struct TrialRows
{
    int n;
    const int* fixed;
    StorageReal *x, *y, *z;
    AccReal *fx, *fy, *fz;

    void capture(double* pos, double* grad, FixedReactions& saved, const Frame& frame) const
    {
        if (fixed)
            saved.stress = frame.meta.get(kStress);
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            const int j = 3 * i;
            pos[j] = x[i];
            pos[j + 1] = y[i];
            pos[j + 2] = z[i];
            if (fixed && fixed[i])
            {
                saved.force[j] = fx[i];
                saved.force[j + 1] = fy[i];
                saved.force[j + 2] = fz[i];
                grad[j] = grad[j + 1] = grad[j + 2] = 0;
            }
            else
            {
                grad[j] = -fx[i];
                grad[j + 1] = -fy[i];
                grad[j + 2] = -fz[i];
            }
        }
    }

    void move(const double* pos, const double* dir, double alpha) const
    {
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            if (fixed && fixed[i])
                continue;
            const int j = 3 * i;
            x[i] = pos[j] + alpha * dir[j];
            y[i] = pos[j + 1] + alpha * dir[j + 1];
            z[i] = pos[j + 2] + alpha * dir[j + 2];
        }
    }

    void restore(const double* pos, const double* grad, const FixedReactions& saved, Frame& frame) const
    {
        if (fixed)
            frame.meta.get(kStress) = saved.stress;
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            const int j = 3 * i;
            if (fixed && fixed[i])
            {
                fx[i] = saved.force[j];
                fy[i] = saved.force[j + 1];
                fz[i] = saved.force[j + 2];
            }
            else
            {
                x[i] = pos[j];
                y[i] = pos[j + 1];
                z[i] = pos[j + 2];
                fx[i] = -grad[j];
                fy[i] = -grad[j + 1];
                fz[i] = -grad[j + 2];
            }
        }
    }
};

inline void require_unconstrained_cell(const Frame& f)
{
    if (f.has(kAtomFixed.block, kAtomFixed.key))
    {
        throw std::invalid_argument("Cell relaxation cannot preserve atoms.fixed. Use fixed-cell CG, "
                                    "LBFGS or FIRE.");
    }
}

} // namespace ATV::cpu::minimizer::internal
