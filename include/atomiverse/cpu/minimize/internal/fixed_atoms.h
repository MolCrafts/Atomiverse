#pragma once

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/vector_loop.h"
#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::cpu::minimizer::internal
{

using ATV::minimizer::kAtomFixed;

// An absent count leaves the unmasked path free to follow nlocal across migration.
inline std::optional<int> mobile_count(const Frame& f, bool migrating)
{
    if (!f.has(kAtomFixed.block, kAtomFixed.key))
        return std::nullopt;
    if (migrating)
    {
        throw std::invalid_argument("atoms.fixed cannot migrate. Use a single "
                                    "rank or omit the column.");
    }
    const auto& column = f.block(kAtomFixed.block).columns().at(kAtomFixed.key);
    if (column.dtype() != ColDType::Int || column.cols() != 1)
        throw std::invalid_argument("Insert atoms.fixed with ColDType::Int and width 1.");
    const auto fixed = f.span(kAtomFixed);
    int mobile = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        ATV::minimizer::internal::require_fixed_value(fixed[i]);
        mobile += static_cast<int>(fixed[i] == 0);
    }
    return mobile;
}

// The projected gradient loses the anchor forces needed on rollback.
struct FixedReactions
{
    std::vector<double> force;
    std::vector<ImageInt> images;
    bool images_unset = false;
    MetaF64x6 stress{};
    std::array<double, std::size(kEnergyAccumulators)> energies{};

    // A discarded trial can have crossed a face even if the origin had no images.
    void restore_images(Frame& frame) const
    {
        if (images.empty() || (images_unset && frame.block("atoms").unset("image")))
            return;
        std::ranges::copy(images, frame.span(kAtom_image).data());
        if (images_unset)
            frame.block("atoms").mark_unset("image");
    }
};

// A launch-local view. The optimizer owns the origin and direction buffers.
struct TrialRows
{
    Frame& frame;
    int n;
    const unsigned char* axes;
    const int* fixed = nullptr;
    StorageReal* x = frame.span(kAtom_x);
    StorageReal* y = frame.span(kAtom_y);
    StorageReal* z = frame.span(kAtom_z);
    AccReal* fx = frame.span(kAtom_fx);
    AccReal* fy = frame.span(kAtom_fy);
    AccReal* fz = frame.span(kAtom_fz);

    [[nodiscard]] int locks(int i) const { return axes ? axes[i] : (fixed && fixed[i] ? 7 : 0); }

    void capture(double* pos, double* grad, FixedReactions& saved) const
    {
        if (!saved.images.empty())
        {
            saved.images_unset = frame.block("atoms").unset("image");
            std::copy_n(std::as_const(frame).span(kAtom_image).data(), saved.images.size(), saved.images.data());
        }
        saved.stress = frame.meta.get(kStress);
        for (std::size_t i = 0; i < saved.energies.size(); ++i)
            saved.energies[i] = frame.meta.get(*kEnergyAccumulators[i]);
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            const int j = 3 * i;
            pos[j] = x[i];
            pos[j + 1] = y[i];
            pos[j + 2] = z[i];
            const int bits = locks(i);
            if (bits)
            {
                saved.force[j] = fx[i];
                saved.force[j + 1] = fy[i];
                saved.force[j + 2] = fz[i];
            }
            grad[j] = bits & 1 ? 0 : -fx[i];
            grad[j + 1] = bits & 2 ? 0 : -fy[i];
            grad[j + 2] = bits & 4 ? 0 : -fz[i];
        }
    }

    void move(const double* pos, const double* dir, double alpha, const FixedReactions& saved) const
    {
        saved.restore_images(frame);
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            const int j = 3 * i;
            const int bits = locks(i);
            if (!(bits & 1))
                x[i] = pos[j] + alpha * dir[j];
            if (!(bits & 2))
                y[i] = pos[j + 1] + alpha * dir[j + 1];
            if (!(bits & 4))
                z[i] = pos[j + 2] + alpha * dir[j + 2];
        }
    }

    void restore(const double* pos, const double* grad, const FixedReactions& saved) const
    {
        saved.restore_images(frame);
        frame.meta.get(kStress) = saved.stress;
        for (std::size_t i = 0; i < saved.energies.size(); ++i)
            frame.meta.get(*kEnergyAccumulators[i]) = saved.energies[i];
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            const int j = 3 * i;
            const int bits = locks(i);
            if (!(bits & 1))
                x[i] = pos[j];
            if (!(bits & 2))
                y[i] = pos[j + 1];
            if (!(bits & 4))
                z[i] = pos[j + 2];
            if (bits)
            {
                fx[i] = saved.force[j];
                fy[i] = saved.force[j + 1];
                fz[i] = saved.force[j + 2];
            }
            else
            {
                fx[i] = -grad[j];
                fy[i] = -grad[j + 1];
                fz[i] = -grad[j + 2];
            }
        }
    }
};

inline void require_unconstrained_cell(const Frame& f)
{
    if (f.has(kAtomFixed.block, kAtomFixed.key) || f.blocks.contains("fixed_axes"))
    {
        throw std::invalid_argument("Cell relaxation cannot preserve atoms.fixed or fixed_axes. Use fixed-cell CG, "
                                    "LBFGS or FIRE.");
    }
}

} // namespace ATV::cpu::minimizer::internal
