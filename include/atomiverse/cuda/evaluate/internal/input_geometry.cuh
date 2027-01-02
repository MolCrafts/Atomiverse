#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <span>
#include <vector>

namespace ATV::cuda::driver::internal
{
/// Fixed-geometry evaluators that need the original coordinates when the
/// Frame stores coordinates in FP32 columns. Evaluate supplies them once after build.
struct InputGeometry
{
    struct Position
    {
        double x[3];
    };
    // Even an FP32 primary plus an FP32 correction can lose low FP64 bits.
    // Restore the unchanged single-point input on both exit paths.
    struct Snapshot
    {
        cpu::Frame& frame;
        std::vector<Position> positions;
        explicit Snapshot(cpu::Frame& f) : frame(f), positions(f.nlocal())
        {
            const auto x = f.span(kAtom_x);
            const auto y = f.span(kAtom_y);
            const auto z = f.span(kAtom_z);
            for (int i = 0; i < f.nlocal(); ++i)
                positions[i] = {{x[i], y[i], z[i]}};
        }
        // NOLINTNEXTLINE(bugprone-exception-escape): the constructor has already read these columns.
        ~Snapshot()
        {
            auto x = frame.span(kAtom_x);
            auto y = frame.span(kAtom_y);
            auto z = frame.span(kAtom_z);
            for (size_t i = 0; i < positions.size(); ++i)
            {
                x[i] = positions[i].x[0];
                y[i] = positions[i].x[1];
                z[i] = positions[i].x[2];
            }
        }
        Snapshot(const Snapshot&) = delete;
        Snapshot& operator=(const Snapshot&) = delete;
    };
    virtual ~InputGeometry() = default;
    // A rejected Frame invalidates the result even if no coordinates were uploaded.
    virtual void invalidate_results() noexcept = 0;
    virtual void upload_geometry(std::span<const Position> positions, double angstrom_per_unit) = 0;
};
} // namespace ATV::cuda::driver::internal
