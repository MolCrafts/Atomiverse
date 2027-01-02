/// @file cpu/observe/vacf.cpp
/// @brief CPU async VACF observer — streams each snapshot into the molpy
/// VACF accumulator (bounded memory; all autocorrelation math in molpy).

#include "atomiverse/cpu/observe/vacf.h"

#include <cstddef>
#include <format>
#include <stdexcept>

namespace ATV
{

VACF::VACF(double dt, int resolution, int freq)
    : clock_(dt, freq), resolution_(resolution), acc_(cpu::compute::VACF{resolution}.accumulator())
{
}

void VACF::on_snapshot(const cpu::FrameSnapshot& snap)
{
    const int n = snap.n_owned;
    gate_.require(n);

    // Snapshot velocity fields are double (widened from StorageReal at capture).

    input_.pack(scratch_, snap.tag, snap.vx, snap.vy, snap.vz, n, snap.step, clock_.stride());
    acc_.push(scratch_, clock_.interval());
    ++n_frames_;
}

void VACF::finalize()
{
    outcome_.evaluate("vacf", [this] {
        input_.require_uniform_spacing();
        if (n_frames_ <= resolution_)
        {
            throw std::runtime_error(
                std::format("VACF: {} frames for lags 0..{}, which need {}. Lower `resolution` or run longer.",
                            n_frames_, resolution_, resolution_ + 1));
        }
        const cpu::compute::TimeCorrelation curve = acc_.finish();
        vacf_curve_ = curve.values();
        lag_times_ = curve.lag_times();
    });
}

} // namespace ATV
