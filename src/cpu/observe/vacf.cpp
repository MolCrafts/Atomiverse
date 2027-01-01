/// @file cpu/observe/vacf.cpp
/// @brief CPU async VACF observer — streams each snapshot into the molpy
/// VACF accumulator (bounded memory; all autocorrelation math in molpy).

#include "atomiverse/cpu/observe/vacf.h"

#include <cstddef>
#include <format>
#include <stdexcept>

namespace ATV
{

namespace
{
double require_positive_dt(double dt)
{
    if (!(dt > 0.0))
        throw std::invalid_argument("VACF: dt (time between captured frames) must be > 0");
    return dt;
}
} // namespace

VACF::VACF(double dt, int resolution, int freq)
    : dt_(require_positive_dt(dt)), resolution_(resolution), freq_(freq),
      acc_(cpu::compute::VACF{resolution}.accumulator())
{
}

void VACF::on_snapshot(const cpu::FrameSnapshot& snap)
{
    const int n = snap.n_owned;
    gate_.require(n);

    // Snapshot velocity fields are double (widened from StorageReal at capture).

    input_.pack(scratch_, snap.tag, snap.vx, snap.vy, snap.vz, n, snap.step, freq_ > 0 ? freq_ : 1);
    acc_.push(scratch_, dt_);
    ++n_frames_;
}

void VACF::finalize()
{
    outcome_.evaluate("vacf", [this] {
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
