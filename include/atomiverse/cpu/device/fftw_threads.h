/// @file cpu/device/fftw_threads.h
/// @brief OpenMP threading for every CPU FFT plan, sized to its grid.
///
/// The plan thread count is a process-global setting that applies to plans
/// created after it, so every plan site locks `fftw_planner_mutex()` and calls
/// `ensure_fftw_threads` with its grid size just before planning (GPW grids,
/// PPPM/PME meshes, pencil FFTs, plane-wave boxes). Built with
/// `ATV_FFTW_THREADS` when the threaded FFT library is linked; otherwise plans
/// stay single-threaded. Include only from translation units that already
/// include <fftw3.h>.
#pragma once

#include <cstdint>
#include <mutex>

#include <fftw3.h>

#include "atomiverse/cpu/device/team.h"

namespace ATV {
namespace cpu {
namespace device {

/// Grid points per thread that repay a threaded transform. A 20^3 r2c+c2r
/// pair takes 25 us on one EPYC 9255 core and 51 us on 24; 32^3 is about
/// even and 48^3 runs 6x faster threaded.
inline constexpr std::int64_t kFftPointsPerThread = 32768;

/// @brief The one process-wide lock for the FFT planner.
///
/// Plan creation, plan destruction and the plan thread count share global
/// planner state and are not thread-safe; executing an existing plan is. Every
/// CPU plan site (GPW, plane-wave, PME, PPPM, pencil FFT) holds this lock
/// around `ensure_fftw_threads` + planning and around plan destruction, so
/// concurrent planners can neither corrupt the planner nor overwrite each
/// other's thread count. Non-recursive.
/// @return The shared planner mutex.
inline std::mutex& fftw_planner_mutex() {
    static std::mutex planner;
    return planner;
}

/// @brief Initialise FFT threads once, then size the next plans: the whole
///        OpenMP team for a grid of at least `2 * kFftPointsPerThread` points,
///        one thread below (`team_for`). Call before creating a plan, under the
///        same lock as the planner; a no-op in builds without the threaded FFT
///        library.
inline void ensure_fftw_threads([[maybe_unused]] std::int64_t points) {
#ifdef ATV_FFTW_THREADS
    static std::once_flag once;
    static bool threaded = false;
    std::call_once(once, [] { threaded = fftw_init_threads() != 0; });
    if (threaded)
        fftw_plan_with_nthreads(team_for(points, kFftPointsPerThread));
#endif
}

} // namespace device
} // namespace cpu
} // namespace ATV
