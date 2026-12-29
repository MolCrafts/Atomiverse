/// @file cpu/device/device_runtime.cpp
/// @brief cpu::device::DeviceRuntime implementation.

#include "atomiverse/cpu/device/device_runtime.h"
#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"

#include "atomiverse/cpu/component/context.h"

#include <chrono>
#include <cstdlib>

#include <dlfcn.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

// Optional: a BLAS may expose its own thread count. Look it up at run time so a
// build against any other BLAS still links. A weak undefined symbol does that
// on ELF and is rejected by the Mach-O linker. See configure_threads().
namespace
{
int blas_thread_count()
{
    using Fn = int (*)();
    static Fn fn = nullptr;
    static bool resolved = false;
    if (!resolved)
    {
        fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
        resolved = true;
    }
    return fn ? fn() : 0;
}
} // namespace

namespace ATV::cpu::device
{

DeviceRuntime::DeviceRuntime() { enable_profiling(ProfileLevel::components); }

void DeviceRuntime::set_threads(Context& ctx, int n) { ctx.n_threads = (n < 1) ? 0 : n; }

void DeviceRuntime::configure_threads(Context& ctx)
{
#ifdef _OPENMP
    if (ctx.n_threads > 0)
    {
        omp_set_num_threads(ctx.n_threads);
    }
    else
    {
        ctx.n_threads = omp_get_max_threads();
    }
#else
    ctx.n_threads = 1;
#endif

    // Thread affinity is a trade-off:
    //
    //   * The OpenMP loops of this library (pair styles, neighbour build, the SK and γ walks) want
    //     pinned threads: migration costs NUMA locality and cache.
    //   * Paths bound by BLAS/LAPACK (SCF, GPW, plane-wave, DFTB SCC) can lose an order of magnitude:
    //     an OpenMP-threaded BLAS can fall back to one thread as soon as any OpenMP affinity is
    //     requested (`OMP_PROC_BIND` or `OMP_PLACES`).
    //
    // So no setting is recommended. Only the state that is certainly wrong is reported: several OpenMP
    // threads while BLAS runs on one.
    static bool s_threading_warned = false;
    if (!s_threading_warned && ctx.n_threads > 1)
    {
        const int blas_threads = blas_thread_count();
        if (blas_threads == 1)
        {
            int my_rank = 0;
#ifdef ATV_HAS_MPI
            int mpi_init_check = 0;
            MPI_Initialized(&mpi_init_check);
            if (mpi_init_check)
                MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
#endif
            if (my_rank == 0)
            {
                const char* bind = ATV::detail::environment("OMP_PROC_BIND");
                const char* places = ATV::detail::environment("OMP_PLACES");
                ATV_WARN("n_threads={} but BLAS reports 1 thread "
                         "(OMP_PROC_BIND={}, OMP_PLACES={}). Any OpenMP affinity "
                         "setting collapses an OpenMP-threaded BLAS to one thread; "
                         "unset both if this run is BLAS-bound (SCF, GPW, "
                         "plane-wave, DFTB SCC).",
                         ctx.n_threads, bind ? bind : "(unset)", places ? places : "(unset)");
            }
            s_threading_warned = true;
        }
    }
}

void DeviceRuntime::publish_profile(Context& ctx) { ctx.profile = &profile_; }

void DeviceRuntime::enable_profiling(ProfileLevel level)
{
    profile_.set_level(level);
    profile_.reset();
    profile_.set_trace_origin_ns(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace ATV::cpu::device
