/// @file src/cpu/gpw/internal/fft_cache.cpp
/// @brief Thread-local FFT plan/buffer cache implementation.

#include "atomiverse/cpu/gpw/internal/fft_cache.h"

#include "atomiverse/cpu/device/fft_threads.h"

#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <omp.h>

namespace ATV::cpu::gpw
{
namespace
{

// The planner is process-global and not thread-safe. Guard create/destroy only,
// with the planner lock shared by every CPU FFT (fft_threads.h); execute of
// MEASURE plans is fine concurrently (and under threaded transforms).

using ShapeKey = std::tuple<int, int, int>;

// Prefer MEASURE (timed once per shape) over ESTIMATE for production SCF grids.
// MEASURE overwrites planning buffers. Eager plans precede physics writes;
// lazy single-transform plans use temporary buffers instead of live scratch.
constexpr unsigned kPlanFlags = FFTW_MEASURE;
// howmany=3 multi-out plans are larger and only used on GGA paths; ESTIMATE
// avoids a second cold MEASURE tax when LDA/Poisson already paid for r2c/c2r.
// Per-execute cost is essentially identical for these fused 3-transforms on
// production grids (verified: no wall regression on Padé-only twins that never
// touch many_*).
constexpr unsigned kManyPlanFlags = FFTW_ESTIMATE;

} // namespace

// ── R2cFft ──────────────────────────────────────────────────────────────────

R2cFft::R2cFft(int n0, int n1, int n2)
    : n0_(n0), n1_(n1), n2_(n2), n2c_(n2 / 2 + 1), ntot_(static_cast<long>(n0) * n1 * n2),
      ncplx_(static_cast<long>(n0) * n1 * n2c_)
{
    if (n0 <= 0 || n1 <= 0 || n2 <= 0)
        throw std::invalid_argument("R2cFft: non-positive grid shape");
    r_.resize(static_cast<std::size_t>(ntot_));
    c_.resize(static_cast<std::size_t>(ncplx_));
    // Forward-only auxiliary MT grids never need a backward plan. The latter
    // and GGA howmany=3 plans are created only when their transforms are used.
    std::scoped_lock lock(device::fft_planner_mutex());
    device::ensure_fft_threads(ntot_);
    fwd_ = fftw_plan_dft_r2c_3d(n0_, n1_, n2_, r(), c(), kPlanFlags);
    if (!fwd_)
        throw std::runtime_error("R2cFft: fftw_plan_dft_r2c_3d failed");
}

void R2cFft::ensure_backward_plan()
{
    if (bwd_)
        return;
    // MEASURE may destroy both arrays. A caller can already have populated
    // primary, alternate or external buffers, so none may be planning scratch.
    // Execution always uses the new-array call after these buffers are freed.
    device::FftBuffer<double> planning_r(static_cast<std::size_t>(ntot_));
    device::FftBuffer<fftw_complex> planning_c(static_cast<std::size_t>(ncplx_));
    std::scoped_lock lock(device::fft_planner_mutex());
    if (bwd_)
        return;
    device::ensure_fft_threads(ntot_);
    bwd_ = fftw_plan_dft_c2r_3d(n0_, n1_, n2_, planning_c.data(), planning_r.data(), kPlanFlags);
    if (!bwd_)
        throw std::runtime_error("R2cFft: fftw_plan_dft_c2r_3d failed");
}

// Lazy howmany=3 plans + buffers for GGA paths only (see R2cFft ctor).
void R2cFft::ensure_many_plans()
{
    if (many_fwd_ && many_bwd_)
        return;
    r_many_.resize(static_cast<std::size_t>(3 * ntot_));
    c_many_.resize(static_cast<std::size_t>(3 * ncplx_));
    std::scoped_lock lock(device::fft_planner_mutex());
    if (many_fwd_ && many_bwd_)
        return; // another caller won the race under the lock
    device::ensure_fft_threads(ntot_);
    const int n[3] = {n0_, n1_, n2_};
    // Use raw buffer pointers — never r_many()/c_many() here: those call
    // ensure_many_plans() and would re-enter the planner mutex (non-recursive).
    double* rbuf = r_many_.data();
    fftw_complex* cbuf = c_many_.data();
    if (!many_fwd_)
    {
        many_fwd_ = fftw_plan_many_dft_r2c(
            /*rank=*/3, n, /*howmany=*/3, rbuf, /*inembed=*/nullptr,
            /*istride=*/1, /*idist=*/static_cast<int>(ntot_), cbuf,
            /*onembed=*/nullptr, /*ostride=*/1,
            /*odist=*/static_cast<int>(ncplx_), kManyPlanFlags);
    }
    if (!many_bwd_)
    {
        many_bwd_ = fftw_plan_many_dft_c2r(
            /*rank=*/3, n, /*howmany=*/3, cbuf, /*inembed=*/nullptr,
            /*istride=*/1, /*idist=*/static_cast<int>(ncplx_), rbuf,
            /*onembed=*/nullptr, /*ostride=*/1,
            /*odist=*/static_cast<int>(ntot_), kManyPlanFlags);
    }
    if (!many_fwd_ || !many_bwd_)
    {
        if (many_fwd_)
            fftw_destroy_plan(many_fwd_);
        if (many_bwd_)
            fftw_destroy_plan(many_bwd_);
        many_fwd_ = many_bwd_ = nullptr;
        throw std::runtime_error("R2cFft: fftw_plan_many_dft_* failed");
    }
}

R2cFft::~R2cFft()
{
    std::scoped_lock lock(device::fft_planner_mutex());
    if (fwd_)
        fftw_destroy_plan(fwd_);
    if (bwd_)
        fftw_destroy_plan(bwd_);
    if (many_fwd_)
        fftw_destroy_plan(many_fwd_);
    if (many_bwd_)
        fftw_destroy_plan(many_bwd_);
    fwd_ = bwd_ = many_fwd_ = many_bwd_ = nullptr;
}

double* R2cFft::r2()
{
    if (r2_.size() != static_cast<std::size_t>(ntot_))
        r2_.resize(static_cast<std::size_t>(ntot_));
    return r2_.data();
}

fftw_complex* R2cFft::c2()
{
    if (c2_.size() != static_cast<std::size_t>(ncplx_))
        c2_.resize(static_cast<std::size_t>(ncplx_));
    return c2_.data();
}

double* R2cFft::r_many()
{
    ensure_many_plans();
    return r_many_.data();
}

fftw_complex* R2cFft::c_many()
{
    ensure_many_plans();
    return c_many_.data();
}

void R2cFft::execute_c2r_alt()
{
    ensure_backward_plan();
    fftw_execute_dft_c2r(bwd_, c2(), r2());
}

void R2cFft::execute_many_r2c()
{
    ensure_many_plans();
    fftw_execute_dft_r2c(many_fwd_, r_many_.data(), c_many_.data());
}

void R2cFft::execute_many_c2r()
{
    ensure_many_plans();
    fftw_execute_dft_c2r(many_bwd_, c_many_.data(), r_many_.data());
}

R2cFft& R2cFft::for_shape(int n0, int n1, int n2)
{
    // Thread-local map: each OpenMP thread owns its plans + scratch (no
    // buffer races). First touch of a shape pays MEASURE plan cost once.
    using OwnedFft = std::unique_ptr<R2cFft, void (*)(R2cFft*)>;
    thread_local std::map<ShapeKey, OwnedFft> cache;
    const ShapeKey key{n0, n1, n2};
    auto it = cache.find(key);
    if (it != cache.end())
        return *it->second;
    // The deleter shares this member's access to the private destructor.
    // Ownership follows the thread; references stay stable as the cache grows.
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the owner is this unique_ptr
    OwnedFft plan(new R2cFft(n0, n1, n2), [](R2cFft* p) { delete p; });
    auto& result = *plan;
    cache.emplace(key, std::move(plan));
    return result;
}

// ── C2cFft ──────────────────────────────────────────────────────────────────

C2cFft::C2cFft(int n0, int n1, int n2) : n0_(n0), n1_(n1), n2_(n2), ntot_(static_cast<long>(n0) * n1 * n2)
{
    if (n0 <= 0 || n1 <= 0 || n2 <= 0)
        throw std::invalid_argument("C2cFft: non-positive grid shape");
    in_.resize(static_cast<std::size_t>(ntot_));
    out_.resize(static_cast<std::size_t>(ntot_));
    std::scoped_lock lock(device::fft_planner_mutex());
    device::ensure_fft_threads(ntot_);
    fwd_ = fftw_plan_dft_3d(n0_, n1_, n2_, in(), out(), FFTW_FORWARD, kPlanFlags);
    bwd_ = fftw_plan_dft_3d(n0_, n1_, n2_, in(), out(), FFTW_BACKWARD, kPlanFlags);
    if (!fwd_ || !bwd_)
    {
        if (fwd_)
            fftw_destroy_plan(fwd_);
        if (bwd_)
            fftw_destroy_plan(bwd_);
        fwd_ = bwd_ = nullptr;
        throw std::runtime_error("C2cFft: fftw_plan_dft_3d failed");
    }
}

C2cFft::~C2cFft()
{
    std::scoped_lock lock(device::fft_planner_mutex());
    if (fwd_)
        fftw_destroy_plan(fwd_);
    if (bwd_)
        fftw_destroy_plan(bwd_);
    fwd_ = bwd_ = nullptr;
}

C2cFft& C2cFft::for_shape(int n0, int n1, int n2)
{
    using OwnedFft = std::unique_ptr<C2cFft, void (*)(C2cFft*)>;
    thread_local std::map<ShapeKey, OwnedFft> cache;
    const ShapeKey key{n0, n1, n2};
    auto it = cache.find(key);
    if (it != cache.end())
        return *it->second;
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the owner is this unique_ptr
    OwnedFft plan(new C2cFft(n0, n1, n2), [](C2cFft* p) { delete p; });
    auto& result = *plan;
    cache.emplace(key, std::move(plan));
    return result;
}

} // namespace ATV::cpu::gpw
