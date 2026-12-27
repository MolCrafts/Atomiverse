/// @file cuda/scf/ccsd.cu
/// @brief Spatial RCCSD and CC2, following PySCF cc/rccsd.py and cc/rintermediates.py.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/scf/ccsd.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
#include "atomiverse/cuda/scf/internal/cc_diis.cuh"
#include "atomiverse/cuda/scf/internal/cc_workspace.cuh"
#include <cub/device/device_reduce.cuh>
#include <cublas_v2.h>
#endif

namespace ATV::cuda::scf {
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
namespace {

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Restricted CC: cuBLAS failure "
                                 + std::to_string(status));
}

struct Packet : internal::CcDiis {
    double reference, energy, residual;
    int failure;
    bool converged;
};

} // namespace
struct CCSD<RHF>::Storage {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cublasHandle_t blas{};
    double* arena{};
    Packet* state{};
    void* scratch{};
    size_t max_bytes{}, sum_bytes{};
    ~Storage() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (blas)
            cublasDestroy(blas);
        cudaFree(scratch);
        cudaFree(state);
        cudaFree(arena);
    }
};

namespace {
constexpr int threads = 256;
int blocks(int size) { return 1 + (size - 1) / threads; }

// A rank <= 4 view in packed axis order. MO views point into the full
// chemists' tensor, so occupied and virtual axes have the same parent pitch.
struct Layout {
    int rank{}, size = 1, extent[4]{}, stride[4]{}, offset{};
    __device__ int index(int p) const {
        int result = offset;
        for (int i = rank - 1; i >= 0; --i) {
            result += p % extent[i] * stride[i];
            p /= extent[i];
        }
        return result;
    }
};
__global__ void pack(Layout view, const double* src, double* dst, int offset,
                     int count) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count)
        dst[p] = src[view.index(offset + p)];
}
__global__ void scatter(Layout view, const double* src, double* dst, int offset,
                        int pitch, int cols, int count, bool add) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) {
        int q = view.index(offset + (p / cols) * pitch + p % cols);
        dst[q] = (add ? dst[q] : 0.) + src[p];
    }
}

__global__ void permute_tensor(Layout view, const double* src, double* dst,
                               double scale, bool add) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < view.size)
        dst[p] = (add ? dst[p] : 0.) + scale * src[view.index(p)];
}

using Axes = std::string_view;
struct Contractions {
    int o, v, capacity;
    double *mo, *left, *right, *product;
    cublasHandle_t blas;
    cudaStream_t stream;

    int extent(char axis) const { return axis < 'i' ? v : o; }
    Layout layout(Axes physical, Axes packed, bool integral = false) const {
        Layout view;
        if (physical.size() != packed.size() || packed.size() > 4)
            throw std::logic_error("Restricted CC: inconsistent tensor rank");
        view.rank = packed.size();
        int pitch = 1;
        for (int j = view.rank - 1; j >= 0; --j) {
            char axis = physical[j];
            auto k = packed.find(axis);
            if (k == Axes::npos || view.extent[k])
                throw std::logic_error(
                    "Restricted CC: inconsistent tensor axes");
            view.extent[k] = extent(axis);
            view.size *= extent(axis);
            view.stride[k] = pitch;
            if (integral && axis < 'i')
                view.offset += o * pitch;
            pitch *= integral ? o + v : extent(axis);
        }
        return view;
    }

    // Pack both operands as rows of length K. Row-major L R^T is
    // column-major R L^T. Only the final scatter needs the output ordering.
    void contract(double* out, Axes z, double alpha, const double* a, Axes x,
                  const double* b, Axes y, bool add = true) const {
        char l[4], r[4], result[4];
        int nl = 0, nr = 0, nz = 0, k = 1;
        for (char c : x)
            if (y.find(c) == Axes::npos)
                result[nz++] = l[nl++] = c;
        for (char c : y)
            if (x.find(c) == Axes::npos)
                result[nz++] = r[nr++] = c;
        for (char c : x)
            if (y.find(c) != Axes::npos) {
                l[nl++] = r[nr++] = c;
                k *= extent(c);
            }
        auto lhs = layout(x, Axes(l, nl), a == mo);
        auto rhs = layout(y, Axes(r, nr), b == mo);
        auto dst = layout(z, Axes(result, nz));
        // Tile only free axes. Each output sees the entire K reduction
        // and is scattered once, even on partial boundary tiles.
        const int m = lhs.size / k, n = rhs.size / k;
        const int width = std::min(n, capacity / k);
        const int height = capacity / std::max(k, width);
        constexpr double zero = 0;
        for (int i = 0; i < m; i += height) {
            const int rows = std::min(height, m - i);
            pack<<<blocks(rows * k), threads, 0, stream>>>(lhs, a, left, i * k,
                                                           rows * k);
            for (int j = 0; j < n; j += width) {
                const int cols = std::min(width, n - j);
                if (!i || width < n)
                    pack<<<blocks(cols * k), threads, 0, stream>>>(
                        rhs, b, right, j * k, cols * k);
                check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k,
                                  &alpha, right, k, left, k, &zero, product,
                                  cols));
                scatter<<<blocks(rows * cols), threads, 0, stream>>>(
                    dst, product, out, i * n + j, n, cols, rows * cols, add);
            }
        }
    }
    void permute(double* out, Axes z, double alpha, const double* in, Axes x,
                 bool add = false) const {
        auto src = layout(x, z, in == mo);
        permute_tensor<<<blocks(src.size), threads, 0, stream>>>(src, in, out,
                                                                 alpha, add);
    }
};

__global__ void initialize(int o, int v, const double* eps,
                           const double* driving, double* denom, double* t,
                           Packet* state) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int s = o * v;
    if (p < s) {
        double d = eps[p / v] - eps[o + p % v];
        if (!(d < 0) || !isfinite(d))
            atomicExch(&state->failure, 1);
        denom[p] = d;
        t[p] = 0;
    }
    if (p < s * s) {
        int b = p % v, a = p / v % v, j = p / v / v % o, i = p / v / v / o;
        double d = (eps[i] - eps[o + a]) + (eps[j] - eps[o + b]);
        denom[s + p] = d;
        t[s + p] = driving[p] / d;
    }
}

__global__ void increment(int size, const double* denom, double* trial,
                          double* t, double* history, double* errors,
                          Packet* state) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= size)
        return;
    double next = trial[p] / denom[p], delta = next - t[p];
    trial[p] = isfinite(delta) ? fabs(delta) : INFINITY;
    if (history) {
        auto slot = static_cast<size_t>(state->count % 8) * size + p;
        history[slot] = next;
        errors[slot] = delta;
    } else
        t[p] = next;
}

__global__ void energy_terms(int o, int v, const double* t, const double* g,
                             double* terms) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= o * o * v * v)
        return;
    int b = p % v, a = p / v % v, j = p / v / v % o, i = p / v / v / o;
    terms[p] = g[p] * (t[o * v + p] + t[i * v + a] * t[j * v + b]);
}

__global__ void criterion(Packet* state, SystemScalars* scalars, double tol,
                          int cap, cudaGraphConditionalHandle handle) {
    state->reference = scalars->energy / units::kHartreeInEv;
    double total = state->reference + state->energy;
    ++state->count;
    if (state->overflow || !isfinite(state->residual) || !isfinite(total))
        state->failure = 1;
    state->converged = !state->failure && state->residual < tol;
    if (state->converged)
        scalars->energy = total * units::kHartreeInEv;
    cudaGraphSetConditional(handle, !state->failure && !state->converged
                                        && state->count < cap);
}

// Column-major coefficients for occupied and virtual dressed orbitals.
__global__ void dress(int o, int v, const double* t, double* occ,
                      double* virt) {
    const int n = o + v, p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n * n)
        return;
    const int row = p % n, col = p / n;
    if (col < o)
        occ[p] = row < o ? double(row == col) : t[col * v + row - o];
    else
        virt[p - n * o] = row < o ? -t[row * v + col - o] : double(row == col);
}

// All index strings follow CcsdSpatialCycle::update. i..l are occupied,
// a..d virtual. The permutation P(ia,jb) is applied once to the combined
// singles-driven, one-body and ring contributions.
struct Amplitudes {
    double *t, *trial, *driving, *g, *tau, *foo, *fvv, *fov, *wo, *wv, *x, *y,
        *u, *p;
    void update(const Contractions& c, bool cc2) const {
        int s = c.o * c.v;
        auto t2 = t + s, r2 = trial + s, eri = c.mo;
        c.contract(tau, "ijab", 1, t, "ia", t, "jb", false);
        c.permute(tau, "ijab", 1, t2, "ijab", true);

        c.contract(fvv, "ac", -1, g, "klcd", tau, "klad", false);
        c.contract(foo, "ki", 1, g, "klcd", tau, "ilcd", false);
        c.contract(fov, "kc", 1, g, "klcd", t, "ld", false);

        // Singles. Fold the two three-index sums with tau.
        c.contract(trial, "ia", 1, fvv, "ac", t, "ic", false);
        c.contract(trial, "ia", -1, foo, "ki", t, "ka");
        c.contract(trial, "ia", 2, fov, "kc", t2, "kica");
        c.contract(trial, "ia", -1, fov, "kc", t2, "ikca");
        c.contract(u, "ikca", 1, t, "ic", t, "ka", false);
        c.contract(trial, "ia", 1, fov, "kc", u, "ikca");
        c.contract(trial, "ia", 2, eri, "kcai", t, "kc");
        c.contract(trial, "ia", -1, eri, "kiac", t, "kc");
        c.contract(trial, "ia", 2, eri, "kdac", tau, "ikcd");
        c.contract(trial, "ia", -1, eri, "kcad", tau, "ikcd");
        c.contract(trial, "ia", -2, eri, "lcki", tau, "klac");
        c.contract(trial, "ia", 1, eri, "kcli", tau, "klac");

        if (cc2) {
            // PySCF rccsd.update_amps, canonical cc2 branch. Rotate the fast
            // index to the front each time: pqrs -> bpqr -> jbpq -> ajbp
            // -> iajb. The largest two products bound the ping-pong storage.
            const int n = c.o + c.v;
            dress<<<blocks(n * n), threads, 0, c.stream>>>(c.o, c.v, t, wo, wv);
            double* first = c.left;
            double* second = first + n * n * n * c.v;
            const double* input = eri;
            int rows = n * n * n;
            constexpr double one = 1., zero = 0.;
            for (int axis = 0; axis < 4; ++axis) {
                const int cols = axis % 2 ? c.o : c.v;
                double* out = axis % 2 ? second : first;
                check(cublasDgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols,
                                  n, &one, input, n, axis % 2 ? wo : wv, n,
                                  &zero, out, rows));
                input = out;
                rows = rows * cols / n;
            }
            c.permute(r2, "ijab", 1, second, "iajb");
            return;
        }

        // Lvv, Loo overwrite the now-dead Fock intermediates.
        c.contract(fvv, "ac", 2, eri, "kdac", t, "kd");
        c.contract(fvv, "ac", -1, eri, "kcad", t, "kd");
        c.contract(foo, "ki", 2, eri, "lcki", t, "lc");
        c.contract(foo, "ki", -1, eri, "kcli", t, "lc");

        c.permute(wo, "klij", 1, eri, "kilj");
        c.contract(wo, "klij", 1, eri, "lcki", t, "jc");
        c.contract(wo, "klij", 1, eri, "kclj", t, "ic");
        c.contract(wo, "klij", 1, driving, "klcd", tau, "ijcd");
        c.permute(wv, "abcd", 1, eri, "acbd");
        c.contract(wv, "abcd", -1, eri, "kdac", t, "kb");
        c.contract(wv, "abcd", -1, eri, "kcbd", t, "ka");
        c.permute(r2, "ijab", 1, driving, "ijab");
        c.contract(r2, "ijab", 1, wo, "klij", tau, "klab");
        c.contract(r2, "ijab", 1, wv, "abcd", tau, "ijcd");

        // Factor A and B through a single occupied-virtual product.
        c.contract(p, "ijab", 1, eri, "iacb", t, "jc", false);
        c.contract(p, "ijab", -1, eri, "iajk", t, "kb");
        c.contract(u, "jibk", 1, eri, "kibc", t, "jc", false);
        c.contract(p, "ijab", -1, u, "jibk", t, "ka");
        c.contract(u, "jiak", 1, eri, "kcai", t, "jc", false);
        c.contract(p, "ijab", -1, u, "jiak", t, "kb");
        c.contract(p, "ijab", 1, fvv, "ac", t2, "ijcb");
        c.contract(p, "ijab", -1, foo, "ki", t2, "kjab");

        // X = Wvoov, Y = Wvovo. The shared T1 product is u[ilda].
        c.contract(u, "ilda", 1, t, "id", t, "la", false);
        c.permute(x, "akic", 1, eri, "kcai");
        c.contract(x, "akic", 1, eri, "kcad", t, "id");
        c.contract(x, "akic", -1, eri, "kcli", t, "la");
        c.contract(x, "akic", -.5, eri, "ldkc", t2, "ilda");
        c.contract(x, "akic", -.5, eri, "lckd", t2, "ilad");
        c.contract(x, "akic", -1, eri, "ldkc", u, "ilda");
        c.contract(x, "akic", 1, eri, "ldkc", t2, "ilad");
        c.permute(y, "akci", 1, eri, "kiac");
        c.contract(y, "akci", 1, eri, "kdac", t, "id");
        c.contract(y, "akci", -1, eri, "lcki", t, "la");
        c.contract(y, "akci", -.5, eri, "lckd", t2, "ilda");
        c.contract(y, "akci", -1, eri, "lckd", u, "ilda");
        c.contract(p, "ijab", 2, x, "akic", t2, "kjcb");
        c.contract(p, "ijab", -1, y, "akci", t2, "kjcb");
        c.contract(p, "ijab", -1, x, "akic", t2, "kjbc");
        c.contract(p, "ijab", -1, y, "bkci", t2, "kjac");
        c.permute(r2, "ijab", 1, p, "ijab", true);
        c.permute(r2, "ijab", 1, p, "jiba", true);
    }
};

__global__ void trivial(Packet* state, const SystemScalars* scalars) {
    state->reference = scalars->energy / units::kHartreeInEv;
    state->converged = isfinite(state->reference);
    state->failure = !state->converged;
}

} // namespace
#else
struct CCSD<RHF>::Storage {};
#endif
void CCSD<RHF>::prepare_device_(const SCFWorkspace& ws, cuda::Context& ctx,
                                cuda::Frame& frame, bool) {
#if CUDART_VERSION >= 12040
    storage_ = std::make_shared<Storage>();
    auto& store = *storage_;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto* scalars = frame.scalars;
    const int n = ws.n, o = ws.n_occ, v = n - o;
    if (o <= 0 || v < 0 || !ws.C || !ws.ERI || !ws.eig || !scalars)
        throw std::invalid_argument(
            "Restricted CC: missing closed-shell reference data");
    ATV_CUDA_CHECK(device_malloc(&store.state, sizeof(Packet)));
    Packet* state = store.state;
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(Packet), stream));
    if (!v)
        return;
    // Every flattened kernel index and cuBLAS dimension fits a signed int.
    if (n > 215)
        throw std::length_error(
            "Restricted CC: fourth-power tensor exceeds int indexing");
    const int s = o * v, d = s * s, len = s + d;

    const internal::CcWorkspace plan(n, o, diis, cc2_);

    size_t max_bytes = 0, sum_bytes = 0;
    double* empty = nullptr;
    ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, max_bytes, empty,
                                          &state->residual, len, stream));
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, sum_bytes, empty,
                                          &state->energy, d, stream));
    size_t scratch_bytes = std::max(max_bytes, sum_bytes);
    size_t free_bytes, total;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
    if (plan.bytes + scratch_bytes > free_bytes - free_bytes / 5)
        throw std::length_error("Restricted CC: insufficient device memory for "
                                "amplitudes and integrals");
    ATV_CUDA_CHECK(device_malloc(&store.scratch, scratch_bytes));
    ATV_CUDA_CHECK(device_malloc(&store.arena, plan.bytes));
    check(cublasCreate(&store.blas));
    auto blas = store.blas;
    check(cublasSetStream(blas, stream));
    check(cublasSetWorkspace(blas, store.arena, plan.blas_bytes));
    store.max_bytes = max_bytes;
    store.sum_bytes = sum_bytes;
#else
    throw std::runtime_error(
        "Restricted CC requires CUDA 12.4 conditional graphs");
#endif
}

void CCSD<RHF>::evaluate_device_(const SCFWorkspace& ws, cuda::Context& ctx,
                                 cuda::Frame& frame, bool) {
#if CUDART_VERSION >= 12040
    auto& store = *storage_;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto* scalars = frame.scalars;
    auto* state = store.state;
    const int n = ws.n, o = ws.n_occ, v = n - o;
    if (!v) {
        trivial<<<1, 1, 0, stream>>>(state, scalars);
        return;
    }
    auto blas = store.blas;
    auto max_bytes = store.max_bytes, sum_bytes = store.sum_bytes;
    const int n3 = n * n * n, s = o * v, d = s * s, len = s + d;
    const internal::CcWorkspace plan(n, o, diis, cc2_);
    auto* base = store.arena;
    double* rotation = base + plan.rotation;
    Contractions c{o,
                   v,
                   plan.capacity,
                   base + plan.mo,
                   base + plan.left,
                   base + plan.right,
                   base + plan.product,
                   blas,
                   stream};
    Amplitudes a{base + plan.t,   base + plan.trial, base + plan.driving,
                 base + plan.g,   base + plan.tau,   base + plan.foo,
                 base + plan.fvv, base + plan.fov,   base + plan.wo,
                 base + plan.wv,  base + plan.x,     base + plan.y,
                 base + plan.u,   base + plan.p};
    double* denom = base + plan.denom;
    double* history = diis ? base + plan.history : nullptr;
    double* errors = diis ? base + plan.errors : nullptr;
    // Each A^T C moves the transformed fast index to the slow end. Four
    // rotations restore the original ordering (ERI reversal is symmetric).
    constexpr double one = 1, zero = 0;
    const double* input = ws.ERI;
    for (int j = 0; j < 4; ++j) {
        double* output = j % 2 ? c.mo : rotation;
        check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n3, n, n, &one, input,
                          n, ws.C, n, &zero, output, n3));
        input = output;
    }
    c.permute(a.driving, "ijab", 1, c.mo, "iajb");
    c.permute(a.g, "ijab", 2, a.driving, "ijab");
    c.permute(a.g, "ijab", -1, a.driving, "ijba", true);
    initialize<<<blocks(d), threads, 0, stream>>>(o, v, ws.eig, a.driving,
                                                  denom, a.t, state);
    ATV_CUDA_CHECK(cudaGetLastError());

    ATV_CUDA_CHECK(cudaGraphCreate(&store.graph, 0));
    cudaGraphConditionalHandle handle;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &handle, store.graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = handle;
    cudaGraphNode_t loop;
    ATV_CUDA_CHECK(
        cudaGraphAddNode(&loop, store.graph, nullptr, nullptr, 0, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
        a.update(c, cc2_);
        increment<<<blocks(len), threads, 0, stream>>>(len, denom, a.trial, a.t,
                                                       history, errors, state);
        ATV_CUDA_CHECK(cub::DeviceReduce::Max(store.scratch, max_bytes, a.trial,
                                              &state->residual, len, stream));
        if (diis)
            internal::mix_amplitudes(state, len, errors, history, a.t, stream);
        energy_terms<<<blocks(d), threads, 0, stream>>>(o, v, a.t, a.g,
                                                        a.trial);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(store.scratch, sum_bytes, a.trial,
                                              &state->energy, d, stream));
        criterion<<<1, 1, 0, stream>>>(state, scalars, tol, max_iter, handle);
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        cudaStreamEndCapture(stream, &body);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &body));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&store.exec, store.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(store.exec, stream));
#endif
}

double CCSD<RHF>::retrieve_result_(cuda::Context& ctx) {
#if CUDART_VERSION >= 12040
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto& store = *storage_;
    Packet final{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&final, store.state, sizeof(Packet),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (final.failure)
        throw std::invalid_argument("Restricted CC: invalid denominator or "
                                    "nonfinite amplitudes or energy");
    result_ = {final.energy, final.reference + final.energy, final.count,
               final.converged};
    return final.reference;
#else
    throw std::runtime_error(
        "Restricted CC requires CUDA 12.4 conditional graphs");
#endif
}

CCSD<RHF>::CCSD(RHF& mf, bool use_diis, int core, double tolerance, int cap)
    : diis(use_diis), frozen(core), tol(tolerance), max_iter(cap), mf_(mf) {
    if (frozen != 0 || !(tol > 0) || !std::isfinite(tol) || max_iter < 1
        || mf.level_shift != 0)
        throw std::invalid_argument("Restricted CC requires an unshifted "
                                    "all-electron RHF, positive finite "
                                    "tolerance and iteration cap");
}

cpu::scf::CCSDResult CCSD<RHF>::run(cpu::Frame& frame) {
    result_ = {};
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return run(native);
        });
    mf_.energy_available_ = false;
    mf_.cache_host_types(frame);
    try {
        mf_.setup_pass(frame);
        auto& ctx = mf_.backend_->context();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        mf_.drive_loop_(ctx, mf_.backend_->frame(), mf_.max_iter, false, true,
                        this);
        storage_.reset();
        if (!result_.converged)
            throw std::invalid_argument("Restricted CC: amplitudes did not "
                                        "converge within the iteration cap");
        // The packet already contains the only requested observable. A
        // classical Frame download would round the caller's coordinates.
        mf_.release_backend_();
        const double energy = result_.e_tot * units::kHartreeInEv;
        frame.meta.get(kEnergy) = energy;
        if (frame.meta.contains(kEnergyElectronic.key))
            frame.meta.get(kEnergyElectronic) = energy;
    } catch (...) {
        storage_.reset();
        result_.converged = false;
        try {
            mf_.release_backend_();
        } catch (...) {
            // Preserve the original setup or numerical error.
        }
        throw;
    }
    return result_;
}
cpu::scf::CCSDResult CCSD<RHF>::run(const cpu::Frame& frame) {
    cpu::Frame scratch(frame);
    return run(scratch);
}
} // namespace ATV::cuda::scf
