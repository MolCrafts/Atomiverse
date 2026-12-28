#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/ts_response.cuh"
#include <stdexcept>

namespace ATV::cuda::scf::internal
{
namespace
{
void require_success(int code)
{
    if (code)
        throw std::runtime_error("TS adjoint BLAS or solver failure: " + std::to_string(code));
}
// The singlet kernel acting on a symmetric AO matrix is four times G.
__global__ void singlet(int n, const double* eri, double* k)
{
    size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<size_t>(n) * n * n * n)
        return;
    size_t i = p % n;
    size_t j = p / n % n;
    size_t a = p / n / n % n;
    size_t b = p / n / n / n;
    k[p] = 4 * eri[p] - eri[i + n * (a + n * (j + n * b))] - eri[i + n * (b + n * (j + n * a))];
}

// PCG scalars stay on device. A positive verdict records the first
// converged residual, -1 denotes breakdown, zero means still active.
// NOLINTNEXTLINE(cppcoreguidelines-use-enum-class): the names are indices into the array of scalars
enum Scalar
{
    zero,
    one,
    two,
    four,
    minus,
    quarter,
    limit,
    rr,
    rz,
    previous,
    curvature,
    alpha,
    beta,
    count
};
__global__ void direction_step(double* s, int* verdict, int iteration)
{
    if (*verdict)
        return;
    if (!iteration)
        s[limit] = 1e-24 * s[rr];
    if (!isfinite(s[rr]) || !isfinite(s[rz]))
    {
        *verdict = -1;
    }
    else if (s[rr] <= s[limit])
    {
        *verdict = iteration + 1;
    }
    else if (s[rz] <= 0)
    {
        *verdict = -1;
    }
    else
    {
        s[beta] = iteration ? s[rz] / s[previous] : 0.;
        s[previous] = s[rz];
    }
}
__global__ void step_length(double* s, int* verdict)
{
    if (*verdict)
        return;
    if (!(s[curvature] > 0) || !isfinite(s[curvature]))
    {
        *verdict = -1;
    }
    else
    {
        s[alpha] = s[rz] / s[curvature];
    }
}
__global__ void precondition(int m, int v, const double* e, const double* r, double* y, const int* verdict)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m && !*verdict)
    {
        double gap = e[m / v + j % v] - e[j / v];
        y[j] = gap > 0 ? r[j] / gap : r[j];
    }
}
__global__ void direction(int m, double* p, const double* y, const double* s, const int* verdict)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m && !*verdict)
        p[j] = y[j] + s[beta] * p[j];
}
__global__ void add_gap(int m, int v, const double* e, const double* p, double* ap, const int* verdict)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m && !*verdict)
        ap[j] += (e[m / v + j % v] - e[j / v]) * p[j];
}
__global__ void advance(int m, double* z, double* r, const double* p, const double* ap, const double* s,
                        const int* verdict)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m && !*verdict)
    {
        z[j] += s[alpha] * p[j];
        r[j] -= s[alpha] * ap[j];
    }
}
__global__ void symmetrize(int n, double* a)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n * n && p % n > p / n)
    {
        int q = p / n + n * (p % n);
        a[p] = a[q] = .5 * (a[p] + a[q]);
    }
}
__global__ void weight(int v, int o, const double* e, double* z)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < v * o)
        z[p] *= e[p / v];
}
} // namespace
TsResponse::~TsResponse()
{
    // A solve that threw may leave host callbacks on the stream, which use this object.
    std::unique_lock lock(mutex);
    if (outstanding)
    {
        lock.unlock();
        cudaStreamSynchronize(stream);
    }
    if (published)
    {
        cudaFreeHost(published);
    }
    if (blas_)
        cublasDestroy(blas_);
}
void TsResponse::prepare(const SCFWorkspace& w, cudaStream_t s)
{
    stream = s;
    const int n = w.n;
    const int o = w.n_occ;
    const int v = n - o;
    const int m = o * v;
    if (v <= 0 || o <= 0)
        throw std::invalid_argument("TS requires occupied and virtual orbitals");
    require_success(cublasCreate(&blas_));
    require_success(cublasSetStream(blas_, s));

    ATV_CUDA_CHECK(cudaMallocHost(&published, sizeof(int)));
    kernel.resize(static_cast<size_t>(n) * n * n * n);
    rhs.resize(m);
    work.resize(4 * m);
    temp.resize(3 * n * n);
    density_.resize(n * n);
    overlap_.resize(n * n);
    info.resize(1);
    scalars.resize(count);
    scalars[one] = 1.;
    scalars[two] = 2.;
    scalars[four] = 4.;
    scalars[minus] = -1.;
    scalars[quarter] = .25;
}
void TsResponse::solve(const SCFWorkspace& w, const double* potential)
{
    const int n = w.n;
    const int o = w.n_occ;
    const int v = n - o;
    const int m = o * v;
    const int nn = n * n;
    auto* K = kernel.data().get();
    auto* z = rhs.data().get();
    auto* D = density_.data().get();
    auto* W = overlap_.data().get();
    auto* t = temp.data().get();
    auto* u = t + nn;
    auto* r = u + nn;
    const auto* co = w.C;
    const auto* cv = co + o * n;
    constexpr auto N = CUBLAS_OP_N;
    constexpr auto T = CUBLAS_OP_T;

    auto* s = scalars.data().get();
    auto* status = info.data().get();
    auto* res = work.data().get();
    auto* y = res + m;
    auto* p = y + m;
    auto* ap = p + m;
    require_success(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_DEVICE));
    auto gemm = [&](auto left, auto right, int rows, int cols, int k, const double* x, const double* b, double* out,
                    Scalar scale = one, Scalar accumulate = zero) {
        require_success(cublasDgemm(blas_, left, right, rows, cols, k, s + scale, x, left == N ? rows : k, b,
                                    right == N ? k : cols, s + accumulate, out, rows));
    };
    singlet<<<(static_cast<size_t>(nn) * nn + 255) / 256, 256, 0, stream>>>(n, w.ERI, K);
    gemm(N, N, n, o, n, potential, co, t);
    gemm(T, N, v, o, n, cv, t, res, four);
    const int blocks = (m + 255) / 256;
    auto residual = [&](int i) {
        precondition<<<blocks, 256, 0, stream>>>(m, v, w.eig, res, y, status);
        require_success(cublasDdot(blas_, m, res, 1, res, 1, s + rr));
        require_success(cublasDdot(blas_, m, res, 1, y, 1, s + rz));
        direction_step<<<1, 1, 0, stream>>>(s, status, i);
    };
    residual(0);
    constexpr int chunk = 4;
    for (int start = 0; start < 400; start += chunk)
    {
        {
            std::unique_lock lock(mutex);
            space.wait(lock, [this] { return terminal || outstanding < 2; });
            if (terminal)
                break;
        }
        for (int i = start; i < start + chunk; ++i)
        {
            direction<<<blocks, 256, 0, stream>>>(m, p, y, s, status);
            // K is symmetric within each AO pair. K:(Cv p Co^T)
            // therefore equals G(2(Cv p Co^T + Co p^T Cv^T)).
            gemm(N, N, n, o, v, cv, p, t);
            gemm(N, T, n, n, o, t, co, u);
            gemm(N, N, nn, 1, nn, K, u, r);
            gemm(N, N, n, o, n, r, co, t);
            gemm(T, N, v, o, n, cv, t, ap);
            add_gap<<<blocks, 256, 0, stream>>>(m, v, w.eig, p, ap, status);
            require_success(cublasDdot(blas_, m, p, 1, ap, 1, s + curvature));
            step_length<<<1, 1, 0, stream>>>(s, status);
            advance<<<blocks, 256, 0, stream>>>(m, z, res, p, ap, s, status);
            residual(i + 1);
        }
        ATV_CUDA_CHECK(cudaMemcpyAsync(published, status, sizeof(int), cudaMemcpyDeviceToHost, stream));
        {
            std::scoped_lock lock(mutex);
            ++outstanding;
        }
        ATV_CUDA_CHECK(cudaLaunchHostFunc(
            stream,
            [](void* data) {
                auto& self = *static_cast<TsResponse*>(data);
                std::scoped_lock lock(self.mutex);
                self.terminal = *self.published != 0;
                --self.outstanding;
                self.space.notify_one();
            },
            this));
    }
    // D = -sym(Cv z Co^T). W starts with the occupied energy weighted D.
    gemm(N, N, n, o, v, cv, z, t);
    gemm(N, T, n, n, o, t, co, D, minus);
    symmetrize<<<(nn + 255) / 256, 256, 0, stream>>>(n, D);
    weight<<<(m + 255) / 256, 256, 0, stream>>>(v, o, w.eig, z);
    gemm(N, N, n, o, v, cv, z, t);
    gemm(N, T, n, n, o, t, co, W, minus);
    // Move the induced Fock of -2 Co S_oo^x Co^T onto D by self-adjointness.
    ATV_CUDA_CHECK(cudaMemcpyAsync(r, potential, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    gemm(N, N, nn, 1, nn, K, D, r, quarter, one);
    gemm(N, N, n, o, n, r, co, t);
    gemm(T, N, o, o, n, co, t, u);
    gemm(N, N, n, o, o, co, u, t);
    gemm(N, T, n, n, o, t, co, W, two, one);
    symmetrize<<<(nn + 255) / 256, 256, 0, stream>>>(n, W);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void TsResponse::check() const
{
    if (info[0] <= 0)
        throw std::runtime_error("TS orbital response solve failed");
}
} // namespace ATV::cuda::scf::internal
