#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/ts_response.cuh"
#include <stdexcept>

namespace ATV::cuda::scf::internal {
namespace {
void require_success(int code) {
    if (code)
        throw std::runtime_error("TS adjoint BLAS or solver failure: "
                                 + std::to_string(code));
}
// The singlet kernel acting on a symmetric AO matrix is four times G.
__global__ void singlet(int n, const double* eri, double* k) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n * n * n * n)
        return;
    int i = p % n, j = p / n % n, a = p / n / n % n, b = p / n / n / n;
    k[p] = 4 * eri[p] - eri[i + n * (a + n * (j + n * b))]
           - eri[i + n * (b + n * (j + n * a))];
}
__global__ void gaps(int o, int v, const double* e, double* h) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < o * v)
        h[p * (o * v + 1)] += e[o + p % v] - e[p / v];
}
__global__ void symmetrize(int n, double* a) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n * n && p % n > p / n) {
        int q = p / n + n * (p % n);
        a[p] = a[q] = .5 * (a[p] + a[q]);
    }
}
__global__ void weight(int v, int o, const double* e, double* z) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < v * o)
        z[p] *= e[p / v];
}
} // namespace
TsResponse::~TsResponse() {
    if (solver)
        cusolverDnDestroy(solver);
    if (blas)
        cublasDestroy(blas);
}
void TsResponse::prepare(const SCFWorkspace& w, cudaStream_t s) {
    stream = s;
    const int n = w.n, o = w.n_occ, v = n - o, m = o * v;
    if (v <= 0 || o <= 0)
        throw std::invalid_argument(
            "TS requires occupied and virtual orbitals");
    require_success(cublasCreate(&blas));
    require_success(cublasSetStream(blas, s));
    require_success(cusolverDnCreate(&solver));
    require_success(cusolverDnSetStream(solver, s));
    kernel.resize(size_t(n) * n * n * n);
    first.resize(size_t(v) * n * n * n);
    second.resize(size_t(m) * n * n);
    hessian.resize(size_t(m) * m);
    rhs.resize(m);
    density.resize(n * n);
    overlap.resize(n * n);
    temp.resize(3 * n * n);
    pivots.resize(m);
    info.resize(2);
    int count;
    require_success(cusolverDnDgetrf_bufferSize(
        solver, m, m, hessian.data().get(), m, &count));
    work.resize(count);
}
void TsResponse::solve(const SCFWorkspace& w, const double* potential) {
    const int n = w.n, o = w.n_occ, v = n - o, m = o * v, nn = n * n;
    auto *K = kernel.data().get(), *H = hessian.data().get(),
         *z = rhs.data().get(), *D = density.data().get(),
         *W = overlap.data().get();
    auto *a = first.data().get(), *b = second.data().get(),
         *t = temp.data().get(), *u = t + nn, *r = u + nn;
    const auto *co = w.C, *cv = co + o * n;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    auto gemm = [&](auto left, auto right, int rows, int cols, int k,
                    const double* x, const double* y, double* out,
                    double scale = 1., double beta = 0.) {
        require_success(cublasDgemm(blas, left, right, rows, cols, k, &scale, x,
                                    left == N ? rows : k, y,
                                    right == N ? k : cols, &beta, out, rows));
    };
    singlet<<<(nn * nn + 255) / 256, 256, 0, stream>>>(n, w.ERI, K);
    // Contract the fastest index, rotating the transformed index to the end.
    gemm(T, N, n * nn, v, n, K, cv, a);
    gemm(T, N, nn * v, o, n, a, co, b);
    gemm(T, N, n * m, v, n, b, cv, a);
    gemm(T, N, v * m, o, n, a, co, H);
    gaps<<<(m + 255) / 256, 256, 0, stream>>>(o, v, w.eig, H);
    gemm(N, N, n, o, n, potential, co, t);
    gemm(T, N, v, o, n, cv, t, z, 4.);
    auto* status = info.data().get();
    require_success(cusolverDnDgetrf(solver, m, m, H, m, work.data().get(),
                                     pivots.data().get(), status));
    require_success(cusolverDnDgetrs(solver, N, m, 1, H, m, pivots.data().get(),
                                     z, m, status + 1));
    // D = -sym(Cv z Co^T). W starts with the occupied energy weighted D.
    gemm(N, N, n, o, v, cv, z, t);
    gemm(N, T, n, n, o, t, co, D, -1.);
    symmetrize<<<(nn + 255) / 256, 256, 0, stream>>>(n, D);
    weight<<<(m + 255) / 256, 256, 0, stream>>>(v, o, w.eig, z);
    gemm(N, N, n, o, v, cv, z, t);
    gemm(N, T, n, n, o, t, co, W, -1.);
    // Move the induced Fock of -2 Co S_oo^x Co^T onto D by self-adjointness.
    ATV_CUDA_CHECK(cudaMemcpyAsync(r, potential, nn * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    gemm(N, N, nn, 1, nn, K, D, r, .25, 1.);
    gemm(N, N, n, o, n, r, co, t);
    gemm(T, N, o, o, n, co, t, u);
    gemm(N, N, n, o, o, co, u, t);
    gemm(N, T, n, n, o, t, co, W, 2., 1.);
    symmetrize<<<(nn + 255) / 256, 256, 0, stream>>>(n, W);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void TsResponse::check() const {
    if (info[0] || info[1])
        throw std::runtime_error("TS orbital response solve failed");
}
} // namespace ATV::cuda::scf::internal
