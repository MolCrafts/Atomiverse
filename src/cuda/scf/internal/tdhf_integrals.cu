#include "../response_scratch.cuh"
#include "atomiverse/cuda/scf/internal/tdhf_integrals.cuh"
#include <algorithm>
namespace ATV::cuda::scf::internal
{
TdhfIntegrals::TdhfIntegrals(const SCFWorkspace& ws) : ws_(ws)
{
    // Bound the two largest intermediates independently of the pair count.
    constexpr int elements = (512 << 20) / sizeof(double);
    batch_ = std::min(ws.n_occ, elements / (ws.n * ws.n * ws.n));
}
size_t TdhfIntegrals::scratch_size() const
{
    const int n = ws_.n;
    const int o = ws_.n_occ;
    const int v = n - o;
    return static_cast<size_t>(batch_) * n * (n * n + std::max(o, v) * n + o * v);
}
void TdhfIntegrals::transform(cublasHandle_t blas, double* scratch, double* ovov, double* oovv) const
{
    const auto& ws = ws_;
    const int n = ws.n;
    const int o = ws.n_occ;
    const int v = n - o;
    const int n2 = n * n;
    const int n3 = n * n2;
    const int m = o * v;
    const double* co = ws.C;
    const double* cv = co + n * o;
    double* second = scratch + static_cast<size_t>(batch_) * n3;
    double* third = second + static_cast<size_t>(batch_) * n2 * std::max(o, v);
    constexpr auto N = CUBLAS_OP_N;
    constexpr auto T = CUBLAS_OP_T;
    const double one = 1;
    const double zero = 0;
    for (int start = 0; start < o; start += batch_)
    {
        int count = std::min(batch_, o - start);
        // ERI is [mu,nu,lambda,sigma] with mu contiguous. Transpose the
        // n by n^3 view so the next contraction acts on its partner nu.
        check_library(cublasDgemm(blas, T, N, n3, count, n, &one, ws.ERI, n, co + start * n, n, &zero, scratch, n3),
                      "mu");
        for (bool direct : {true, false})
        {
            int x = direct ? v : o;
            int y = direct ? o : v;
            check_library(
                cublasDgemm(blas, T, N, x, n2 * count, n, &one, direct ? cv : co, n, scratch, n, &zero, second, x),
                "nu");
            check_library(cublasDgemmStridedBatched(blas, N, N, x, y, n, &one, second, x, x * n, direct ? co : cv, n, 0,
                                                    &zero, third, x, m, n * count),
                          "lambda");
            check_library(cublasDgemmStridedBatched(blas, N, N, m, v, n, &one, third, m, m * n, cv, n, 0, &zero,
                                                    (direct ? ovov : oovv) + static_cast<size_t>(start) * m * v, m,
                                                    m * v, count),
                          "sigma");
        }
    }
}
} // namespace ATV::cuda::scf::internal
