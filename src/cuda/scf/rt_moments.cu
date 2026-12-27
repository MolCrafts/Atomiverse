#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/rt_moments.cuh"

namespace ATV::cuda::scf::internal {
namespace {
__global__ void prepare(int* offsets, int ns, int stride, const int* starts,
                        const int* counts, double* nuclear, int atoms,
                        const int* charges, const double* xyz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= ns)
        offsets[i] =
            starts ? (i < ns ? starts[i] : starts[ns - 1] + counts[ns - 1])
                   : i * stride;
    if (i < 3 * atoms)
        atomicAdd(nuclear + i % 3, charges[i / 3] * xyz[i]);
}
} // namespace

RTMoments::~RTMoments() {
    if (position)
        cudaFree(position);
}

void RTMoments::launch(const SCFWorkspace& ws, cublasHandle_t handle,
                       cudaStream_t stream) {
    const int n = ws.n, nc = ws.n_cart;
    if (nc < n || (nc != n && !ws.d_c2s) || ws.max_l > 4 || ws.n_shells <= 0)
        throw std::invalid_argument("RTTDHF inconsistent Cartesian RHF basis "
                                    "or unsupported angular momentum");
    const int scratch = ws.d_c2s ? 3 * nc * (nc + n) : 0;
    ATV_CUDA_CHECK(
        device_malloc(&position, (3 * n * n + 3 + scratch) * sizeof(double)
                                     + (ws.n_shells + 1) * sizeof(int)));
    nuclear = position + 3 * n * n;
    double* cart = ws.d_c2s ? nuclear + 3 : position;
    auto* offsets = reinterpret_cast<int*>(nuclear + 3 + scratch);
    ATV_CUDA_CHECK(cudaMemsetAsync(nuclear, 0, 3 * sizeof(double), stream));
    prepare<<<(std::max(ws.n_shells + 1, 3 * ws.natm) + 127) / 128, 128, 0,
              stream>>>(offsets, ws.n_shells, ws.n_prim, ws.d_prim_off,
                        ws.d_nprim, nuclear, ws.natm, ws.d_atom_Z,
                        ws.d_atom_pos);
    auto basis = ws;
    basis.n = nc;
    launch_position_integrals(cart, basis, offsets, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    if (!ws.d_c2s)
        return;
    // Reuse RHF's overlap-normalized transform T for all three T^t r T.
    const double one = 1., zero = 0.;
    double* tmp = cart + 3 * nc * nc;
    if (cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, nc, n, nc,
                                  &one, cart, nc, nc * nc, ws.d_c2s, nc, 0,
                                  &zero, tmp, nc, nc * n, 3)
            != CUBLAS_STATUS_SUCCESS
        || cublasDgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, nc,
                                     &one, ws.d_c2s, nc, 0, tmp, nc, nc * n,
                                     &zero, position, n, n * n, 3)
               != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RTTDHF spherical position transform failed");
}
} // namespace ATV::cuda::scf::internal
