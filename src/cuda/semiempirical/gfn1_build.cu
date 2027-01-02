/// @file cuda/semiempirical/gfn1_build.cu
/// @brief Expand the molecular basis and reserve GFN1 device storage.
#include "../../cpu/semiempirical/gfn1_basis.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "gfn1_workspace.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <limits>

namespace ATV::cuda::semiempirical
{
using namespace gfn1;
namespace
{
namespace basis = ATV::cpu::semiempirical::internal::basis;
__global__ void sizes(System s)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < s.atoms)
        s.size[i] = 1 + s.table[s.z[i]].shell[1].size;
}
__global__ void metadata(System s, const int* start)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= 2 * s.atoms)
        return;
    int a = i / 2;
    int l = i % 2;
    const auto& e = s.table[s.z[a]];
    auto sh = e.shell[l];
    sh.ao = start[a] + l;
    s.shell[i] = sh;
    s.offset[i] = sh.ao;
    s.neutral[i] = e.neutral[l];
    for (int j = 0; j < sh.size; ++j)
        s.ao_shell[sh.ao + j] = i;
    if (!l)
    {
        s.atom[a] = e.atom;
        s.cubic[a] = e.cubic;
    }
    if (!i)
        s.offset[2 * s.atoms] = s.n;
}
__global__ void scales(System s)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    const int m = 2 * s.atoms;
    if (k < m * m)
    {
        int i = k / m;
        int j = k % m;
        s.scale[k] = s.table[s.z[i / 2]].scale[i % 2][s.z[j / 2]][j % 2];
    }
}
} // namespace

GFN1::Workspace::~Workspace()
{
    if (cholesky)
        cusolverDnDestroy(cholesky);
    if (blas)
        cublasDestroy(blas);
    for (auto* ptr : allocations)
        cudaFree(ptr);
}

void GFN1::Workspace::prepare(const BuildContext& ctx, const GFN1& method)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int a = s.atoms = ctx.frame.n_atoms();
    if (a <= 0 || !ctx.frame.atoms.atomic_number)
        throw std::invalid_argument("GFN1 needs a nonempty Frame with atomic_number for H/C/N/O");
    std::vector<int> z(a);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number, a * sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    long long electrons = -static_cast<long long>(method.charge());
    // The device geometry and pair tables require two shells per element.
    constexpr int species[] = {1, 6, 7, 8};
    for (int number : z)
    {
        if (std::ranges::find(species, number) == std::ranges::end(species))
        {
            throw std::invalid_argument("GFN1: unsupported element Z=" + std::to_string(number) + " (H/C/N/O only)");
        }
        const auto& row = basis::element_row(number);
        electrons += row.n_val;
        s.n += row.n_ao;
        if (s.n > std::numeric_limits<int>::max() / s.n)
            throw std::invalid_argument("GFN1 orbital matrix exceeds the 32-bit index range");
    }
    const int n = s.n;
    const int m = 2 * a;
    prepare_filling(electrons, method);
    n_alpha = (electrons + method.multiplicity() - 1) / 2;
    native.configure(ctx.runtime, ctx.frame, true);
    allocations.reserve(48);
    s.state = allocate<State>(1);
    s.z = allocate(a, z.data());
    Element table[9]{};
    std::vector<G::Primitive> primitives;
    const auto& ref = cpu::gpw::d3_molecular_reference();
    for (int number : species)
    {
        const auto& row = basis::element_row(number);
        auto& e = table[number];
        e.atom = {row.rad * units::kAngstromInBohr, basis::d3_rcov_bohr(number), row.alpha, row.zeff};
        e.cubic = -row.gam3;
        e.references = ref.reference_count[number];
        e.radius = ref.rcov[number];
        e.r2r4 = ref.r2r4[number];
        std::copy_n(ref.reference_cn[number].data(), 7, e.cn);
        for (int partner : species)
            std::copy_n(ref.c6[number][partner].data(), 49, e.c6[partner]);
        basis::Shell shell[2];
        for (int j = 0; j < 2; ++j)
        {
            shell[j].l = row.ang[j];
            basis::fill_shell_prims(shell[j], row, j, row.valence[j] ? nullptr : &shell[0]);
            e.shell[j] = {0,
                          2 * row.ang[j] + 1,
                          static_cast<int>(primitives.size()),
                          static_cast<int>(shell[j].prim.size()),
                          row.level[j],
                          row.kcn[j],
                          row.shpoly[j],
                          row.gam * row.lgam[j]};
            for (auto prim : shell[j].prim)
                primitives.push_back({prim.a, prim.c});
            e.neutral[j] = row.refocc[j];
            for (int partner : species)
            {
                const auto& other = basis::element_row(partner);
                for (int k = 0; k < 2; ++k)
                    e.scale[j][other.z][k] = basis::hscale_pair(row, j, other, k);
            }
        }
    }
    s.table = allocate(9, table);
    s.atom = allocate<G::Atom>(a);
    s.shell = allocate<G::Shell>(m);
    s.xyz = allocate<Vec>(a);
    s.grad = allocate<Vec>(a);
    s.weights = allocate<Weights>(a);
    s.scale = allocate<double>(m * m);
    s.g = {s.atom,
           s.shell,
           allocate(primitives.size(), primitives.data()),
           s.scale,
           s.xyz,
           allocate<double>(m),
           allocate<double>(m * m),
           allocate<double>(m * m),
           allocate<double>(n * n),
           allocate<double>(n * n),
           allocate<Vec>(n * n),
           allocate<double>(a)};
    s.offset = allocate<int>(m + 1);
    s.ao_shell = allocate<int>(n);
    s.size = allocate<int>(a);
    auto* start = allocate<int>(a);
    s.cubic = allocate<double>(a);
    s.charges = allocate<double>(a);
    for (auto* ptr : {&s.neutral, &s.q, &s.out, &s.v})
        *ptr = allocate<double>(m);
    s.depth = cpu::semiempirical::internal::gfn1_history_depth(m);
    s.diff = allocate<double>(m * s.depth);
    s.history = allocate<double>(m * s.depth);
    s.occ = allocate<double>(2 * n);
    s.eps = s.occ + n;
    scratch = allocate<double>(a);
    for (auto* ptr : {&u, &x, &h, &tmp, &p, &w, &c, &orth})
        *ptr = allocate<double>(n * n);
    info = allocate<int>(2);
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, s.size, start, a, stream));
    auto* scan = allocate<char>(bytes);
    sizes<<<grid_size(a), kDefaultBlock, 0, stream>>>(s);
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan, bytes, s.size, start, a, stream));
    metadata<<<grid_size(m), kDefaultBlock, 0, stream>>>(s, start);
    scales<<<grid_size(m * m), kDefaultBlock, 0, stream>>>(s);
    ATV_CUDA_CHECK(cudaGetLastError());
    scc.emplace(a, n);
    check_blas(cublasCreate(&blas));
    check_blas(cublasSetStream(blas, stream));
    // Conditional graph bodies cannot contain allocation nodes. Give
    // GEMM its scratch before capture, including for split-K reductions.
    constexpr size_t blas_bytes = 4 << 20;
    check_blas(cublasSetWorkspace(blas, allocate<char>(blas_bytes), blas_bytes));
    eigen.build(n, stream);
    // Above the small dense Jacobi limit, avoid diagonalizing the
    // geometry-only overlap. X = L^-T gives X^T S X = I for S = L L^T.
    if (n > linalg::EigenSolver::jacobi_limit)
    {
        check_solver(cusolverDnCreate(&cholesky));
        check_solver(cusolverDnSetStream(cholesky, stream));
        check_solver(cusolverDnDpotrf_bufferSize(cholesky, CUBLAS_FILL_MODE_LOWER, n, u, n, &factor_size));
        factor_work = allocate<double>(factor_size);
    }
    capture(ctx, method);
}
} // namespace ATV::cuda::semiempirical
