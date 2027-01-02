/// @file cuda/semiempirical/gfn1_build.cu
/// @brief Expand the molecular basis and reserve GFN1 device storage.
#include "../../cpu/semiempirical/gfn1_basis.h"
#include "../../cpu/semiempirical/ipea_basis.h"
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
        s.size[i] = 1 + s.table[s.z[i]].shell[1].size + s.table[s.z[i]].shell[2].size;
}
__global__ void metadata(System s, const int* start)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= s.shells)
        return;
    int a = s.g.ipea.atom(i);
    int l = i - s.g.ipea.first(a);
    const auto& e = s.table[s.z[a]];
    auto sh = e.shell[l];
    sh.ao = start[a] + (l == 2 ? 4 : l);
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
        s.offset[s.shells] = s.n;
}
__global__ void scales(System s)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    const int m = s.shells;
    if (k < m * m)
    {
        int i = k / m;
        int j = k % m;
        const auto map = s.g.ipea;
        int a = map.atom(i);
        int b = map.atom(j);
        s.scale[k] = s.table[s.z[a]].scale[i - map.first(a)][s.z[b]][j - map.first(b)];
    }
}
} // namespace

template <class Method>
void internal::Gfn1Workspace::prepare(const BuildContext& ctx, const Method& method)
{
    constexpr bool ipea = std::is_same_v<Method, IPEA>;
    const std::string label = ipea ? "IPEA" : "GFN1";
    const auto element = [](int number) -> const auto& {
        if constexpr (ipea)
        {
            return cpu::semiempirical::internal::ipea_basis::element_row(number);
        }
        else
        {
            return basis::element_row(number);
        }
    };
    const auto scale_pair = [](const auto& row, int j, const auto& other, int k) {
        if constexpr (ipea)
        {
            return cpu::semiempirical::internal::ipea_basis::hscale_pair(row, j, other, k);
        }
        else
        {
            return basis::hscale_pair(row, j, other, k);
        }
    };
    std::vector<int> offsets;
    std::vector<int> centers;
    if constexpr (ipea)
    {
        offsets.push_back(0);
        const auto* list = ctx.runtime.md.pair_list;
        if (!list)
            throw std::invalid_argument("IPEA: register a NeighborList spanning the molecule");
        list->hooks->require_cluster_pairs();
        s.cutoff = units::convert(list->cutoff, ctx.runtime.units.physical().length(),
                                  units::PhysicalUnits::from_style("electronic").length()) *
                   units::kAngstromInBohr;
    }
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int a = s.atoms = ctx.frame.n_atoms();
    if (a <= 0 || !ctx.frame.atoms.atomic_number)
        throw std::invalid_argument(label + " needs a nonempty Frame with atomic_number for H/C/N/O");
    std::vector<int> z(a);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number, a * sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    long long electrons = -static_cast<long long>(method.charge());
    constexpr int species[] = {1, 6, 7, 8};
    for (int number : z)
    {
        if (std::ranges::find(species, number) == std::ranges::end(species))
        {
            throw std::invalid_argument(label + ": unsupported element Z=" + std::to_string(number) +
                                        " (H/C/N/O only)");
        }
        const auto& row = element(number);
        if constexpr (ipea)
        {
            centers.insert(centers.end(), row.n_shell, static_cast<int>(offsets.size() - 1));
            offsets.push_back(static_cast<int>(centers.size()));
        }
        electrons += row.n_val;
        s.n += row.n_ao;
        if (s.n > std::numeric_limits<int>::max() / s.n)
            throw std::invalid_argument(label + " orbital matrix exceeds the 32-bit index range");
    }
    const int n = s.n;
    const int m = s.shells = ipea ? static_cast<int>(centers.size()) : 2 * a;

    if constexpr (ipea)
    {
        if (electrons < 1 || electrons > 2 * n || electrons % 2)
            throw std::invalid_argument(label + " needs an even electron count within orbital capacity");
        // IPEA tabulates kB in Hartree/K for its 300 K occupations.
        width = cpu::semiempirical::basis_data::kIpeaEtempK * 3.166808578545117e-6;
        filling.emplace(n, electrons / 2, width / (units::kB_ev_per_k * units::kEvInHartree));
    }
    else
    {
        prepare_filling(electrons, method);
        n_alpha = static_cast<std::size_t>((electrons + method.multiplicity() - 1) / 2);
    }
    native.configure(ctx.runtime, ctx.frame, true);
    allocations.reserve(48);
    s.state = allocate<State>(1);
    s.z = allocate(a, z.data());
    Element table[9]{};
    std::vector<G::Primitive> primitives;
    const auto& ref = cpu::gpw::d3_molecular_reference();
    for (int number : species)
    {
        const auto& row = element(number);
        auto& e = table[number];
        e.atom = {row.rad * units::kAngstromInBohr, basis::d3_rcov_bohr(number), row.alpha, row.zeff};
        e.cubic = -row.gam3;
        e.references = ref.reference_count[number];
        e.radius = ref.rcov[number];
        e.r2r4 = ref.r2r4[number];
        std::copy_n(ref.reference_cn[number].data(), 7, e.cn);
        for (int partner : species)
            std::copy_n(ref.c6[number][partner].data(), 49, e.c6[partner]);
        basis::Shell shell[3];
        for (int j = 0; j < row.n_shell; ++j)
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
                const auto& other = element(partner);
                for (int k = 0; k < other.n_shell; ++k)
                {
                    e.scale[j][other.z][k] = scale_pair(row, j, other, k);
                }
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
    if constexpr (ipea)
    {
        s.g.ipea = {m, allocate(a + 1, offsets.data()), allocate(m, centers.data())};
        s.g.rows = s.rows = allocate<int>(a * a);
    }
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
    scc.emplace(a, n, s.g.ipea);
    check_blas(cublasCreate(&blas));
    // Conditional graph bodies cannot contain allocation nodes. Give
    // GEMM its scratch before capture, including for split-K reductions.
    constexpr size_t blas_bytes = 4 << 20;
    auto* blas_scratch = allocate<char>(blas_bytes);
    eigen.build(n, stream);

    if constexpr (ipea)
    {
        setup_solver(static_cast<int>(electrons / 2), stream, blas_bytes);
    }
    else if (n > linalg::EigenSolver::jacobi_limit)
    {
        setup_cholesky(stream);
    }
    check_blas(cublasSetStream(blas, orbital_stream ? orbital_stream : stream));
    check_blas(cublasSetWorkspace(blas, blas_scratch, blas_bytes));
    capture(ctx, method);
#ifndef ATV_GPU_HIP
    if (orbital_stream)
    {
        // Orthogonalization and final forces run outside the conditional graph.
        check_solver(cusolverDnSetStream(solver, stream));
        check_blas(cublasSetStream(blas, stream));
        check_blas(cublasSetWorkspace(blas, blas_scratch, blas_bytes));
    }
#endif
}
template void internal::Gfn1Workspace::prepare(const BuildContext&, const GFN1&);
template void internal::Gfn1Workspace::prepare(const BuildContext&, const IPEA&);
} // namespace ATV::cuda::semiempirical
