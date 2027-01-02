/// @file cuda/semiempirical/gfn1_build.cu
/// @brief Expand the molecular basis and reserve GFN1 device storage.
#include "../../cpu/semiempirical/gfn1_basis.h"
#include "../../cpu/semiempirical/ipea_basis.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "gfn1_workspace.cuh"
#include <algorithm>
#include <array>
#include <limits>

namespace ATV::cuda::semiempirical
{
using namespace gfn1;
namespace
{
namespace basis = ATV::cpu::semiempirical::internal::basis;
// Elements covered by the parameter tables on the device.
template <class Method>
constexpr std::array<int, 6> species{1, 6, 7, 8, 9, 17};
template <>
constexpr std::array<int, 4> species<IPEA>{1, 6, 7, 8};

__global__ void metadata(System s)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= s.shells)
        return;
    const int a = s.g.layout.atom[i];
    const int l = i - s.g.layout.first[a];
    const auto& e = s.table[s.z[a]];
    auto sh = e.shell[l];
    sh.ao = s.offset[i];
    s.shell[i] = sh;
    s.neutral[i] = e.neutral[l];
    for (int j = 0; j < sh.size; ++j)
        s.ao_shell[sh.ao + j] = i;
    if (!l)
    {
        s.atom[a] = e.atom;
        s.cubic[a] = e.cubic;
    }
}
__global__ void scales(System s)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    const int m = s.shells;
    if (k < m * m)
    {
        int i = k / m;
        int j = k % m;
        const auto layout = s.g.layout;
        const int a = layout.atom[i];
        const int b = layout.atom[j];
        s.scale[k] = s.table[s.z[a]].scale[i - layout.first[a]][s.z[b]][j - layout.first[b]];
    }
}
} // namespace

template <class Method>
void internal::Gfn1Workspace::prepare(const BuildContext& ctx, const Method& method)
{
    constexpr bool ipea = std::is_same_v<Method, IPEA>;
    const std::string label = ipea ? "IPEA" : "GFN1";
    const std::string supported = ipea ? " H/C/N/O" : " H/C/N/O/F/Cl";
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
    const auto* list = ctx.runtime.md.pair_list;
    if (!list)
        throw std::invalid_argument(label + ": register a NeighborList spanning the molecule");
    list->hooks->require_cluster_pairs();
    s.cutoff = units::convert(list->cutoff, ctx.runtime.units.physical().length(),
                              units::PhysicalUnits::from_style("electronic").length()) *
               units::kAngstromInBohr;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int a = s.atoms = ctx.frame.n_atoms();
    if (a <= 0 || !ctx.frame.atoms.atomic_number)
        throw std::invalid_argument(label + " needs a nonempty Frame with atomic_number for" + supported);
    std::vector<int> z(a);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number, a * sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    long long electrons = -static_cast<long long>(method.charge());
    constexpr auto& elements = species<Method>;
    std::vector<int> first{0};
    std::vector<int> centers;
    std::vector<int> offsets{0};
    for (int atom = 0; atom < a; ++atom)
    {
        const int number = z[atom];
        if (std::ranges::find(elements, number) == elements.end())
        {
            throw std::invalid_argument(label + ": unsupported element Z=" + std::to_string(number) + " (only" +
                                        supported + ")");
        }
        const auto& row = element(number);
        electrons += row.n_val;
        first.push_back(first.back() + row.n_shell);
        for (int l = 0; l < row.n_shell; ++l)
        {
            centers.push_back(atom);
            offsets.push_back(offsets.back() + 2 * row.ang[l] + 1);
        }
        s.n = offsets.back();
        if (s.n > std::numeric_limits<int>::max() / s.n)
            throw std::invalid_argument(label + " orbital matrix exceeds the 32-bit index range");
    }
    const int n = s.n;
    const int m = s.shells = first.back();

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
        n_alpha = static_cast<std::size_t>((electrons + method.multiplicity() - 1) / 2);
    }
    native.configure(ctx.runtime, ctx.frame, true);
    allocations.reserve(48);
    s.state = allocate<State>(1);
    s.z = allocate(a, z.data());
    std::vector<Element> table(table_size);
    std::vector<G::Primitive> primitives;
    const auto& ref = cpu::gpw::d3_molecular_reference();
    for (int number : elements)
    {
        const auto& row = element(number);
        auto& e = table[number];
        e.atom = {row.rad * units::kAngstromInBohr, basis::d3_rcov_bohr(number), row.alpha, row.zeff};
        e.cubic = -row.gam3;
        e.references = ref.reference_count[number];
        e.radius = ref.rcov[number];
        e.r2r4 = ref.r2r4[number];
        std::copy_n(ref.reference_cn[number].data(), 7, e.cn);
        for (int partner : elements)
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
            for (int partner : elements)
            {
                const auto& other = element(partner);
                for (int k = 0; k < other.n_shell; ++k)
                {
                    e.scale[j][other.z][k] = scale_pair(row, j, other, k);
                }
            }
        }
    }
    s.table = allocate(table.size(), table.data());
    s.atom = allocate<G::Atom>(a);
    s.shell = allocate<G::Shell>(m);
    s.xyz = allocate<Vec>(a);
    s.field_shift = allocate<double>(a);
    s.grad = allocate<Vec>(a);
    s.weights = allocate<Weights>(a);
    s.scale = allocate<double>(m * m);
    s.g = {{m, allocate(first.size(), first.data()), allocate(centers.size(), centers.data())},
           s.atom,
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
    s.g.rows = s.rows = allocate<int>(a * a);
    s.g.ipea = ipea;
    s.offset = allocate(offsets.size(), offsets.data());
    s.ao_shell = allocate<int>(n);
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
    metadata<<<grid_size(m), kDefaultBlock, 0, stream>>>(s);
    scales<<<grid_size(m * m), kDefaultBlock, 0, stream>>>(s);
    ATV_CUDA_CHECK(cudaGetLastError());
    scc.emplace(a, n, s.g.layout, s.field_shift);
    if constexpr (!ipea)
        prepare_filling(electrons, method);
    check_blas(cublasCreate(&blas));
    blas_scratch = allocate<char>(blas_bytes);

#ifdef ATV_GPU_HIP
    const bool respond = false;
#else
    const bool respond = !populations().open_shell() && width > 0.;
#endif
    if (ipea || (respond && n > linalg::EigenSolver::jacobi_limit))
    {
        setup_solver(static_cast<int>(electrons / 2), stream);
    }
    else if (n > linalg::EigenSolver::jacobi_limit)
    {
        setup_cholesky(stream);
    }
    if constexpr (!ipea)
    {
        if (auto* handle = cholesky ? cholesky : solver)
            dense.reserve(handle, false, n, 1);
    }
    if (!newton || !cholesky)
        eigen.build(n, stream);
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
