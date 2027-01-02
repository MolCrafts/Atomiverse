/// @file cuda/semiempirical/dftb2.cu
/// @brief Elstner et al. (1998) molecular SCC loop in a conditional graph.
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/linalg/batched_eigen.cuh"
#include "atomiverse/cuda/semiempirical/dftb2.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include "dftb2_projector.cuh"
#include "dftb2_tables.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical
{
using namespace internal::dftb2;
namespace sk = internal::sk;
using cpu::semiempirical::DftbSkSet;

struct DFTB2::Workspace
{
    System s{};
    unit_boundary::ElectronicFrame native;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    linalg::BatchedEigen eigen;
    thrust::device_vector<Position> input;
    thrust::device_vector<sk::Site> sites;
    thrust::device_vector<sk::Table> tables;
    thrust::device_vector<double> packed, storage;
    thrust::device_vector<int> owners, neighbors;
    thrust::device_vector<sk::Bond> bonds, forces;
    thrust::device_vector<State> state;
    thrust::device_vector<double*> factor;
    thrust::device_vector<unsigned char> scratch, blas_work;
    size_t bytes = 0;
    double* repulsion = nullptr;
    double fraction = 0;

    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
    }

    void basis(const BuildContext& ctx, const DFTB2& method)
    {
        using namespace cpu::semiempirical::basis_data;
        int m = s.rows.atoms = ctx.frame.n_local();
        if (m < 1 || m > 46340 || m != ctx.frame.n_all() || !ctx.frame.atoms.atomic_number)
            throw std::invalid_argument("DFTB2 requires a nonempty molecule with atomic numbers and 32-bit indices");
        std::vector<int> species(m);
        ATV_CUDA_CHECK(cudaMemcpyAsync(species.data(), ctx.frame.atoms.atomic_number, m * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        s.rows.threeob = method.sk_set() == DftbSkSet::ThreeOb;
        std::vector<sk::Site> host;
        std::vector<int> atom;
        int valence = 0;
        for (int a = 0; a < m; ++a)
        {
            auto append = [&](const auto& elements, double scale) {
                const auto* row = std::ranges::find_if(elements, [&](const auto& e) { return e.z == species[a]; });
                if (row == std::end(elements))
                    throw std::invalid_argument("CUDA DFTB2 supports H/C/N/O only");
                host.push_back(
                    {row->z, s.n, row->n_ao, row->n_val, scale * row->e_s, scale * row->e_p, scale * row->hubbard_u});
                atom.insert(atom.end(), row->n_ao, a);
                s.n += row->n_ao;
                valence += static_cast<int>(row->n_val);
            };
            if (s.rows.threeob)
            {
                append(kDftb3obElements, units::kHartreeInEv);
            }
            else
            {
                append(kDftbElements, 1.);
            }
        }
        if (s.n > 46340)
            throw std::invalid_argument("DFTB2: orbital matrix exceeds 32-bit indexing");
        auto electrons = static_cast<long long>(valence) - method.charge();
        if (electrons < 0 || electrons % 2 || electrons > 2 * s.n)
            throw std::invalid_argument("DFTB2: closed shell needs an even electron count within the basis");
        s.occ = static_cast<int>(electrons / 2);
        fraction = -static_cast<double>(method.charge()) / valence;
        sites = host;
        owners = atom;
        s.sites = sites.data().get();
        s.owner = owners.data().get();
        std::vector<sk::Table> index(81);
        std::vector<double> data;
        if (s.rows.threeob)
        {
            sk::pack_threeob(index, data);
        }
        else
        {
            sk::pack_mio(index, data);
        }
        tables = index;
        packed = data;
    }

    void prepare(const BuildContext& ctx, const DFTB2& method)
    {
        if (!ctx.runtime.md.pair_list)
            throw std::invalid_argument("DFTB2: register a NeighborList covering the molecule");
        ctx.runtime.md.pair_list->hooks->require_cluster_pairs();
        stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        native.configure(ctx.runtime, ctx.frame, true);
        basis(ctx, method);
        int m = s.rows.atoms;
        size_t nn = static_cast<size_t>(s.n) * s.n;
        size_t mm = static_cast<size_t>(m) * m;
        state.resize(1);
        s.state = state.data().get();
        neighbors.resize(mm);
        s.rows.neighbors = neighbors.data().get();
        bonds.resize(mm);
        forces.resize(m);
        storage.resize(7 * nn + s.n + 2 * mm + (3 + 2 * depth) * m);
        s.h0 = storage.data().get();
        s.overlap = s.h0 + nn;
        s.transform = s.overlap + nn;
        s.matrix = s.transform + nn;
        s.tmp = s.matrix + nn;
        s.coeff = s.tmp + nn;
        s.density = s.coeff + nn;
        s.levels = s.density + nn;
        repulsion = s.levels + s.n;
        s.rows.gamma = repulsion + mm;
        s.rows.excess = s.rows.gamma + mm;
        s.rows.potential = s.rows.excess + m;
        s.out = s.rows.potential + m;
        s.diff = s.out + m;
        s.history = s.diff + depth * m;
        factor.resize(1);
        factor[0] = s.matrix;
        check_blas(cublasCreate(&blas));
        check_blas(cublasSetStream(blas, stream));
        blas_work.resize(4 << 20);
        check_blas(cublasSetWorkspace(blas, blas_work.data().get(), blas_work.size()));
        check_solver(cusolverDnCreate(&solver));
        check_solver(cusolverDnSetStream(solver, stream));
        if (!purify())
            eigen.reserve(solver, false, s.n, 1);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, s.out, &s.state->energy, m, stream));
        scratch.resize(bytes);
        capture(method);
    }

    void product(const double* a, const double* b, double* c, int cols, int k, cublasOperation_t left = CUBLAS_OP_N,
                 cublasOperation_t right = CUBLAS_OP_N, double scale = 1) const
    {
        const double zero = 0;
        check_blas(cublasDgemm(blas, left, right, s.n, cols, k, &scale, a, s.n, b, s.n, &zero, c, s.n));
    }

    // Above a warp, the library can read a norm on the host. For a
    // gapped closed shell only the occupied projector is needed.
    [[nodiscard]] bool purify() const { return s.n > warp::kSubgroupSize; }

    void projector() const
    {
        int n = s.n;
        cudaStreamCaptureStatus status{};
        cudaGraph_t body{};
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
        cudaGraphConditionalHandle inner{};
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&inner, body, 0, cudaGraphCondAssignDefault));
        radius<<<n, threads, 0, stream>>>(s);
        start_projector<<<1, threads, 0, stream>>>(s, inner);
        seed<<<(n * n + threads - 1) / threads, threads, 0, stream>>>(s);

        const cudaGraphNode_t* tails = nullptr;
        size_t count = 0;
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
        if (count != 1)
            throw std::logic_error("DFTB2: unexpected projector capture dependencies");
        auto* dependency = tails[0];
        cudaGraph_t captured{};
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        params.conditional.handle = inner;
        cudaGraphNode_t node{};
        ATV_CUDA_CHECK(cudaGraphAddNode(&node, body, &dependency, nullptr, 1, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal));
        trace<<<1, threads, 0, stream>>>(s);
        product(s.coeff, s.coeff, s.tmp, n, n, CUBLAS_OP_N, CUBLAS_OP_T);
        correct<<<n, threads, 0, stream>>>(s);
        check_projector<<<1, threads, 0, stream>>>(s, inner);
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(
            cudaStreamBeginCaptureToGraph(stream, body, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
        product(s.transform, s.coeff, s.tmp, n, n);
        product(s.tmp, s.transform, s.density, n, n, CUBLAS_OP_N, CUBLAS_OP_T, 2);
    }

    void iteration(const DFTB2& method, cudaGraphConditionalHandle again)
    {
        int m = s.rows.atoms;
        int n = s.n;
        potential<<<m, threads, 0, stream>>>(s.rows);
        hamiltonian<<<(n * n + threads - 1) / threads, threads, 0, stream>>>(s);
        product(s.matrix, s.transform, s.tmp, n, n);
        product(s.transform, s.tmp, s.matrix, n, n, CUBLAS_OP_T);
        if (purify())
        {
            projector();
        }
        else
        {
            eigen.launch(solver, n, s.matrix, s.levels, &s.state->eigen, stream);
            if (s.occ)
            {
                product(s.transform, s.matrix, s.coeff, s.occ, n);
                product(s.coeff, s.coeff, s.density, n, s.occ, CUBLAS_OP_N, CUBLAS_OP_T, 2);
            }
        }
        populations<<<m, threads, 0, stream>>>(s, method.mix_beta());
        gram<<<depth, threads, 0, stream>>>(s);
        decide<<<1, threads, 0, stream>>>(s, {method.tol()}, method.max_iter(), again);
        update<<<(m + threads - 1) / threads, threads, 0, stream>>>(s);
    }

    void capture(const DFTB2& method)
    {
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle again{};
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&again, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        params.conditional.handle = again;
        cudaGraphNode_t node{};
        ATV_CUDA_CHECK(cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params));
        auto* body = params.conditional.phGraph_out[0];
        ATV_CUDA_CHECK(
            cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t result{};
        try
        {
            iteration(method, again);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        catch (...)
        {
            cudaStreamEndCapture(stream, &result);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &result));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }

    void evaluate(const LaunchContext& ctx, Frame& frame)
    {
        int n = s.n;
        int m = s.rows.atoms;
        int blocks = (m + threads - 1) / threads;
        int tiles = (m * m + 3) / 4;
        auto* error = &s.state->error;
        const auto* list = ctx.runtime.md.pair_list;
        if (!list || !list->cl_mask)
            throw std::runtime_error("DFTB2 needs a full molecular NeighborList");
        size_t matrix_bytes = static_cast<size_t>(n) * n * sizeof(double);
        ATV_CUDA_CHECK(cudaMemsetAsync(s.state, 0, sizeof(State), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(s.rows.neighbors, -1, neighbors.size() * sizeof(int), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(s.h0, 0, 2 * matrix_bytes, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(s.rows.gamma, 0, neighbors.size() * sizeof(double), stream));
        internal::molecular_rows<<<list->num_clusters * 8, threads, 0, stream>>>(*list, s.rows, error);
        initialize<<<(n * n + threads - 1) / threads, threads, 0, stream>>>(s, fraction);
        sk::diagonal<<<blocks, threads, 0, stream>>>(frame.atoms, m, s.sites, n, s.h0, s.overlap, error);
        sk::pairs<false><<<tiles, threads, 0, stream>>>(frame.atoms, ctx.runtime.host_box, m, s.sites,
                                                        tables.data().get(), packed.data().get(), n, s.h0, s.overlap,
                                                        repulsion, nullptr, error, s.rows);

        // Factor S once. X = L^-T gives X^T S X = I for every iteration.
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.matrix, s.overlap, matrix_bytes, cudaMemcpyDeviceToDevice, stream));
        check_solver(
            cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_LOWER, n, factor.data().get(), n, &s.state->factor, 1));
        const double one = 1;
        check_blas(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n,
                               &one, s.matrix, n, s.transform, n));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));

        // Accepted output populations determine the explicit Coulomb and
        // overlap derivatives. Retain the levels of the last diagonalization.
        potential<<<m, threads, 0, stream>>>(s.rows);
        auto* bond = ctx.forces_requested ? bonds.data().get() : nullptr;
        auto* force = ctx.forces_requested ? forces.data().get() : nullptr;
        if (ctx.forces_requested)
        {
            if (purify())
            {
                // With R the orthogonal projector and X = L^-T, tmp
                // still holds XR. W = 2 XR (X^T H X) X^T.
                product(s.tmp, s.matrix, s.coeff, n, n);
                product(s.coeff, s.transform, s.matrix, n, n, CUBLAS_OP_N, CUBLAS_OP_T, 2);
            }
            else if (s.occ)
            {
                weight<<<(n * s.occ + threads - 1) / threads, threads, 0, stream>>>(s);
                product(s.tmp, s.coeff, s.matrix, n, s.occ, CUBLAS_OP_N, CUBLAS_OP_T, 2);
            }
            else
            {
                ATV_CUDA_CHECK(cudaMemsetAsync(s.matrix, 0, matrix_bytes, stream));
            }
            sk::pairs<true><<<tiles, threads, 0, stream>>>(frame.atoms, ctx.runtime.host_box, m, s.sites,
                                                           tables.data().get(), packed.data().get(), n, s.density,
                                                           s.matrix, nullptr, bond, error, s.rows);
        }
        contract<<<m, threads, 0, stream>>>(s, repulsion, bond, force);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch.data().get(), bytes, s.out, &s.state->energy, m, stream));
        publish<<<blocks, threads, 0, stream>>>(frame.atoms, frame.force_fault,
                                                ctx.energy_requested ? frame.scalars : nullptr, s, force);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

DFTB2::DFTB2(DftbSkSet sk_set, int charge) : SccControls("DFTB2", 50, .3), sk_set_(sk_set), charge_(charge)
{
    if (sk_set != DftbSkSet::MioSketch && sk_set != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB2 requires mio or 3ob parameters");
}
DFTB2::~DFTB2() = default;
void DFTB2::require_changeable_() const
{
    if (work_)
        throw std::logic_error("DFTB2: set SCC controls before building the device graph");
}
void DFTB2::invalidate_results() noexcept
{
    clear_results_();
    mutable_scc_iterations_() = 0;
    residual_ = std::numeric_limits<double>::quiet_NaN();
}
void DFTB2::build(const BuildContext& ctx)
{
    invalidate_results();
    auto workspace = std::make_unique<Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void DFTB2::destroy(const DestroyContext& /*ctx*/) { work_.reset(); }

void DFTB2::upload_geometry(std::span<const Position> positions, double angstrom_per_unit)
{
    auto& w = *work_;
    w.input.assign(positions.begin(), positions.end());
    w.s.rows.input = w.input.data().get();
    w.s.rows.scale = angstrom_per_unit;
}

void DFTB2::launch(const LaunchContext& ctx)
{
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime, ctx.frame);
    work_->evaluate(ctx, scope.frame());
    scope.publish();
}

void DFTB2::on_retrieve(const BuildContext& ctx)
{
    invalidate_results();
    auto& s = work_->s;
    State st{};
    ATV_CUDA_CHECK(cudaMemcpy(&st, s.state, sizeof(st), cudaMemcpyDeviceToHost));
    if (st.error == 1)
        throw std::invalid_argument("DFTB2: invalid geometry or changed species");
    if (st.error == 2)
        throw std::runtime_error("DFTB2: register a NeighborList covering the entire molecule");
    if (st.error == -4)
    {
        throw std::runtime_error("DFTB2: SCC did not converge in " + std::to_string(st.iterations) +
                                 " iterations. Raise max_iter or lower the mixing fraction.");
    }
    if (st.eigen && work_->purify())
        throw std::runtime_error("DFTB2: density purification failed. Check that the closed shell has a gap.");
    if (st.factor || st.eigen)
        throw std::runtime_error("DFTB2: overlap factorization or eigensolver failed");
    if (st.error || !std::isfinite(st.energy))
        throw std::runtime_error("DFTB2: non-finite result");
    int m = s.rows.atoms;
    auto& charges = mutable_charges_();
    charges.resize(m);
    ATV_CUDA_CHECK(cudaMemcpy(charges.data(), s.rows.excess, m * sizeof(double), cudaMemcpyDeviceToHost));
    for (double& q : charges)
        q = -q;
    if (!mutable_standalone_forces_().empty())
    {
        static_assert(sizeof(sk::Bond) == 3 * sizeof(double));
        ATV_CUDA_CHECK(cudaMemcpy(mutable_standalone_forces_().data(), work_->forces.data().get(), m * sizeof(sk::Bond),
                                  cudaMemcpyDeviceToHost));
    }
    mutable_scc_iterations_() = st.iterations;
    residual_ = st.residual;
    set_energy_ev_(st.energy);
    accept_results_(ctx);
}
} // namespace ATV::cuda::semiempirical
