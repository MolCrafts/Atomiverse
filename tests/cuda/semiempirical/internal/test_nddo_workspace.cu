/// @file tests/cuda/semiempirical/internal/test_nddo_workspace.cu
/// @brief Single-step NDDO density, spin mixing and workspace checks.
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
namespace sei = ATV::cuda::semiempirical::internal;

// The fixture carries the suite name (CamelCase of the file stem, also the
// struct sei::NddoWorkspace); every test of the file uses it.
class NddoWorkspace : public ::testing::Test
{
  public:
    sei::NddoWorkspace work{ATV::semiempirical::SemiEmpiricalMethod::AM1};
    void prepare_trimer()
    {
        ATV::cpu::Frame atoms(3);
        for (int i = 0; i < 3; ++i)
        {
            atoms.span(ATV::kAtom_atomic_number)[i] = 1;
            atoms.span(ATV::kAtom_mass)[i] = 1;
            atoms.span(ATV::kAtom_x)[i] = i;
            atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0;
        }
        auto frame = ATV::cpu::to_cuda(atoms);
        work.unpaired = 1;
        work.ensure(frame, stream);
        ATV::cuda::destroy(frame);
    }
    void prepare_hydrogen()
    {
        ATV::cpu::Frame atom(1);
        atom.span(ATV::kAtom_atomic_number)[0] = 1;
        atom.span(ATV::kAtom_mass)[0] = 1;
        atom.span(ATV::kAtom_x)[0] = atom.span(ATV::kAtom_y)[0] = atom.span(ATV::kAtom_z)[0] = 0;
        auto frame = ATV::cpu::to_cuda(atom);
        work.unpaired = 1;
        work.ensure(frame, stream);
        ATV::cuda::destroy(frame);
        ASSERT_EQ(cudaMemsetAsync(work.metrics, 0, sizeof(sei::NddoMetrics), stream), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(work.p, 0, 3 * sizeof(double), stream), cudaSuccess);
    }
    cudaStream_t stream = nullptr;
    double* data = nullptr;
    void* scratch = nullptr;
    std::size_t bytes = 0;
    void SetUp() override
    {
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&data, 19 * sizeof(double)), cudaSuccess);
        bytes = ATV::cuda::semiempirical::internal::density_residual_workspace_bytes(3);
        ASSERT_EQ(cudaMalloc(&scratch, bytes), cudaSuccess);
    }
    void TearDown() override
    {
        cudaStreamSynchronize(stream);
        cudaFree(scratch);
        cudaFree(data);
        cudaStreamDestroy(stream);
    }
    [[nodiscard]] double reduce(const std::array<double, 9>& a, const std::array<double, 9>& b) const
    {
        EXPECT_EQ(cudaMemcpyAsync(data, a.data(), sizeof(a), cudaMemcpyHostToDevice, stream), cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(data + 9, b.data(), sizeof(b), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ATV::cuda::semiempirical::internal::density_residual(3, data, data + 9, data + 18, scratch, bytes, stream);
        double result = -1;
        EXPECT_EQ(cudaMemcpyAsync(&result, data + 18, sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return result;
    }
};
// OpenMOPAC 23.2.5, AM1 UHF DOUBLET 1SCF XYZ, CHARGE=+1 (water)
// or -1 (carbon dioxide). Alpha and beta occupations from the AUX output.
TEST_F(NddoWorkspace, EnsureCountsIonicSpinOccupations)
{
    for (const int q : {1, -1})
    {
        ATV::cpu::Frame atoms(3);
        for (int i = 0; i < 3; ++i)
        {
            atoms.span(ATV::kAtom_atomic_number)[i] = q > 0 ? (i == 0 ? 8 : 1) : (i == 0 ? 6 : 8);
            atoms.span(ATV::kAtom_x)[i] = i;
            atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0;
        }
        auto frame = ATV::cpu::to_cuda(atoms);
        sei::NddoWorkspace ion(ATV::semiempirical::SemiEmpiricalMethod::AM1, q);
        ion.unpaired = 1;
        ion.ensure(frame, stream, false, true);
        // A single projection must already conserve the total electron
        // count, irrespective of the starting density or atom positions.
        ATV::cuda::Context ctx{};
        ctx.stream = stream;
        ion.standalone_neighbors.build(ctx, frame);
        ion.standalone_neighbors.launch(ctx, frame);
        ion.prepare(frame, ctx, 1);
        ion.diagonalize(stream);
        ion.density(stream);
        sei::atomic_charges(ion.n_atoms, ion.n, ion.atoms, ion.p, ion.charges, stream);
        std::array<double, 3> charges{};
        EXPECT_EQ(cudaMemcpyAsync(charges.data(), ion.charges, sizeof(charges), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ion.standalone_neighbors.destroy(ctx, frame);
        ATV::cuda::destroy(frame);
        EXPECT_NEAR(charges[0] + charges[1] + charges[2], q, 1e-10);
        EXPECT_EQ(ion.occupied, q > 0 ? 4 : 9);
        EXPECT_EQ(ion.beta_occupied, q > 0 ? 3 : 8);
    }
}

TEST_F(NddoWorkspace, DensityResidualReturnsMaximumComponentWithReusableScratch)
{
    const std::array<double, 9> a{1, .2, -.3, .2, 2, .5, -.3, .5, 1};
    auto b = a;
    b[2] -= .125;
    b[6] -= .125;
    b[4] += .0625;
    EXPECT_DOUBLE_EQ(reduce(a, b), .125);
    EXPECT_DOUBLE_EQ(reduce(b, b), 0);
    EXPECT_DOUBLE_EQ(reduce(b, a), .125);
}
TEST_F(NddoWorkspace, DensityResidualReportsNonfiniteAsInfinite)
{
    const std::array<double, 9> a{};
    auto b = a;
    b[4] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    b[4] = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    EXPECT_TRUE(std::isinf(reduce(b, b)));
    EXPECT_DOUBLE_EQ(reduce(a, a), 0);
}

TEST_F(NddoWorkspace, StagePreservesCapturedDensityAndIsolatesDiscard)
{
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    work.n = 2;
    work.p = data;
    work.pending_p = data + 4;
    work.accepted_p = data + 8;
    ASSERT_EQ(cudaMalloc(&work.matrices, 12 * sizeof(double)), cudaSuccess);
    work.c = work.matrices;
    work.pending_c = work.c + 4;
    work.accepted_c = work.c + 8;
    const std::array<double, 4> basis{0., 1., -1., 0.};
    ASSERT_EQ(cudaMemcpyAsync(work.c, basis.data(), sizeof(basis), cudaMemcpyHostToDevice, stream), cudaSuccess);
    const std::array<double, 4> density{1, .25, .25, 1};
    ASSERT_EQ(cudaMemcpyAsync(data, density.data(), sizeof(density), cudaMemcpyHostToDevice, stream), cudaSuccess);
    work.stage(stream);
    work.commit();
    ASSERT_EQ(work.p, data);
    ASSERT_EQ(cudaMemsetAsync(data, 0, sizeof(density), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.c, 0, sizeof(basis), stream), cudaSuccess);
    work.stage(stream);
    work.result.converged = work.forces_valid = true;
    work.result.forces_ev_a = {1., 2., 3.};
    work.discard();
    EXPECT_FALSE(work.result.converged);
    EXPECT_FALSE(work.forces_valid);
    EXPECT_TRUE(work.result.forces_ev_a.empty());
    EXPECT_TRUE(work.accepted);
    EXPECT_EQ(work.p, data);
    std::array<double, 4> accepted{};
    ASSERT_EQ(cudaMemcpyAsync(accepted.data(), work.accepted_p, sizeof(accepted), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(accepted, density);
    ASSERT_EQ(cudaMemcpy(accepted.data(), work.accepted_c, sizeof(basis), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(accepted, basis);
}

TEST_F(NddoWorkspace, PublishRejectsForceErrorsBeforeWritingFrame)
{
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    work.n = work.n_atoms = 1;
    work.p = data;
    ASSERT_EQ(cudaMemsetAsync(data, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.atoms, sizeof(sei::NDDOAtom)), cudaSuccess);
    const sei::NDDOAtom atom{0, 1, 1.};
    ASSERT_EQ(cudaMemcpyAsync(work.atoms, &atom, sizeof(atom), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.charges, sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.forces, 3 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
    ASSERT_EQ(cudaMallocHost(&work.host_metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
    // No charge, energy or force storage is accessible on the error path.
    ATV::cuda::Frame frame{};
    using ATV::cuda::ForceFault;
    ASSERT_EQ(cudaMalloc(&frame.force_fault, sizeof(ForceFault)), cudaSuccess);
    for (bool rotation : {false, true})
    {
        sei::NddoMetrics m{};
        m.verdict = ATV::Verdict::Converged;
        m.rotation_error = rotation;
        m.pair_error = static_cast<int>(!rotation);
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &m, sizeof(m), cudaMemcpyHostToDevice, stream), cudaSuccess);
        work.forces_valid = true;
        EXPECT_THROW(work.publish(frame, stream, false), std::runtime_error);
        EXPECT_FALSE(work.forces_valid);
        // A nested publication must be capturable, even on failure.
        ForceFault fault{};
        ASSERT_EQ(cudaMemcpyAsync(frame.force_fault, &fault, sizeof(fault), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        work.forces_valid = true;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        EXPECT_NO_THROW(work.publish(frame, stream, true));
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&fault, frame.force_fault, sizeof(fault), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(fault.kinds, ForceFault::kNddoForce);
        EXPECT_THROW(ATV::cuda::throw_if_force_fault(frame), std::runtime_error);
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    }
    EXPECT_EQ(cudaFree(frame.force_fault), cudaSuccess);
}

TEST_F(NddoWorkspace, DiagonalizeCapturesLargeFockMatrix)
{
    for (const int n : {513, 768})
    {
        SCOPED_TRACE(n);
        sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
        work.n = n;
        work.occupied = n / 2;
        ASSERT_EQ(cudaMalloc(&work.matrices, 2 * n * n * sizeof(double)), cudaSuccess);
        work.f = work.matrices;
        work.c = work.f + n * n;
        ASSERT_EQ(cudaMalloc(&work.eigenvalues, n * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&work.metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
        ATV::cuda::check_solver(cusolverDnCreate(&work.solver));
        ATV::cuda::check_solver(cusolverDnSetStream(work.solver, stream));
        ATV::cuda::check_blas(cublasCreate(&work.blas));
        ATV::cuda::check_blas(cublasSetStream(work.blas, stream));
        work.setup_solver();
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        EXPECT_NO_THROW(work.diagonalize(stream));
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

        // Dirichlet second difference couples every adjacent pair of blocks.
        // Eigenvalues are 2 - 2 cos(j pi/(n+1)), spectral norm below four.
        std::vector<double> a(n * n);
        std::vector<double> vectors(n * n);
        std::vector<double> values(n);
        const auto bytes = a.size() * sizeof(double);
        sei::NddoMetrics status{};
        // Reverse the coupling on replay. The spectrum is unchanged but
        // the orbitals must follow the new matrix.
        for (double coupling : {-1., 1., 0.})
        {
            std::ranges::fill(a, 0.);
            for (int i = 0; i < n; ++i)
            {
                a[i * n + i] = 2.;
                if (i + 1 < n)
                    a[i * n + i + 1] = coupling;
            }
            ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);

            ASSERT_EQ(cudaMemcpyAsync(&status, work.metrics, sizeof(status), cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(
                cudaMemcpyAsync(values.data(), work.eigenvalues, n * sizeof(double), cudaMemcpyDeviceToHost, stream),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(vectors.data(), work.c, bytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
            const double one = 1.;
            const double zero = 0.;
            ATV::cuda::check_blas(cublasDgemm(work.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, work.c, n, work.c, n,
                                              &zero, work.f, n));
            ASSERT_EQ(cudaMemcpyAsync(a.data(), work.f, bytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(status.eigen_info, 0);
            ASSERT_TRUE(std::ranges::is_sorted(values));
            double orthogonal = 0.;
            double residual = 0.;
            for (int j = 0; j < n; ++j)
            {
                ASSERT_NEAR(values[j], 2. - 2. * std::abs(coupling) * std::cos((j + 1) * std::acos(-1.) / (n + 1)),
                            1.e-11);
                double norm = 0.;
                for (int i = 0; i < n; ++i)
                {
                    const int k = j * n + i;
                    const double r = (2. - values[j]) * vectors[k] + coupling * (i ? vectors[k - 1] : 0.) +
                                     coupling * (i + 1 < n ? vectors[k + 1] : 0.);
                    norm += r * r;
                    ASSERT_TRUE(std::isfinite(a[k]));
                    orthogonal = std::max(orthogonal, std::abs(a[k] - static_cast<double>(i == j)));
                }
                ASSERT_TRUE(std::isfinite(norm));
                residual = std::max(residual, std::sqrt(norm) / 4.);
            }
            EXPECT_LT(orthogonal, 1.e-12);
            EXPECT_LT(residual, 1.e-11);
        }

        // A weak occupied-virtual coupling has a known projector even
        // though rotations within either degenerate space are arbitrary.
        std::ranges::fill(a, 0.);
        std::ranges::fill(vectors, 0.);
        for (int i = 0; i < n; ++i)
        {
            vectors[i * n + i] = 1.;
            a[i * n + i] = i < work.occupied ? -1. : 1.;
        }
        constexpr double coupling = 8.e-5;
        a[n - 1] = coupling;
        ASSERT_EQ(cudaMemcpyAsync(work.c, vectors.data(), bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(vectors.data(), work.c, bytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        double projector = 0.;
        for (int j = 0; j < work.occupied; ++j)
            projector += vectors[j * n] * vectors[j * n + n - 1];
        EXPECT_NEAR(projector, -.5 * coupling / std::hypot(1., coupling), 1.e-15);

        // A projector rotation can leave the diagonal at +/-1. The
        // published outer roots must include the second-order shift.
        ASSERT_EQ(cudaMallocHost(&work.host_metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
        if (work.spectrum_work_size)
            ASSERT_EQ(cudaMalloc(&work.scratch, work.spectrum_work_size * sizeof(double)), cudaSuccess);
        work.download_orbitals(stream);
        const auto& levels = work.result.orbital_energies_ev;
        ASSERT_EQ(levels.size(), static_cast<std::size_t>(n));
        EXPECT_NEAR(levels.front(), -std::hypot(1., coupling), 1.e-11);
        EXPECT_NEAR(levels.back(), std::hypot(1., coupling), 1.e-11);
        EXPECT_NEAR(work.result.homo_lumo_gap_ev, 2., 1.e-11);

        a[0] = std::numeric_limits<double>::quiet_NaN();
        ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&status, work.metrics, sizeof(status), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_NE(status.eigen_info, 0);
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    }
}

TEST(NddoMetrics, MeasureAcceptsBothThresholdsAtTheBudget)
{
    sei::NddoMetrics m;
    m.energy_delta = HUGE_VAL;
    m.cap = 2;
    m.dtol = 1e-10;
    m.etol = 1e-12;
    sei::begin_vote(m);
    ASSERT_TRUE(m.valid);
    EXPECT_EQ(m.verdict, ATV::Verdict::Continue);
    m.energy_delta = 1e-12;
    m.density_delta = 1e-10;
    m.cap = 2;
    m.dtol = 1e-10;
    m.etol = 1e-12;
    sei::begin_vote(m);
    EXPECT_EQ(m.verdict, ATV::Verdict::Converged);
    EXPECT_EQ(m.iterations, 2);
}

TEST(NddoMetrics, MeasureRejectsInvalidIteratesBeforeConvergence)
{
    sei::NddoMetrics good;
    good.iterations = 1;
    for (int fault = 0; fault < 6; ++fault)
    {
        auto m = good;
        switch (fault)
        {
        case 0:
            m.pair_error = 1;
            break;
        case 1:
            m.eigen_info = -1;
            break;
        case 2:
            m.energy = NAN;
            break;
        case 3:
            m.density_delta = HUGE_VAL;
            break;
        case 4:
            m.energy_delta = HUGE_VAL;
            break;
        default:
            m.iterations = 0;
            m.energy_delta = NAN;
            break;
        }
        m.cap = 3;
        m.dtol = 1e-10;
        m.etol = 1e-12;
        sei::begin_vote(m);
        EXPECT_FALSE(m.valid);
        EXPECT_EQ(m.verdict, ATV::Verdict::Stop);
    }
}

TEST(NddoMetrics, MeasureExhaustsWithEitherResidualAboveTolerance)
{
    for (bool density : {false, true})
    {
        sei::NddoMetrics m;
        m.iterations = 1;
        (density ? m.density_delta : m.energy_delta) = 1;
        m.cap = 2;
        m.dtol = 1e-10;
        m.etol = 1e-12;
        sei::begin_vote(m);
        EXPECT_TRUE(m.valid);
        EXPECT_EQ(m.verdict, ATV::Verdict::Stop);
    }
}

TEST(NddoStep, LaunchPublishesOnlyTheRequestedCheckFromTheGraph)
{
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    ATV::Plan<ATV::cuda::Component> plan;
    const int check = ATV::slot_of(ATV::nddo::Phase::check);
    plan.slots.resize(work.stages.size());
    plan.slots[check].ops.push_back({&work.stages[check]});
    work.setup_observers(plan, 2);
    EXPECT_EQ(work.checks, nullptr);
    plan.slots[check].ops.push_back({&work.criterion});
    work.setup_observers(plan, 2);
    ASSERT_NE(work.checks, nullptr);
    work.checks[0] = {};
    work.checks[1] = {};
    work.checks[1].energy = -4.5;
    work.checks[1].energy_delta = .125;
    work.checks[1].density_delta = .25;
    ATV::cuda::Context ctx{};
    ATV::cuda::Frame frame{};
    ATV::ConvergenceMetrics metrics{};
    ctx.loop.metrics = &metrics;
    work.stages[check].launch({ctx, frame, check, 1});
    EXPECT_DOUBLE_EQ(metrics.energy, -4.5);
    EXPECT_DOUBLE_EQ(metrics.energy_change, .125);
    EXPECT_DOUBLE_EQ(metrics.residual, .25);
}

TEST_F(NddoWorkspace, ConstructorRecordsExplicitMethod)
{
    using ATV::semiempirical::SemiEmpiricalMethod;
    for (const auto method :
         {SemiEmpiricalMethod::AM1, SemiEmpiricalMethod::RM1, SemiEmpiricalMethod::MNDO, SemiEmpiricalMethod::PM3})
    {
        sei::NddoWorkspace workspace(method);
        EXPECT_EQ(workspace.method, method);
        EXPECT_EQ(workspace.result.method, method);
        EXPECT_EQ(workspace.matrices, nullptr);
        EXPECT_FALSE(workspace.accepted);
        EXPECT_FALSE(workspace.pending);
    }
}

TEST_F(NddoWorkspace, ConstructorRejectsInvalidMethod)
{
    using ATV::semiempirical::SemiEmpiricalMethod;
    EXPECT_THROW(sei::NddoWorkspace(static_cast<SemiEmpiricalMethod>(-1)), std::invalid_argument);
}

#ifdef ATV_CUDA_PRECISION_DOUBLE
TEST_F(NddoWorkspace, CaptureAcceptsRestrictedSpectraAcrossSolverSizes)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    // The public entry captures a conditional SCF graph before any spectrum
    // can be read. A stand-alone diagonalization does not exercise that graph.
    constexpr double xyz[3][3] = {{0., 0., 0.}, {.96, 0., 0.}, {-.24, .93, .1}};
    for (int waters : {16, 32, 85, 86})
    {
        SCOPED_TRACE(testing::Message() << 6 * waters << " orbitals");
        ATV::cpu::Frame atoms(3 * waters);
        for (int i = 0; i < 3 * waters; ++i)
        {
            const int w = i / 3;
            const int layer = w / 16;
            const int site = i % 3;
            atoms.span(ATV::kAtom_atomic_number)[i] = site == 0 ? 8 : 1;
            atoms.span(ATV::kAtom_mass)[i] = site == 0 ? 15.999 : 1.008;
            atoms.span(ATV::kAtom_tag)[i] = i + 1;
            atoms.span(ATV::kAtom_x)[i] = 4 * (w % 4) + xyz[site][0];
            atoms.span(ATV::kAtom_y)[i] = 4 * (w / 4 % 4) + xyz[site][1];
            atoms.span(ATV::kAtom_z)[i] = 4 * layer + xyz[site][2];
        }
        auto frame = ATV::cpu::to_cuda(atoms);
        for (const auto method : {Method::AM1, Method::RM1, Method::MNDO, Method::PM3})
        {
            SCOPED_TRACE(ATV::semiempirical::nddo_method_name(method));
            sei::NddoWorkspace restricted(method);
            restricted.ensure(frame, stream);
            EXPECT_NO_THROW(restricted.capture(frame, stream));
        }
        ATV::cuda::destroy(frame);
    }
}

TEST_F(NddoWorkspace, ReleaseClearsOutputViewsBeforeResizing)
{
    prepare_hydrogen();
    EXPECT_EQ(work.rows.atoms(), 1);
    EXPECT_EQ(work.rows.size(), 0);
    work.release();
    EXPECT_EQ(work.rows.view().invalid, nullptr);
    EXPECT_EQ(work.host_output, nullptr);
    EXPECT_EQ(work.eigenvalues, nullptr);
    EXPECT_EQ(work.charges, nullptr);
    EXPECT_EQ(work.forces, nullptr);
    prepare_trimer();
    EXPECT_EQ(work.rows.atoms(), 3);
    EXPECT_EQ(work.rows.size(), 3);
    EXPECT_NE(work.rows.view().entries, nullptr);
    EXPECT_NE(work.host_output, nullptr);
    EXPECT_EQ(work.forces, work.charges + work.n_atoms);
}

TEST_F(NddoWorkspace, DiagonalizeRefinesGappedBasisAndRestartsOnFailure)
{
    ATV::cpu::Frame atoms(2);
    for (int i = 0; i < 2; ++i)
    {
        atoms.span(ATV::kAtom_atomic_number)[i] = 1;
        atoms.span(ATV::kAtom_x)[i] = .74 * i;
        atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0.;
    }
    auto frame = ATV::cpu::to_cuda(atoms);
    work.ensure(frame, stream);
    ATV::cuda::destroy(frame);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    work.diagonalize(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    // For F = [-d v; v d], the negative-energy projector is (I - F / hypot(d,v))/2.
    auto solve = [&](double d, double v, bool warm, bool restart) {
        sei::NddoMetrics m;
        m.basis_ready = warm;
        const double f[] = {-d, v, v, d};
        double c[] = {1., 0., 0., 1.};
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &m, sizeof(m), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(f), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.c, c, sizeof(c), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(c, work.c, sizeof(c), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&m, work.metrics, sizeof(m), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(m.eigen_info, 0);
        EXPECT_EQ(m.full_solves, static_cast<int>(restart));
        if (warm && d > .25)
            EXPECT_GT(m.refinement_steps, 1);
        EXPECT_NEAR(c[0] * c[1], -.5 * v / std::hypot(d, v), 1.e-13);
        EXPECT_NEAR(c[0] * c[0] + c[1] * c[1], 1., 1.e-13);
        EXPECT_NEAR(c[2] * c[2] + c[3] * c[3], 1., 1.e-13);
        EXPECT_NEAR(c[0] * c[2] + c[1] * c[3], 0., 1.e-13);
    };
    solve(1., .01, false, true);
    solve(1., .01, true, false);
    solve(.1, .01, true, true);
    // The amplitudes converge, but two polar steps leave a measurable Gram error.
    solve(1., .1, true, true);
    solve(1., .6, true, true);
    solve(1., -.01, true, false);
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

TEST_F(NddoWorkspace, DiagonalizeRejectsNonfiniteBetaAndMasksBothPlanes)
{
    prepare_hydrogen();
    const double focks[] = {-2, std::numeric_limits<double>::quiet_NaN()};
    ASSERT_EQ(cudaMemcpyAsync(work.f, focks, sizeof(focks), cudaMemcpyHostToDevice, stream), cudaSuccess);
    work.diagonalize(stream);
    double values[2];
    ASSERT_EQ(cudaMemcpyAsync(values, work.eigenvalues, sizeof(values), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(sei::NddoMetrics), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(work.host_metrics->failed);
    for (int spin = 0; spin < 2; ++spin)
    {
        EXPECT_EQ(work.host_metrics->spin_info[spin], 0);
        EXPECT_DOUBLE_EQ(values[spin], 1);
    }
}

// One resident iteration of a closed-shell ion, for an outside policy. Each
// replay takes the extrapolated Fock matrix that the test leaves in force_p.
struct ResidentIon
{
    sei::NddoWorkspace work;
    ATV::cuda::Frame frame;
    ATV::cuda::Context ctx{};
    sei::NddoMetrics before{};

    ResidentIon(const ATV::cpu::Frame& atoms, int charge, cudaStream_t stream)
        : work(ATV::semiempirical::SemiEmpiricalMethod::AM1, charge), frame(ATV::cpu::to_cuda(atoms))
    {
        ctx.stream = stream;
        work.ensure(frame, stream, false, true);
        work.standalone_neighbors.build(ctx, frame);
        work.standalone_neighbors.launch(ctx, frame);
        work.prepare(frame, ctx, 100);
        work.capture(frame, stream);
        EXPECT_EQ(cudaMemsetAsync(work.spin_history, 0, 12 * sizeof(double) * work.n * work.n, stream), cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(&before, work.metrics, sizeof(before), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        before.iterations = 1;
        before.previous_energy = 0;
        before.external = true;
    }
    ResidentIon(const ResidentIon&) = delete;
    ResidentIon& operator=(const ResidentIon&) = delete;
    ~ResidentIon()
    {
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
        work.standalone_neighbors.destroy(ctx, frame);
        ATV::cuda::destroy(frame);
    }
    [[nodiscard]] sei::NddoMetrics iterate() const
    {
        auto* const stream = static_cast<cudaStream_t>(ctx.stream);
        sei::NddoMetrics after{};
        EXPECT_EQ(cudaMemcpyAsync(work.metrics, &before, sizeof(before), cudaMemcpyHostToDevice, stream), cudaSuccess);
        EXPECT_EQ(cudaGraphLaunch(work.graph, stream), cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(&after, work.metrics, sizeof(after), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return after;
    }
};

TEST_F(NddoWorkspace, IterateIonRotatesOrSolvesByGap)
{
    // H3+ has one doubly occupied orbital. The projector is twice the
    // outer product of the lowest eigenvector of each test matrix.
    ATV::cpu::Frame atoms(3);
    for (int i = 0; i < 3; ++i)
    {
        atoms.span(ATV::kAtom_atomic_number)[i] = 1;
        atoms.span(ATV::kAtom_mass)[i] = 1;
        atoms.span(ATV::kAtom_x)[i] = i;
        atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0;
    }
    const ResidentIon ion(atoms, 1, stream);
    // The occupied orbital starts 0.2 rad away from (1,0,1)/sqrt(2), towards
    // the second AO, and the norms carry an FP32 roundoff.
    const double inner = (1. + 1e-7) * std::cos(.2);
    const double outer = (1. + 1e-7) * std::sin(.2);
    const double half = std::sqrt(.5);
    const std::array<double, 9> start{inner * half,  outer, inner * half, -outer * half, inner,
                                      -outer * half, half,  0.,           -half};
    // A wide gap needs rotations alone. A gap of 1e-9 eV goes to the eigensolver,
    // which replaces the sentinel. The next wide gap rotates again.
    for (const bool narrow : {false, true, false})
    {
        const double middle = narrow ? -1. - 1e-9 : 0.;
        const std::array<double, 9> f{0, 0, -1, 0, middle, 0, -1, 0, 0};
        const double sentinel = 42.;
        ASSERT_EQ(cudaMemcpyAsync(ion.work.c, start.data(), sizeof(start), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(ion.work.eigenvalues, &sentinel, sizeof(double), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        for (int step = 0; step < (narrow ? 1 : 4); ++step)
        {
            ASSERT_EQ(cudaMemcpyAsync(ion.work.force_p, f.data(), sizeof(f), cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            const auto after = ion.iterate();
            EXPECT_EQ(after.iterations, 2);
            EXPECT_FALSE(after.ion_retry);
        }
        std::array<double, 9> density{};
        double lowest = 0;
        ASSERT_EQ(cudaMemcpyAsync(density.data(), ion.work.p, sizeof(f), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&lowest, ion.work.eigenvalues, sizeof(double), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_NEAR(lowest, narrow ? middle : sentinel, 1e-13);
        for (int i = 0; i < 9; ++i)
        {
            const double expected = narrow ? (i == 4 ? 2. : 0.) : (i / 3 != 1 && i % 3 != 1 ? 1. : 0.);
            EXPECT_NEAR(density[i], expected, 1e-13);
        }
    }
}

// The resident iteration adds up the Fock matrix of its own density. The
// separate stages are checked against the CPU matrices in test_nddo_fock.cu
// and test_nddo_two_electron.cu. Methanoate has every kind of AO pair.
TEST_F(NddoWorkspace, IterateIonMatchesSeparateFockAndEnergy)
{
    ATV::cpu::Frame atoms(4);
    constexpr int z[] = {6, 8, 8, 1};
    constexpr double xyz[][3] = {{.01, .02, -.03}, {1.1, .62, .05}, {-1.12, .6, -.04}, {.03, -1.1, .2}};
    for (int i = 0; i < 4; ++i)
    {
        atoms.span(ATV::kAtom_atomic_number)[i] = z[i];
        atoms.span(ATV::kAtom_mass)[i] = 1;
        atoms.span(ATV::kAtom_x)[i] = xyz[i][0];
        atoms.span(ATV::kAtom_y)[i] = xyz[i][1];
        atoms.span(ATV::kAtom_z)[i] = xyz[i][2];
    }
    ResidentIon ion(atoms, -1, stream);
    ion.work.fock(ion.frame, stream);
    const std::size_t nn = ion.work.n * ion.work.n;
    ASSERT_EQ(cudaMemcpyAsync(ion.work.force_p, ion.work.f, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream),
              cudaSuccess);
    const auto after = ion.iterate();
    std::vector<double> resident(nn);
    std::vector<double> separate(nn);
    ASSERT_EQ(cudaMemcpyAsync(resident.data(), ion.work.f, nn * sizeof(double), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ion.work.fock(ion.frame, stream);
    ion.work.check(stream);
    sei::NddoMetrics expected{};
    ASSERT_EQ(cudaMemcpyAsync(separate.data(), ion.work.f, nn * sizeof(double), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&expected, ion.work.metrics, sizeof(expected), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_NEAR(after.energy, expected.energy, 1e-10);
    for (std::size_t i = 0; i < nn; ++i)
        EXPECT_NEAR(resident[i], separate[i], 1e-11) << i;
}

TEST_F(NddoWorkspace, DiagonalizeCapturesOccupiedProjectorsAcrossGapChanges)
{
    prepare_trimer();
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    work.diagonalize(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    // The narrow beta gap cannot be resolved within the SP2 budget.
    // Reverse the level order to rule out reuse of the first projector.
    for (double middle : {0., -1. - 1e-9, 1.})
    {
        double f[] = {-1, 0, 0, 0, middle, 0, 0, 0, 1, -1, 0, 0, 0, middle, 0, 0, 0, 1};
        if (middle == 1.)
        {
            // Rotate the lowest and highest levels by 45 degrees.
            for (int base : {0, 9})
            {
                f[base] = f[base + 8] = 0;
                f[base + 2] = f[base + 6] = -1;
                f[base + 4] = 0;
            }
        }
        // Replaying a graph must clear both bounds and retry votes.
        sei::NddoMetrics previous{};
        previous.spectral_bound[0] = previous.spectral_bound[1] = 1e8;
        previous.spin_info[0] = previous.spin_info[1] = 1;
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &previous, sizeof(previous), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(f), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        double result[18];
        ASSERT_EQ(cudaMemcpyAsync(result, work.next, sizeof(result), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(previous), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (double bound : work.host_metrics->spectral_bound)
            EXPECT_DOUBLE_EQ(bound, std::max(1.0, std::abs(middle)));
        for (int i = 0; i < 18; ++i)
        {
            auto expected = static_cast<double>(i == 0 || i == 4 || i == (middle < -1 ? 13 : 9));
            if (middle == 1.)
                expected = i % 9 == 4 ? static_cast<double>(i == 4) : (i % 9 % 2 == 0 ? 0.5 : 0.);
            EXPECT_NEAR(result[i], expected, 1e-13);
        }
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}

TEST_F(NddoWorkspace, DensityClearsReusedEmptyBetaPlane)
{
    prepare_hydrogen();
    const double orbitals[] = {1, 1};
    ASSERT_EQ(cudaMemcpyAsync(work.c, orbitals, sizeof(orbitals), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.next, orbitals, sizeof(orbitals), cudaMemcpyHostToDevice, stream), cudaSuccess);
    work.density(stream);
    double density[3];
    ASSERT_EQ(cudaMemcpyAsync(density, work.p, sizeof(density), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_DOUBLE_EQ(density[0], 1);
    EXPECT_DOUBLE_EQ(density[1], 1);
    EXPECT_DOUBLE_EQ(density[2], 0);
}

TEST_F(NddoWorkspace, DensityMasksInvalidOrbitalsAfterConvergence)
{
    prepare_hydrogen();
    double bad[] = {std::numeric_limits<double>::quiet_NaN(), 1};
    for (int done : {0, 1})
    {
        sei::NddoMetrics initial{};
        initial.converged = done;
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.c, bad, sizeof(bad), cudaMemcpyHostToDevice, stream), cudaSuccess);
        work.density(stream);
        ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(work.host_metrics->failed, 1 - done);
        EXPECT_EQ(work.host_metrics->converged, done);
    }
}

TEST_F(NddoWorkspace, DensityRejectsIncorrectProjectorTrace)
{
    prepare_hydrogen();
    ASSERT_EQ(cudaMemsetAsync(work.c, 0, 2 * sizeof(double), stream), cudaSuccess);
    work.density(stream);
    ASSERT_EQ(
        cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(sei::NddoMetrics), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->failed, 1);
}

TEST_F(NddoWorkspace, CheckRejectsStationaryEnergyWithUnresolvedSpinDensity)
{
    prepare_hydrogen();
    sei::NddoMetrics initial{};
    initial.trial_delta = 1e-11;
    work.criterion.set_tolerances(1e-10, 1e-10);
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream), cudaSuccess);
    work.check(stream);
    work.criterion.judge_spins(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->failed, 0);
    EXPECT_DOUBLE_EQ(work.host_metrics->energy_delta, 0);
    EXPECT_EQ(work.host_metrics->converged, 0);
}

TEST_F(NddoWorkspace, CheckPublishesResidualsBeforeCriterionVotes)
{
    prepare_hydrogen();
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream), cudaSuccess);
    work.check(stream);
    sei::NddoMetrics measured{};
    ASSERT_EQ(cudaMemcpyAsync(&measured, work.metrics, sizeof(measured), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    work.criterion.judge_spins(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(measured), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(measured.iterations, 1);
    EXPECT_DOUBLE_EQ(measured.energy_delta, 0);
    EXPECT_DOUBLE_EQ(measured.density_delta, 0);
    EXPECT_EQ(measured.converged, 0);
    EXPECT_EQ(work.host_metrics->converged, 1);
}

TEST_F(NddoWorkspace, CheckSumsBothPhysicalSpinEnergiesBeforeMixing)
{
    prepare_trimer();
    sei::NddoMetrics initial{};
    initial.nuclear_energy = 7;
    double p[27]{};
    double h[9]{};
    double f[18]{};
    p[9] = p[17] = p[22] = 1;
    h[0] = h[4] = h[8] = -2;
    f[0] = -3;
    f[8] = -5;
    f[13] = -6;
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.p, p, sizeof(p), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.h, h, sizeof(h), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(f), cudaMemcpyHostToDevice, stream), cudaSuccess);
    work.check(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    // Alpha contributes -6, beta -4, plus the single nuclear term.
    EXPECT_DOUBLE_EQ(work.host_metrics->energy, -3);
}

TEST_F(NddoWorkspace, CheckMixesBothSpinsWithCommonPulayWeights)
{
    prepare_trimer();
    ASSERT_EQ(cudaMemsetAsync(work.metrics, 0, sizeof(sei::NddoMetrics), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, 9 * sizeof(double), stream), cudaSuccess);
    double p[27]{};
    p[0] = 2;
    p[4] = p[9] = p[13] = p[18] = 1;
    ASSERT_EQ(cudaMemcpyAsync(work.p, p, sizeof(p), cudaMemcpyHostToDevice, stream), cudaSuccess);
    // Orthogonal errors in opposite spins with squared norms in ratio 1:4.
    // Minimize w0² + 4 w1² subject to w0 + w1 = 1.
    double first[18]{};
    double second[18]{};
    first[2] = first[6] = 1;
    second[11] = second[15] = 2;
    for (const auto* f : {first, second})
    {
        ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(first), cudaMemcpyHostToDevice, stream), cudaSuccess);
        work.check(stream);
    }
    double mixed[18];
    ASSERT_EQ(cudaMemcpyAsync(mixed, work.f, sizeof(mixed), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int i = 0; i < 18; ++i)
        EXPECT_NEAR(mixed[i], 0.8 * first[i] + 0.2 * second[i], 1e-14);
}

TEST_F(NddoWorkspace, CheckRestartsSingularHistoryWithNewestFocks)
{
    prepare_hydrogen();
    // Two distinct Focks with identical zero commutators. Keep the density
    // residual nonzero so both checks reach the Pulay step.
    sei::NddoMetrics initial{};
    initial.trial_delta = 1;
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream), cudaSuccess);
    work.check(stream);
    const double newest[] = {2, 3};
    ASSERT_EQ(cudaMemcpyAsync(work.f, newest, sizeof(newest), cudaMemcpyHostToDevice, stream), cudaSuccess);
    work.check(stream);
    double f[2];
    ASSERT_EQ(cudaMemcpyAsync(f, work.f, sizeof(f), cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->iterations, 2);
    EXPECT_EQ(work.host_metrics->failed, 0);
    EXPECT_DOUBLE_EQ(f[0], 2);
    EXPECT_DOUBLE_EQ(f[1], 3);
}
#else
TEST_F(NddoWorkspace, EnsureRejectsReducedPrecisionForOpenShell)
{
    work.unpaired = 1;
    EXPECT_THROW(work.ensure(ATV::cuda::Frame{}, stream), std::invalid_argument);
}
#endif
} // namespace
