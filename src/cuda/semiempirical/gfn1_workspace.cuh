/// @brief Device views, graph ownership and shared storage of the GFN1 stages.
#pragma once
#include "../../cpu/semiempirical/gfn1_mixing.h"
#include "../../cpu/semiempirical/gfn1_symmetry.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/linalg/batched_eigen.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_response.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_spin_response.cuh"
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include <optional>

namespace ATV::cuda::semiempirical
{
namespace gfn1
{
using G = internal::Gfn1Geometry;
using Vec = G::Vector;
using cpu::semiempirical::internal::gfn1_max_history;

// Atomic numbers up to chlorine index the element rows.
inline constexpr int table_size = 18;
struct Element
{
    G::Atom atom;
    G::Shell shell[3];
    double neutral[3], cubic, scale[3][table_size][3];
    int references;
    double radius, r2r4, cn[7], c6[table_size][49];
};
struct Weights
{
    double w[7], dw[7], dedcn;
    Vec gradient;
};
enum class SpectrumStep
{
    coarse,
    reference,
    refine,
    diagonalize
};

struct Projection
{
    static constexpr int steps = 40;
    double radius;
    double trace[steps + 1];
    int defect;
    double trace_change;
};

struct State
{
    cpu::semiempirical::internal::Gfn1Symmetry symmetry{};
    unsigned rejected = 0;
    int error = 0, iterations = 0, count = 0, first = 0;
    bool more = false;
    internal::ResponseStep response{};
    bool predictor = false;
    int thermal_steps = 0;
    double previous_residual = 0;
    // Newton steps for thermal open shells.
    int eigen_info = 0;
    double newton_residual = 0;
    bool reject_newton = false, reuse_jacobian = false;
    ConvergenceMetrics metrics;
    double entropy = 0, trace = 0, internal = 0, energy = 0, previous = 0, nuclear = 0;
    Projection projection{};
    double gram[gfn1_max_history][gfn1_max_history]{}, coef[gfn1_max_history + 1]{};
};
struct System
{
    int atoms, n, depth, shells;
    int* rows;
    double cutoff;
    State* state;
    const Element* table;
    int *z, *offset, *ao_shell;
    G g;
    G::Atom* atom;
    G::Shell* shell;
    double *scale, *neutral, *cubic, *field_shift, *q, *out, *v, *charges, *occ, *eps;
    double *history, *diff;
    Vec *xyz, *grad;
    const driver::internal::InputGeometry::Position* input = nullptr;
    double input_to_bohr = 0;
    Weights* weights;
};

// Capture one traversal of the borrowed SCC plan. The stream replays only
// complete iterations, and never queues another one after a terminal vote.
class SccDriver final : public cuda::Driver<ATV::scc::Phase>
{
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaGraphConditionalHandle again{};
    int budget = 0;
    SpectrumStep step = SpectrumStep::diagonalize;
    int occupied = 0;
    double tolerance = 0.;
    void validate_components() const override
    {
        if (criteria_.size() != 1 || !has_convergence_criterion())
            throw std::logic_error("GFN1 requires one charge residual criterion");
    }

  public:
    SccDriver() = default;
    SccDriver(const SccDriver&) = delete;
    SccDriver& operator=(const SccDriver&) = delete;
    ~SccDriver() override;
    [[nodiscard]] SpectrumStep spectrum_step() const { return step; }
    void check(State* state, int depth, int final_solves, cudaStream_t stream);
    void capture(const BuildContext& ctx, int max_scc, int pairs, double tol);
    void solve(cudaStream_t stream) { ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream)); }
    void release(const DestroyContext& ctx) { destroy_borrowed_(ctx.runtime, ctx.frame); }
};
} // namespace gfn1

namespace internal
{
class IpeaProjector;
}
struct internal::Gfn1Workspace
{
    gfn1::System s{};
    unit_boundary::ElectronicFrame native;
    std::vector<void*> allocations;
    linalg::EigenSolver eigen;
    std::optional<internal::Gfn1Filling> filling;
    std::optional<internal::Gfn1SpinResponse> newton;
    linalg::BatchedEigen dense;
    std::optional<internal::Gfn1Scc> scc;
    cublasHandle_t blas{};
    // Conditional graph bodies cannot allocate, so GEMM gets its scratch here.
    static constexpr std::size_t blas_bytes = 4 << 20;
    char* blas_scratch{};
    cusolverDnHandle_t solver{};
    double** factor_batch{};
    std::unique_ptr<IpeaProjector> projector;
    cudaStream_t orbital_stream{};
    double* reference_shifts{};
    cusolverDnHandle_t cholesky{};
    int factor_size = 0;
    double* factor_work{};
    double* reference_h{};
    std::size_t n_alpha{};
    gfn1::SccDriver loop;
    int* info{};
    double *u{}, *x{}, *h{}, *tmp{}, *p{}, *w{}, *c{}, *orth{}, *scratch{};
    Gfn1Workspace();
    Gfn1Workspace(const Gfn1Workspace&) = delete;
    Gfn1Workspace& operator=(const Gfn1Workspace&) = delete;
    ~Gfn1Workspace();
    double width = 0;
    void setup_cholesky(cudaStream_t stream);
    void setup_solver(int pairs, cudaStream_t stream);
    void retrieve(gfn1::State& state, std::vector<double>& charges, std::span<double> forces) const;
    void upload(std::span<const driver::internal::InputGeometry::Position> positions, double angstrom_per_unit)
    {
        s.input = allocate(positions.size(), positions.data());
        s.input_to_bohr = angstrom_per_unit * units::kAngstromInBohr;
    }
    // Allocation and graph capture are confined to build.
    template <class T>
    T* allocate(size_t n, const T* initial = nullptr)
    {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        if (initial)
            ATV_CUDA_CHECK(cudaMemcpy(ptr, initial, n * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    template <class Method>
    void prepare(const BuildContext& ctx, const Method& method);
    void prepare_filling(long long electrons, const GFN1& method);
    void capture(const BuildContext& ctx, const ATV::semiempirical::SccControls& method);

    // All stages enqueue work on the caller's stream. Only on_retrieve reads results.
    void product(const double* a, const double* b, double* result, cublasOperation_t left = CUBLAS_OP_N,
                 cublasOperation_t right = CUBLAS_OP_N, double alpha = 1, double beta = 0,
                 cublasHandle_t handle = nullptr) const;
    [[nodiscard]] const internal::Gfn1Filling& populations() const
    {
        if (!filling)
            throw std::logic_error("GFN1: orbital filling requested before build");
        return *filling;
    }
    [[nodiscard]] const internal::Gfn1Scc& interactions() const
    {
        if (!scc)
            throw std::logic_error("SCC interactions requested before build");
        return *scc;
    }
    void orthogonalize(cudaStream_t stream);
    void start_basis(cudaStream_t stream);
    void predict(cudaStream_t stream);
    void diagonalize(cudaStream_t stream);
    void capture_newton(cudaStream_t stream, double tolerance);
    [[nodiscard]] std::vector<double> bond_orders(cudaStream_t stream) const;
    void solve_orbitals(cudaStream_t stream, bool purify);
    void predict_charges(cudaStream_t stream) const;
    void geometry(Frame frame, const Box& box, const PairList& list, cudaStream_t stream) const;
    void gradient(cudaStream_t stream) const;
    void publish_results(Frame frame, cudaStream_t stream, bool forces) const;
    void evaluate(Frame frame, const Box& box, const PairList& list, cudaStream_t stream, bool forces);
};
} // namespace ATV::cuda::semiempirical
