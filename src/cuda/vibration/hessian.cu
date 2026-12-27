#include "atomiverse/cuda/vibration/hessian.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"
#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/internal/rrho.h"
#include "atomiverse/cpu/vibration/internal/soft_modes.h"
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/vibration/internal/hessian.cuh"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cusolverDn.h>
#include <numeric>
#include <typeinfo>

namespace ATV::cuda::vib {
namespace {
using Phase = ATV::vib::Phase;
constexpr double h = cpu::vib::kHessianStepAngstrom;

__global__ void displace(Frame::Atoms a, const double* ref, int n, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (3 * i >= n)
        return;
    int axis = step / 2 - 3 * i;
    double delta = step % 2 ? -h : h;
    store_position(a.x, a.x_corr, i, ref[3 * i] + (axis == 0 ? delta : 0));
    store_position(a.y, a.y_corr, i, ref[3 * i + 1] + (axis == 1 ? delta : 0));
    store_position(a.z, a.z_corr, i, ref[3 * i + 2] + (axis == 2 ? delta : 0));
}

__global__ void difference(Frame::Atoms a, ForceFault* fault,
                           const long long* clock, int n, int step,
                           double* matrix) {
    if (!forces_consumable(fault, a.tag, clock, step))
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (3 * i >= n)
        return;
    double* column = matrix + (step / 2) * n + 3 * i;
    double f[] = {decode_force<double>(a.fx[i]), decode_force<double>(a.fy[i]),
                  decode_force<double>(a.fz[i])};
    for (int d = 0; d < 3; ++d)
        column[d] = step % 2 ? (f[d] - column[d]) / (2 * h) : f[d];
}

__global__ void weight(double* matrix, double* weighted, const double* inv,
                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i)
        return;
    double x = 0.5 * (matrix[i + j * n] + matrix[j + i * n]);
    matrix[i + j * n] = matrix[j + i * n] = x;
    weighted[i + j * n] = weighted[j + i * n] =
        x * cpu::vib::nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 * inv[i / 3]
        * inv[j / 3];
}

using cpu::vib::internal::Curvature;
using cpu::vib::internal::SoftRotation;
using Reduction = cub::BlockReduce<Curvature, kDefaultBlock>;

// Evaluate x^T H x, x = M^(-1/2) q, before conversion to atomic units.
// Each warp reads contiguous rows. Split columns among the block's warps.
constexpr int rows = 32;
__global__ void rayleigh_parts(const double* matrix, const double* modes,
                               const double* inv, const double* values, int n,
                               int m, Curvature* parts) {
    int mode = blockIdx.y;
    double scale = fmax(fabs(values[0]), fabs(values[m - 1]));
    double soft = n * sqrt(DBL_EPSILON) * scale;
    const int cross = blockIdx.z;
    auto& out = parts[(mode + cross * m) * gridDim.x + blockIdx.x];
    if (fabs(values[mode]) >= soft
        || (cross && !cpu::vib::internal::soft_pair(values, m, mode, soft))) {
        if (!threadIdx.x)
            out = {};
        return;
    }
    int i = blockIdx.x * rows + threadIdx.x % rows;
    Curvature term{};
    if (i < n) {
        const double* q = modes + mode * n;
        for (int j = threadIdx.x / rows; j < n; j += kDefaultBlock / rows) {
            double a = matrix[i + j * n], b = q[j + cross * n] * inv[j / 3];
            term = term + Curvature{a, 0, 0}.scaled(b);
        }
        term = term.scaled(q[i] * inv[i / 3]);
        term.norm = threadIdx.x < rows ? q[i] * q[i] : 0;
    }
    __shared__ Reduction::TempStorage storage;
    auto sum = Reduction(storage).Sum(term);
    if (!threadIdx.x)
        out = sum;
}

__global__ void reduce_parts(Curvature* parts, int count) {
    int mode = blockIdx.x;
    Curvature term{};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        term = term + parts[mode * count + i];
    __shared__ Reduction::TempStorage storage;
    auto sum = Reduction(storage).Sum(term);
    if (!threadIdx.x)
        parts[mode * count] = sum;
}

__global__ void refine(const Curvature* parts, int count, double* values,
                       double* modes, int n, int m) {
    int mode = blockIdx.y;
    auto a = parts[mode * count];
    if (!a.norm || (mode && parts[(mode - 1 + m) * count].norm))
        return;
    auto b = parts[(mode + m) * count];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!b.norm) {
        if (!i)
            values[mode] = a.value();
        return;
    }
    if (i >= n)
        return;
    SoftRotation rot(a, b, parts[(mode + 1) * count]);
    double* q = modes + mode * n + i;
    double x = q[0], y = q[n];
    q[0] = rot.c * x - rot.s * y;
    q[n] = rot.s * x + rot.c * y;
    if (!i) {
        values[mode] = rot.first;
        values[mode + 1] = rot.second;
    }
}

using cpu::vib::internal::Rrho;

// Convert each eigenvalue once and accumulate the positive-mode terms
// of PySCF hessian/thermo.py::thermo in the same pass.
__global__ void wavenumbers(double* values, int m, double scale, int* count,
                            double temperature, double* sums) {
    using Terms = ::cuda::std::array<double, 3>;
    using Reduce = cub::BlockReduce<Terms, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage storage;
    Terms terms{};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        double lambda = values[i];
        if (lambda < 0)
            atomicAdd(count, 1);
        double freq = copysign(sqrt(fabs(lambda)) * scale, lambda);
        values[i] = freq;
        if (sums && freq > 0) {
            auto [theta, energy, entropy] = Rrho::mode(freq, temperature);
            terms = {theta, energy, entropy};
        }
    }
    if (!sums)
        return;
    auto partial = Reduce(storage).Reduce(terms, SumComponents<double, 3>{});
    if (threadIdx.x == 0)
        for (int j = 0; j < 3; ++j)
            atomicAdd(sums + j, partial[j]);
}

__global__ void rrho(Rrho model, const double* sum, double* out) {
    model.totals(sum, out);
}

void solver_check(cusolverStatus_t code) {
    if (code != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("Hessian: cuSOLVER status "
                                 + std::to_string(code));
}

void check_size(size_t atoms) {
    if (atoms < 1 || atoms > 15446)
        throw std::invalid_argument(
            "Hessian requires 1..15446 atoms for 32-bit dense indexing");
}

// One contiguous result prefix (H, modes, frequencies, RRHO) and trailing
// device scratch. Each solver invocation owns a distinct info word.
struct Workspace {
    cpu::vib::HessianResult output;
    int n = 0, r = 0, m = 0, lwork = 0;
    size_t freq_offset = 0, thermal_offset = 0, outputs = 0;
    Rrho model{};
    bool thermal = false;
    size_t supplied_elements = 0;
    double *matrix = nullptr, *modes = nullptr, *freq = nullptr,
           *weighted = nullptr, *small = nullptr, *qr = nullptr, *tau = nullptr,
           *ref = nullptr, *inv = nullptr, *scratch = nullptr, *host = nullptr;
    int *info = nullptr, *status = nullptr;
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t solver = nullptr;
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace() {
        if (solver)
            cusolverDnDestroy(solver);
        cudaFree(scratch);
        cudaFree(matrix);
        if (host)
            cudaFreeHost(host);
    }

    void prepare(cpu::Frame& frame, cudaStream_t s,
                 const units::PhysicalUnits* profile, double t, double p,
                 int spin, int symmetry) {
        stream = s;
        int atoms = frame.nlocal();
        n = 3 * atoms;
        std::vector<double> mass(atoms), xyz(n);
        for (int i = 0; i < atoms; ++i) {
            mass[i] = cpu::vib::mass_amu(frame.span(kAtom_atomic_number)[i]);
            xyz[3 * i] = frame.span(kAtom_x)[i];
            xyz[3 * i + 1] = frame.span(kAtom_y)[i];
            xyz[3 * i + 2] = frame.span(kAtom_z)[i];
        }
        cpu::vib::internal::RigidBasis rigid(mass, xyz);
        thermal = profile != nullptr;
        if (thermal)
            model.prepare(rigid, *profile, t, p, spin, symmetry);
        r = rigid.rank;
        m = n - r;
        for (auto& x : mass)
            x = 1 / std::sqrt(x);
        freq_offset = size_t(n) * n + n * m;
        thermal_offset = freq_offset + m;
        outputs = thermal_offset + (thermal ? Rrho::FieldCount : 0);
        // Supplied curvature already belongs to the result. Stage only the
        // modes and frequencies in pinned host memory in that case.
        supplied_elements = output.hessian.size();
        size_t total = outputs + n * n + m * m + n * r + r + n + atoms;
        ATV_CUDA_CHECK(
            device_malloc(&matrix, total * sizeof(double) + 6 * sizeof(int)));
        ATV_CUDA_CHECK(
            cudaMallocHost(&host, (outputs - supplied_elements) * sizeof(double)
                                      + 6 * sizeof(int)));
        modes = matrix + n * n;
        freq = matrix + freq_offset;
        weighted = matrix + outputs;
        small = weighted + n * n;
        qr = small + m * m;
        tau = qr + n * r;
        ref = tau + r;
        inv = ref + n;
        info = reinterpret_cast<int*>(inv + atoms);
        status = reinterpret_cast<int*>(host + (outputs - supplied_elements));
        ATV_CUDA_CHECK(cudaMemsetAsync(info, 0, 6 * sizeof(int), s));
        if (!supplied_elements)
            ATV_CUDA_CHECK(cudaMemcpyAsync(ref, xyz.data(), n * sizeof(double),
                                           cudaMemcpyHostToDevice, s));
        ATV_CUDA_CHECK(cudaMemcpyAsync(inv, mass.data(), atoms * sizeof(double),
                                       cudaMemcpyHostToDevice, s));
        if (!m)
            return;
        for (int j = 0; j < r; ++j)
            ATV_CUDA_CHECK(cudaMemcpyAsync(qr + j * n, rigid.columns[j].data(),
                                           n * sizeof(double),
                                           cudaMemcpyHostToDevice, s));
        solver_check(cusolverDnCreate(&solver));
        solver_check(cusolverDnSetStream(solver, s));
        int sizes[5];
        solver_check(cusolverDnDgeqrf_bufferSize(solver, n, r, qr, n, sizes));
        solver_check(cusolverDnDormqr_bufferSize(solver, CUBLAS_SIDE_LEFT,
                                                 CUBLAS_OP_T, n, n, r, qr, n,
                                                 tau, weighted, n, sizes + 1));
        solver_check(cusolverDnDormqr_bufferSize(solver, CUBLAS_SIDE_RIGHT,
                                                 CUBLAS_OP_N, n, n, r, qr, n,
                                                 tau, weighted, n, sizes + 2));
        solver_check(cusolverDnDsyevd_bufferSize(
            solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m, small,
            m, freq, sizes + 3));
        solver_check(cusolverDnDormqr_bufferSize(solver, CUBLAS_SIDE_LEFT,
                                                 CUBLAS_OP_N, n, m, r, qr, n,
                                                 tau, modes, n, sizes + 4));
        lwork = *std::max_element(sizes, sizes + 5);
        ATV_CUDA_CHECK(device_malloc(&scratch, lwork * sizeof(double)));
        solver_check(
            cusolverDnDgeqrf(solver, n, r, qr, n, tau, scratch, lwork, info));
    }

    void finish() {
        dim3 tile(16, 16), grid(grid_size(n, 16), grid_size(n, 16));
        weight<<<grid, tile, 0, stream>>>(matrix, weighted, inv, n);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (m) {
            // Q^T Hmw Q. The trailing principal block excludes all rigid motion.
            solver_check(cusolverDnDormqr(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T,
                                          n, n, r, qr, n, tau, weighted, n,
                                          scratch, lwork, info + 1));
            solver_check(cusolverDnDormqr(
                solver, CUBLAS_SIDE_RIGHT, CUBLAS_OP_N, n, n, r, qr, n, tau,
                weighted, n, scratch, lwork, info + 2));
            size_t pitch = n * sizeof(double), width = m * sizeof(double);
            ATV_CUDA_CHECK(cudaMemcpy2DAsync(small, width, weighted + r * n + r,
                                             pitch, width, m,
                                             cudaMemcpyDeviceToDevice, stream));
            solver_check(cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_VECTOR,
                                          CUBLAS_FILL_MODE_LOWER, m, small, m,
                                          freq, scratch, lwork, info + 3));
            ATV_CUDA_CHECK(cudaMemsetAsync(modes, 0, n * width, stream));
            ATV_CUDA_CHECK(cudaMemcpy2DAsync(modes + r, pitch, small, width,
                                             width, m, cudaMemcpyDeviceToDevice,
                                             stream));
            solver_check(cusolverDnDormqr(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_N,
                                          n, m, r, qr, n, tau, modes, n,
                                          scratch, lwork, info + 4));
            internal::refine_soft_modes(matrix, modes, inv, freq, n, m,
                                        weighted, stream);
        }
        // The mass-weighted matrix is dead after projection. Reuse its
        // first three entries even for an atom with no internal modes.
        if (thermal)
            ATV_CUDA_CHECK(
                cudaMemsetAsync(weighted, 0, 3 * sizeof(double), stream));
        if (m) {
            wavenumbers<<<grid_size(m), kDefaultBlock, 0, stream>>>(
                freq, m, cpu::vib::nist::au2wavenumber(), info + 5,
                model.temperature, thermal ? weighted : nullptr);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (thermal) {
            rrho<<<1, 1, 0, stream>>>(model, weighted, matrix + thermal_offset);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(host, matrix + supplied_elements,
                            (outputs - supplied_elements) * sizeof(double),
                            cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(status, info, 6 * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
    }

    void unpack() {
        for (int i = 0; i < 5; ++i)
            if (status[i])
                throw std::runtime_error("Hessian solver stage "
                                         + std::to_string(i) + " info "
                                         + std::to_string(status[i]));
        if (thermal)
            Rrho::publish(host + (thermal_offset - supplied_elements), output);
        if (!supplied_elements) {
            output.hessian.resize(std::array<size_t, 2>{size_t(n), size_t(n)});
            std::copy_n(host, n * n, output.hessian.begin());
        }
        output.n_atoms = n / 3;
        output.is_linear = r == 5;
        output.n_imaginary = status[5];
        output.normal_modes.resize(std::array<size_t, 2>{size_t(n), size_t(m)});
        output.frequencies.resize(std::array<size_t, 1>{size_t(m)});
        // Refinement can exchange nearly degenerate modes.
        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        const double* values = host + (freq_offset - supplied_elements);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return values[a] < values[b]; });
        for (int j = 0; j < m; ++j)
            output.frequencies(j) = values[order[j]];

        // Keep row-major destination lines hot across adjacent sorted modes.
        constexpr int tile = 32;
        const double* modes = host + (size_t(n) * n - supplied_elements);
        for (int col = 0; col < m; col += tile)
            for (int row = 0; row < n; row += tile)
                for (int j = col; j < std::min(col + tile, m); ++j) {
                    const double* mode = modes + size_t(order[j]) * n;
                    for (int i = row; i < std::min(row + tile, n); ++i)
                        output.normal_modes(i, j) = mode[i];
                }
    }
};
} // namespace

void internal::refine_soft_modes(const double* matrix, double* modes,
                                 const double* inv, double* values, int n,
                                 int m, double* scratch, cudaStream_t stream) {
    // The n² projection buffer holds 2m ceil(n / rows) triples (n ≥ 6).
    auto* parts = reinterpret_cast<Curvature*>(scratch);
    int blocks = grid_size(n, rows);
    rayleigh_parts<<<dim3(blocks, m, 2), kDefaultBlock, 0, stream>>>(
        matrix, modes, inv, values, n, m, parts);
    ATV_CUDA_CHECK(cudaGetLastError());
    reduce_parts<<<2 * m, kDefaultBlock, 0, stream>>>(parts, blocks);
    ATV_CUDA_CHECK(cudaGetLastError());
    refine<<<dim3(grid_size(n), m), kDefaultBlock, 0, stream>>>(
        parts, blocks, values, modes, n, m);
    ATV_CUDA_CHECK(cudaGetLastError());
}

struct Hessian::Pass final : Component {
    Workspace* ws = nullptr;
    std::string name() const override { return "hessian_pass"; }
    void launch(const LaunchContext& ctx) override {
        int n = ws->n;
        int blocks = grid_size(n / 3);
        if (ctx.at(Phase::displace)) {
            displace<<<blocks, kDefaultBlock, 0, ws->stream>>>(
                ctx.frame.atoms, ws->ref, n, ctx.step);
        } else {
            if (!ctx.runtime.exec.evaluation_transaction->empty())
                throw std::logic_error(
                    "Hessian requires transaction-free evaluations");
            if (ctx.step == 2 * n)
                return;
            difference<<<blocks, kDefaultBlock, 0, ws->stream>>>(
                ctx.frame.atoms, ctx.frame.force_fault, ctx.runtime.device_step,
                n, ctx.step, ws->matrix);
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void on_retrieve(const BuildContext&) override { ws->unpack(); }
};

Hessian::Hessian(double temperature, double pressure, int multiplicity,
                 int symmetry_number)
    : temperature_(temperature), pressure_(pressure),
      multiplicity_(multiplicity), symmetry_number_(symmetry_number),
      pass_(std::make_unique<Pass>()) {
    set_units("metal");
    on(Phase::displace).add_ref(*pass_);
    on(Phase::force)
        .add(ZeroForces{}, -1000)
        .add(ZeroEnergy{}, -999)
        .add(ZeroStress{}, -998);
    on(Phase::accumulate).add_ref(*pass_);
}
Hessian::~Hessian() = default;

void Hessian::validate_components() const {
    require_force();
    throw_if_missing_neighbor_list_(
        scan_pending_infra_(), "cuda::vib::Hessian",
        "Add hessian.set_neighbor(cuda::NeighborList{cutoff}).");
    // Only the tile slots may move. Frame rows index both the displacements
    // and the tag-resolved bonded endpoints for the entire pass.
    bool forces = false, energy = false, stress = false;
#ifdef ATV_HAS_NEIGHBOR
    double list_cutoff = 0, required_cutoff = 0;
#endif
    for (const auto& b : pending_) {
        const auto& c = *b.component;
        if (&c == pass_.get())
            continue;
        if (b.phase == slot_of(Phase::force)) {
            if (b.order <= -998) {
                if (typeid(c) == typeid(ZeroForces)) {
                    forces = true;
                    continue;
                }
                if (typeid(c) == typeid(ZeroEnergy)) {
                    energy = true;
                    continue;
                }
                if (typeid(c) == typeid(ZeroStress)) {
                    stress = true;
                    continue;
                }
            }
#ifdef ATV_HAS_NEIGHBOR
            if (b.order == -10 && typeid(c) == typeid(NeighborList)) {
                list_cutoff = static_cast<const NeighborList&>(c).cutoff();
                continue;
            }
            if (b.order > -10
                && (typeid(c) == typeid(PairLJCut)
                    || typeid(c) == typeid(CoulLong))) {
                required_cutoff =
                    std::max(required_cutoff,
                             c.as_neighbor_consumer()->neighbor_cutoff());
                continue;
            }
#endif
            if (b.order > -998
                && (typeid(c) == typeid(BondHarmonic)
                    || typeid(c) == typeid(AngleHarmonic)
                    || typeid(c) == typeid(KSpaceEwald)))
                continue;
            if (dynamic_cast<const Observer*>(&c) && c.graph_capturable()
                && b.order > 0)
                continue;
        }
        throw std::invalid_argument(
            "Hessian: unsupported component or phase order for " + c.name());
    }
#ifdef ATV_HAS_NEIGHBOR
    if (list_cutoff < required_cutoff)
        throw std::invalid_argument("Hessian: increase the neighbor list "
                                    "cutoff to cover all pair evaluators");
#endif
    if (!forces || !energy || !stress || !is_mounted({pass_.get()}))
        throw std::invalid_argument(
            "Hessian requires its displacement and clearing components");
}

cpu::vib::HessianResult
Hessian::run_from_cartesian(cpu::Frame& frame,
                            xt::xtensor<double, 2> hessian_ev_ang2) {
    check_size(frame.nlocal());
    const size_t n = 3 * frame.nlocal();
    if (hessian_ev_ang2.shape(0) != n || hessian_ev_ang2.shape(1) != n)
        throw std::invalid_argument("Expected a [3N,3N] Cartesian Hessian");
    if (units::needs_conversion(frame, "metal")) {
        auto work = units::convert(frame, "metal");
        return run_from_cartesian(work, std::move(hessian_ev_ang2));
    }

    Workspace ws;
    ws.output.hessian = std::move(hessian_ev_ang2);
    ws.prepare(frame, cudaStreamPerThread, nullptr, temperature_, pressure_,
               multiplicity_, symmetry_number_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.matrix, ws.output.hessian.data(),
                                   n * n * sizeof(double),
                                   cudaMemcpyHostToDevice, ws.stream));
    ws.finish();
    ATV_CUDA_CHECK(cudaStreamSynchronize(ws.stream));
    ws.unpack();
    result_ = std::move(ws.output);
    return result_;
}

cpu::vib::HessianResult Hessian::run(cpu::Frame& frame) {
    check_size(frame.nlocal());
    if (std::string_view(units().name()) != "metal")
        throw std::invalid_argument("Hessian requires metal units");
    auto work = units::needs_conversion(frame, "metal")
                    ? units::convert(frame, "metal")
                    : cpu::Frame(frame);
    build();
    Workspace ws;
    pass_->ws = &ws;
    try {
        setup_pass(work);
        ws.prepare(work, static_cast<cudaStream_t>(backend_->context().stream),
                   &units().physical(), temperature_, pressure_, multiplicity_,
                   symmetry_number_);
        // Instantiate the conditional rebuild graph once on the reference
        // geometry, after all tile consumers have installed their hooks.
        backend_->prepare_run();
#ifdef ATV_HAS_NEIGHBOR
        for_each_pending_mut([&](Component& c) {
            if (auto* list = dynamic_cast<NeighborList*>(&c)) {
                // A borrowed list may have had a multi-GPU rebuild cadence.
                list->set_rebuild_on_request(false);
                list->initialize_forces({backend_->context(), backend_->frame(),
                                         slot_of(Phase::force), 0});
            }
        });
#endif
        for (BigInt d = 0; d <= 2 * ws.n; ++d)
            step_once(d);
        ws.finish();
        teardown_pass(work);
        result_ = std::move(ws.output);
    } catch (...) {
        if (backend_) {
            try {
                backend_->shutdown();
            } catch (...) {
            }
        }
        built_plugins_.clear();
        pass_->ws = nullptr;
        throw;
    }
    pass_->ws = nullptr;
    return result_;
}
} // namespace ATV::cuda::vib
