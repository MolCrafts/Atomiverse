#include "atomiverse/cuda/vibration/hessian.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"
#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cusolverDn.h>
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

enum ThermalField {
    Zpe,
    U,
    H,
    S,
    Electronic,
    Translation,
    Rotation,
    Vibration,
    G,
    FieldCount
};

// Convert each eigenvalue once and accumulate the positive-mode terms
// of PySCF hessian/thermo.py::thermo in the same pass.
__global__ void wavenumbers(double* values, int m, double scale, int* count,
                            double temperature, double* sums) {
    using namespace cpu::vib::nist;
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
        if (freq > 0) {
            double theta = freq * (100 * LIGHT_SPEED_SI * PLANCK / BOLTZMANN);
            double x = theta / fmax(1e-14, temperature);
            double e = exp(-x);
            double xb = x * e / (1 - e);
            terms = {theta, xb, xb - log(1 - e)};
        }
    }
    auto partial = Reduce(storage).Reduce(terms, SumComponents<double, 3>{});
    if (threadIdx.x == 0)
        for (int j = 0; j < 3; ++j)
            atomicAdd(sums + j, partial[j]);
}

__global__ void rrho(const double* sum, int rank, double mass, double a,
                     double b, double c, double temperature, double pressure,
                     int multiplicity, int sigma, double* out) {
    using namespace cpu::vib::nist;
    constexpr double R = BOLTZMANN / HARTREE2J;
    double kt = BOLTZMANN * temperature;
    double q_trans =
        pow(2 * PI * mass * ATOMIC_MASS * kt / (PLANCK * PLANCK), 1.5) * kt
        / pressure;
    double q_rot = 1;
    if (rank == 5)
        q_rot = kt / (sigma * PLANCK * b);
    else if (rank == 6)
        q_rot = pow(kt / PLANCK, 1.5) * sqrt(PI) / (sigma * sqrt(a * b * c));
    double rot = 0.5 * (rank - 3);
    out[Electronic] = R * log(double(multiplicity));
    out[Translation] = R * (2.5 + log(q_trans));
    out[Rotation] = R * (rot + log(q_rot));
    out[Vibration] = R * sum[2];
    out[S] =
        out[Electronic] + out[Translation] + out[Rotation] + out[Vibration];
    out[Zpe] = 0.5 * R * sum[0];
    out[U] = out[Zpe] + R * temperature * (sum[1] + 1.5 + rot);
    out[H] = out[U] + R * temperature;
    out[G] = out[H] - temperature * out[S];
}

void solver_check(cusolverStatus_t code) {
    if (code != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("Hessian: cuSOLVER status "
                                 + std::to_string(code));
}

// One contiguous result prefix (H, modes, frequencies, RRHO) and trailing
// device scratch. Each solver invocation owns a distinct info word.
struct Workspace {
    cpu::vib::HessianResult output;
    int n = 0, r = 0, m = 0, lwork = 0;
    size_t freq_offset = 0, thermal_offset = 0, outputs = 0;
    double mass_sum, temperature, pressure;
    std::array<double, 3> hz;
    int multiplicity, sigma;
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
                 const units::PhysicalUnits& profile, double t, double p,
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
        const auto si = units::PhysicalUnits::from_style(units::Style::si);
        temperature =
            units::Conversion(profile.temperature(), si.temperature())(t);
        pressure = units::Conversion(profile.pressure(), si.pressure())(p);
        multiplicity = spin;
        sigma = symmetry;
        mass_sum = rigid.mass_sum;
        for (int i = 0; i < 3; ++i)
            hz[i] = rigid.constants[i] * 1e9;
        r = rigid.rank;
        m = n - r;
        for (auto& x : mass)
            x = 1 / std::sqrt(x);
        freq_offset = size_t(n) * n + n * m;
        thermal_offset = freq_offset + m;
        outputs = thermal_offset + FieldCount;
        size_t total = outputs + n * n + m * m + n * r + r + n + atoms;
        ATV_CUDA_CHECK(
            device_malloc(&matrix, total * sizeof(double) + 6 * sizeof(int)));
        ATV_CUDA_CHECK(
            cudaMallocHost(&host, outputs * sizeof(double) + 6 * sizeof(int)));
        modes = matrix + n * n;
        freq = matrix + freq_offset;
        weighted = matrix + outputs;
        small = weighted + n * n;
        qr = small + m * m;
        tau = qr + n * r;
        ref = tau + r;
        inv = ref + n;
        info = reinterpret_cast<int*>(inv + atoms);
        status = reinterpret_cast<int*>(host + outputs);
        ATV_CUDA_CHECK(cudaMemsetAsync(info, 0, 6 * sizeof(int), s));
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
        }
        // The mass-weighted matrix is dead after projection. Reuse its
        // first three entries even for an atom with no internal modes.
        ATV_CUDA_CHECK(
            cudaMemsetAsync(weighted, 0, 3 * sizeof(double), stream));
        if (m) {
            wavenumbers<<<grid_size(m), kDefaultBlock, 0, stream>>>(
                freq, m, cpu::vib::nist::au2wavenumber(), info + 5, temperature,
                weighted);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        rrho<<<1, 1, 0, stream>>>(weighted, r, mass_sum, hz[0], hz[1], hz[2],
                                  temperature, pressure, multiplicity, sigma,
                                  matrix + thermal_offset);
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaMemcpyAsync(host, matrix, outputs * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(status, info, 6 * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
    }
};
} // namespace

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
    void on_retrieve(const BuildContext&) override {
        for (int i = 0; i < 5; ++i)
            if (ws->status[i])
                throw std::runtime_error("Hessian solver stage "
                                         + std::to_string(i) + " info "
                                         + std::to_string(ws->status[i]));
        int n = ws->n, m = ws->m;
        auto& output = ws->output;
        const auto* thermal = ws->host + ws->thermal_offset;
        output.zpe = thermal[Zpe];
        output.u_tot = thermal[U];
        output.h_tot = thermal[H];
        output.s_tot = thermal[S];
        output.s_elec = thermal[Electronic];
        output.s_trans = thermal[Translation];
        output.s_rot = thermal[Rotation];
        output.s_vib = thermal[Vibration];
        output.g_tot = thermal[G];
        output.g_thermal = output.g_tot; // Electronic reference energy is zero.
        output.n_atoms = n / 3;
        output.is_linear = ws->r == 5;
        output.n_imaginary = ws->status[5];
        output.hessian.resize(std::array<size_t, 2>{size_t(n), size_t(n)});
        output.normal_modes.resize(std::array<size_t, 2>{size_t(n), size_t(m)});
        output.frequencies.resize(std::array<size_t, 1>{size_t(m)});
        std::copy_n(ws->host, n * n, output.hessian.begin());
        for (int j = 0; j < m; ++j) {
            output.frequencies(j) = ws->host[ws->freq_offset + j];
            for (int i = 0; i < n; ++i)
                output.normal_modes(i, j) = ws->host[size_t(n) * n + j * n + i];
        }
    }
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
    // No sorting or neighbor rebuilds: bonded endpoints are resolved from
    // tags at upload. Stateful trial evaluators would force Backend::step to sync.
    bool forces = false, energy = false, stress = false;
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
            if (b.order > -998 && typeid(c) == typeid(BondHarmonic))
                continue;
            if (dynamic_cast<const Observer*>(&c) && c.graph_capturable()
                && b.order > 0)
                continue;
        }
        throw std::invalid_argument(
            "Hessian requires BondHarmonic on the force phase");
    }
    if (!forces || !energy || !stress || !is_mounted({pass_.get()}))
        throw std::invalid_argument(
            "Hessian requires its displacement and clearing components");
}

cpu::vib::HessianResult Hessian::run(cpu::Frame& frame) {
    if (frame.nlocal() < 1 || frame.nlocal() > 15446)
        throw std::invalid_argument(
            "Hessian requires 1..15446 atoms for 32-bit dense indexing");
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
                   units().physical(), temperature_, pressure_, multiplicity_,
                   symmetry_number_);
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
