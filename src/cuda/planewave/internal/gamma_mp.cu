#include "atomiverse/cuda/planewave/internal/gamma_mp.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/planewave/internal/veff.cuh"
#include <cusolverDn.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::pw::internal {
namespace {
using Complex = cufftDoubleComplex;
struct Mode {
    int bin, partner;
    double kinetic;
};
struct Packet {
    double mu, entropy, band, count, moment, residual, ritz, norm_error, energy;
    int iterations, error, stopped;
};

__global__ void assemble(const Complex* potential, const Mode* modes,
                         const int2* differences, int size, double* matrix) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size * size) return;
    const int row = index % size, col = index / size;
    const int other_row = modes[row].partner, other_col = modes[col].partner;
    const auto bins = differences[index];
    const auto minus = bins.x < 0 ? Complex{} : potential[bins.x];
    const auto plus = bins.y < 0 ? Complex{} : potential[bins.y];
    const double sign = col > other_col ? -1. : 1.;
    const double real = minus.x + sign * plus.x;
    const double imag = minus.y + sign * plus.y;
    double element = row > other_row ? (col > other_col ? real : -imag)
                                      : (col > other_col ? imag : real);
    if (row == other_row) element *= M_SQRT1_2;
    if (col == other_col) element *= M_SQRT1_2;
    matrix[index] = element + (row == col ? modes[row].kinetic : 0.);
}

__global__ void unpack(const double* vectors, const Mode* modes, int size,
                       int bands, Complex* coefficients, Complex* grid, int points) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size) return;
    const int band = blockIdx.y;
    const auto* column = vectors + (band / bands * size + band % bands) * size;
    const int partner = modes[row].partner;
    Complex value{column[row], 0.};
    if (partner != row) {
        value.x = M_SQRT1_2 * column[min(row, partner)];
        value.y = (row < partner ? -M_SQRT1_2 : M_SQRT1_2) * column[max(row, partner)];
    }
    coefficients[band * size + row] = value;
    grid[band * points + modes[row].bin] = value;
}

__global__ void check_ritz(const double* matrix, const double* vectors,
                           const double* values, int size, int bands,
                           double2* diagnostics) {
    using Sum = cub::BlockReduce<double, 128>;
    __shared__ typename Sum::TempStorage scratch;
    const int band = blockIdx.x, spin = band / bands, row = threadIdx.x;
    const int column = spin * size + band % bands;
    const auto* vector = vectors + column * size;
    double delta = 0., norm = 0.;
    if (row < size) {
        for (int inner = 0; inner < size; ++inner)
            delta += matrix[(spin * size + inner) * size + row] * vector[inner];
        delta -= values[column] * vector[row];
        norm = vector[row] * vector[row];
    }
    const double squared = Sum(scratch).Sum(delta * delta);
    __syncthreads();
    const double length = Sum(scratch).Sum(norm);
    if (!row) diagnostics[band] = {sqrt(squared), fabs(length - 1.)};
}

__device__ double occupation(double arg, bool mp) {
    const double gaussian = .5 * erfc(arg);
    return mp && fabs(arg) <= 40. ? gaussian - .5 * arg * exp(-arg * arg) / sqrt(M_PI) : gaussian;
}

__device__ double count_error(const double* spectrum, int count, double width,
                              double mu, int target, bool mp) {
    double total = 0.;
    for (int index = 0; index < count; ++index)
        total += occupation((spectrum[index] - mu) / width, mp);
    return total - target;
}

__device__ double shared_mu(const double* spectrum, int count, double width,
                            int target, double lower, double upper) {
    double mu = 0.;
    for (int pass = 0; pass < 2; ++pass) {
        double low = lower, high = upper;
        for (int step = 0; step < 200; ++step) {
            mu = .5 * low + .5 * high;
            const double error = count_error(spectrum, count, width, mu, target, pass);
            if (fabs(error) <= 1e-10 || mu == low || mu == high) break;
            if (error < 0.) low = mu;
            else high = mu;
        }
        if (pass) return mu;
        for (int step = 0; step < 100; ++step) {
            const double error = count_error(spectrum, count, width, mu, target, true);
            if (fabs(error) <= 1e-10) return mu;
            double first = 0., second = 0.;
            for (int index = 0; index < count; ++index) {
                const double arg = (spectrum[index] - mu) / width;
                if (fabs(arg) > 40.) continue;
                const double kernel = exp(-arg * arg) / sqrt(M_PI);
                first += (1.5 - arg * arg) * kernel / width;
                second += arg * (5. - 2. * arg * arg) * kernel / (width * width);
            }
            const double denominator = fabs(first * first + error * second);
            if (!(denominator > 0.) || !isfinite(denominator)) break;
            double delta = error * first / denominator;
            bool accepted = false;
            for (int trial = 0; trial < 30; ++trial, delta *= .5) {
                const double next = mu - delta;
                if (next >= lower && next <= upper &&
                    fabs(count_error(spectrum, count, width, next, target, true)) < fabs(error)) {
                    mu = next;
                    accepted = true;
                    break;
                }
            }
            if (!accepted) break;
        }
    }
    return mu;
}

__global__ void fill(const double* values, const double2* diagnostics,
                     const int* info, int size, int bands, double width,
                     int electrons, double* weights, Packet* packet) {
    __shared__ double spectrum[32];
    const int lane = threadIdx.x, count = 2 * bands;
    if (lane < count) spectrum[lane] = values[lane / bands * size + lane % bands];
    __syncthreads();
    if (lane) return;
    if (info[0] || info[1]) packet->error = 1;
    const double lower = fmin(spectrum[0], spectrum[bands]) - 10. * width;
    const double upper = fmax(spectrum[bands - 1], spectrum[count - 1]) + 10. * width;
    const double mu = shared_mu(spectrum, count, width, electrons, lower, upper);
    packet->mu = mu;
    packet->count = packet->moment = packet->entropy = packet->band = 0.;
    for (int index = 0; index < count; ++index) {
        const double arg = (spectrum[index] - mu) / width;
        const double weight = occupation(arg, true);
        weights[index] = weight;
        packet->count += weight;
        packet->moment += index < bands ? weight : -weight;
        packet->band += weight * spectrum[index];
        if (fabs(arg) <= 40.)
            packet->entropy += (.25 - .5 * arg * arg) * exp(-arg * arg) / sqrt(M_PI);
        const auto errors = diagnostics[index];
        if (!(errors.x <= 1e-10 && errors.y <= 1e-10)) packet->error = 2;
        packet->ritz = fmax(packet->ritz, errors.x);
        packet->norm_error = fmax(packet->norm_error, errors.y);
    }
    if (!(fabs(packet->count - electrons) <= 1e-10)) packet->error = 3;
}

__global__ void orbital_density(const Complex* grid, const double* weights,
                                int bands, int points, double volume, double* output) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= points) return;
    double total = 0.;
    for (int band = 0; band < bands; ++band) {
        const auto value = grid[band * points + point];
        total += weights[band] * (value.x * value.x + value.y * value.y);
    }
    output[point] = total / volume;
}

__global__ void advance(cudaGraphConditionalHandle handle, Packet* packet,
                        const double* terms, int budget, double tolerance) {
    ++packet->iterations;
    packet->residual = terms[4];
    if (!isfinite(terms[4])) packet->error = 4;
    packet->stopped = packet->iterations >= 3 && terms[4] < tolerance;
    cudaGraphSetConditional(handle, !packet->stopped && !packet->error
                                       && packet->iterations < budget);
}

__global__ void final_energy(Packet* packet, const double* terms, double ionic, double width) {
    packet->energy = packet->band - terms[1] - terms[2] + terms[0] + ionic - width * packet->entropy;
}

void check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("Gamma MP cuSOLVER status " + std::to_string(status));
}
}

struct GammaMp::Storage {
    cudaStream_t stream{};
    cusolverDnHandle_t solver{};
    cusolverDnParams_t params{};
    cufftHandle transform{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cudaGraph_t loop{};
    cudaGraphExec_t iterations{};
    std::vector<void*> allocations;
    int electrons;
    size_t workspace{};
    double width, volume, ionic;
    Mode* modes;
    int2* differences;
    double *matrix, *vectors, *values, *weights, *work;
    double2* errors;
    int* info;
    Complex *coefficients, *grid;
    Packet* packet;
    template<class Type> Type* reserve(size_t count) {
        Type* memory = nullptr;
        ATV_CUDA_CHECK(cudaMalloc(&memory, count * sizeof(Type)));
        allocations.push_back(memory);
        return memory;
    }
    ~Storage() {
        if (iterations) cudaGraphExecDestroy(iterations);
        if (loop) cudaGraphDestroy(loop);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (transform) cufftDestroy(transform);
        if (params) cusolverDnDestroyParams(params);
        if (solver) cusolverDnDestroy(solver);
        for (auto* memory : allocations) cudaFree(memory);
    }
};

GammaMp::~GammaMp() = default;

GammaMp::GammaMp(DeviceDensity& den, const cpu::pw::internal::PWSetup& problem,
                 int bands, double width) : data_(std::make_unique<Storage>()), density_(den) {
    auto& state = *data_;
    const auto& wave = problem.mesh.gv_k.at(0);
    const auto& sphere = problem.gv0;
    const int size = wave.count(), points = den.nr_;
    if (size > 128 || bands > 16 || bands < 1 || bands > size || den.depth_ > 8
        || !den.spin_ || !(width > 0.) || !std::isfinite(width)
        || points > INT_MAX / (2 * bands))
        throw std::invalid_argument("Gamma MP block shape");
    state.electrons = problem.ions.n_elec;
    state.width = width;
    state.volume = problem.ions.vol_bohr;
    state.ionic = problem.ions.ew_total;
    state.stream = den.stream();
    const auto stream = state.stream;
    const auto bin = [&](int miller_x, int miller_y, int miller_z) {
        auto fold = [](int index, int extent) { return (index % extent + extent) % extent; };
        return fold(miller_x, sphere.nx) + sphere.nx * (fold(miller_y, sphere.ny) + sphere.ny * fold(miller_z, sphere.nz));
    };
    std::vector<int> indices(points, -1);
    std::vector<Mode> modes(size);
    for (int row = 0; row < size; ++row) {
        const int index = bin(wave.h[row], wave.k[row], wave.l[row]);
        indices[index] = row;
        modes[row] = {index, -1, wave.ekin[row]};
    }
    for (int row = 0; row < size; ++row) {
        modes[row].partner = indices[bin(-wave.h[row], -wave.k[row], -wave.l[row])];
        if (modes[row].partner < 0) throw std::invalid_argument("Gamma MP missing inverse mode");
    }
    std::fill(indices.begin(), indices.end(), -1);
    for (int row = 0; row < sphere.count(); ++row)
        indices[bin(sphere.h[row], sphere.k[row], sphere.l[row])] = row;
    std::vector<int2> differences(size * size);
    for (int col = 0; col < size; ++col) {
        for (int row = 0; row < size; ++row) {
            const int left = std::min(row, modes[row].partner);
            const int right = std::min(col, modes[col].partner);
            const auto lookup = [&](int sign) {
                return indices[bin(wave.h[left] + sign * wave.h[right],
                                   wave.k[left] + sign * wave.k[right],
                                   wave.l[left] + sign * wave.l[right])];
            };
            differences[row + col * size] = {lookup(-1), lookup(1)};
        }
    }
    state.modes = state.reserve<Mode>(size);
    state.differences = state.reserve<int2>(size * size);
    state.matrix = state.reserve<double>(2 * size * size);
    state.vectors = state.reserve<double>(2 * size * size);
    state.values = state.reserve<double>(2 * size);
    state.errors = state.reserve<double2>(2 * bands);
    state.weights = state.reserve<double>(2 * bands);
    state.info = state.reserve<int>(2);
    state.packet = state.reserve<Packet>(1);
    state.coefficients = state.reserve<Complex>(2 * bands * size);
    state.grid = state.reserve<Complex>(2 * bands * points);
    check(cusolverDnCreate(&state.solver));
    check(cusolverDnSetStream(state.solver, stream));
    check(cusolverDnCreateParams(&state.params));
    size_t host_bytes = 0;
    check(cusolverDnXsyevBatched_bufferSize(state.solver, state.params, CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER, size, CUDA_R_64F, state.vectors, size, CUDA_R_64F, state.values,
        CUDA_R_64F, &state.workspace, &host_bytes, 2));
    if (host_bytes) throw std::runtime_error("Gamma MP requires device-only eigensolver workspace");
    state.work = state.reserve<double>((state.workspace + sizeof(double) - 1) / sizeof(double));
    int dimensions[] = {sphere.nz, sphere.ny, sphere.nx};
    if (cufftPlanMany(&state.transform, 3, dimensions, nullptr, 1, points, nullptr, 1, points, CUFFT_Z2Z, 2 * bands) != CUFFT_SUCCESS ||
        cufftSetStream(state.transform, stream) != CUFFT_SUCCESS)
        throw std::runtime_error("Gamma MP orbital FFT setup");
    ATV_CUDA_CHECK(cudaMemcpyAsync(state.modes, modes.data(), size * sizeof(Mode), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(state.differences, differences.data(), size * size * sizeof(int2), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state.packet, 0, sizeof(Packet), stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        den.hartree();
        den.exchange_correlation_spin();
        for (int spin = 0; spin < 2; ++spin) {
            veff_assemble_g(den.d_V_loc_G_, den.d_V_H_G_, den.d_V_xc_spin_G_[spin], den.d_V_eff_G_, den.ng0_, stream);
            assemble<<<(size * size + 255) / 256, 256, 0, stream>>>(den.d_V_eff_G_, state.modes,
                state.differences, size, state.matrix + spin * size * size);
        }
        ATV_CUDA_CHECK(cudaMemcpyAsync(state.vectors, state.matrix, 2 * size * size * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        check(cusolverDnXsyevBatched(state.solver, state.params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, size, CUDA_R_64F, state.vectors, size, CUDA_R_64F, state.values,
            CUDA_R_64F, state.work, state.workspace, nullptr, 0, state.info, 2));
        check_ritz<<<2 * bands, 128, 0, stream>>>(state.matrix, state.vectors, state.values, size, bands, state.errors);
        fill<<<1, 32, 0, stream>>>(state.values, state.errors, state.info, size, bands, width,
                                   state.electrons, state.weights, state.packet);
        ATV_CUDA_CHECK(cudaMemsetAsync(state.grid, 0, 2 * bands * points * sizeof(Complex), stream));
        unpack<<<dim3(1, 2 * bands), 128, 0, stream>>>(state.vectors, state.modes, size, bands,
                                                       state.coefficients, state.grid, points);
        if (cufftExecZ2Z(state.transform, state.grid, state.grid, CUFFT_INVERSE) != CUFFT_SUCCESS)
            throw std::runtime_error("Gamma MP orbital transform");
        for (int spin = 0; spin < 2; ++spin) {
            orbital_density<<<(points + 255) / 256, 256, 0, stream>>>(state.grid + spin * bands * points,
                state.weights + spin * bands, bands, points, state.volume, den.d_rho_r_acc_);
            den.collect_spin_out(spin);
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        cudaStreamEndCapture(stream, &state.graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &state.graph));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&state.executable, state.graph, 0));
}

void GammaMp::prepare_loop(int budget, double tolerance) {
    auto& state = *data_;
    const auto stream = state.stream;
    constexpr size_t workspace_bytes = 4 * 1024 * 1024;
    if (!density_.graph_workspace_)
        ATV_CUDA_CHECK(cudaMalloc(&density_.graph_workspace_, workspace_bytes));
    if (cublasSetWorkspace(density_.blas_, density_.graph_workspace_, workspace_bytes)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Gamma MP mixer workspace setup");
    ATV_CUDA_CHECK(cudaGraphCreate(&state.loop, 0));
    cudaGraphConditionalHandle handle;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, state.loop, budget > 0,
                                                    cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node{};
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, state.loop, nullptr, nullptr, 0, &params));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0],
        nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    cudaGraph_t body{};
    try {
        graph_capture::splice(stream, state.graph);
        density_.mix_spin(0, &state.packet->iterations);
        advance<<<1, 1, 0, stream>>>(handle, state.packet, density_.d_scalars_, budget, tolerance);
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        cudaStreamEndCapture(stream, &body);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &body));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&state.iterations, state.loop, 0));
}

void GammaMp::launch() {
    ATV_CUDA_CHECK(cudaGraphLaunch(data_->iterations, data_->stream));
}

GammaState GammaMp::retrieve(cpu::pw::PWResult& result, double& residual) {
    auto& state = *data_;
    ATV_CUDA_CHECK(cudaGraphLaunch(state.executable, state.stream));
    density_.reduce_spin_device(state.volume);
    final_energy<<<1, 1, 0, state.stream>>>(state.packet, density_.d_scalars_, state.ionic, state.width);
    Packet host{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&host, state.packet, sizeof(host), cudaMemcpyDeviceToHost, state.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(state.stream));
    if (host.error || !std::isfinite(host.energy))
        throw std::runtime_error("Gamma MP invalid state "
                                 + std::to_string(host.error) + " Ritz "
                                 + std::to_string(host.ritz));
    result.energy_ha = host.energy;
    result.energy = 2. * host.energy;
    result.converged = host.stopped;
    result.iterations = host.iterations;
    result.magnetization = host.moment;
    result.n_elec_occ = host.count;
    result.e_fermi = 2. * host.mu;
    result.e_entropy = -2. * state.width * host.entropy;
    residual = host.residual;
    return {state.coefficients, state.weights,
            {density_.d_rho_spin_out_G_[0], density_.d_rho_spin_out_G_[1]},
            host.ritz, host.norm_error};
}
}
