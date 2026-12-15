#include "atomiverse/cuda/planewave/internal/dense.cuh"
#include "atomiverse/cuda/planewave/internal/gamma_mp.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include <cusolverDn.h>
#include <cooperative_groups/reduce.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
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

// Both spins use the same Miller pair and electrostatic potential.
struct SpinPair {
    Complex alpha, beta;
};

__device__ SpinPair potentials(int bin, const Complex* local, const Complex* hartree,
                               const Complex* alpha, const Complex* beta) {
    if (bin < 0) return {};
    const double x = local[bin].x + hartree[bin].x;
    const double y = local[bin].y + hartree[bin].y;
    return {{x + alpha[bin].x, y + alpha[bin].y},
            {x + beta[bin].x, y + beta[bin].y}};
}

__global__ void assemble(const Complex* local, const Complex* hartree,
                         const Complex* alpha, const Complex* beta, const Mode* modes,
                         const int* representatives, const int2* differences,
                         int size, int pairs, double* matrix, double* solver_input) {
    // One lane owns the cosine/sine block for an ordered pair of Γ orbits.
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pairs * pairs) return;
    const int row = representatives[index % pairs], col = representatives[index / pairs];
    const int other_row = modes[row].partner, other_col = modes[col].partner;
    const auto bins = differences[index];
    const auto minus = potentials(bins.x, local, hartree, alpha, beta);
    const auto plus = potentials(bins.y, local, hartree, alpha, beta);
    double scale = row == other_row ? M_SQRT1_2 : 1.;
    if (col == other_col) scale *= M_SQRT1_2;
    const double kinetic = row == col ? modes[row].kinetic : 0.;
    const auto write = [&](int i, int j, double up, double down) {
        const int first = i + j * size, second = first + size * size;
        matrix[first] = up;
        matrix[second] = down;
        // cuSOLVER overwrites its input. Preserve the matrix for the Ritz check.
        if (solver_input) {
            solver_input[first] = up;
            solver_input[second] = down;
        }
    };
    write(row, col, kinetic + scale * (minus.alpha.x + plus.alpha.x),
          kinetic + scale * (minus.beta.x + plus.beta.x));
    if (col != other_col)
        write(row, other_col, scale * (minus.alpha.y - plus.alpha.y),
              scale * (minus.beta.y - plus.beta.y));
    if (row != other_row)
        write(other_row, col, -scale * (minus.alpha.y + plus.alpha.y),
              -scale * (minus.beta.y + plus.beta.y));
    if (row != other_row && col != other_col)
        write(other_row, other_col, kinetic + (minus.alpha.x - plus.alpha.x),
              kinetic + (minus.beta.x - plus.beta.x));
}

__device__ Complex coefficient(const double* column, int row, int partner) {
    Complex value{column[row], 0.};
    if (partner != row) {
        value.x = M_SQRT1_2 * column[min(row, partner)];
        value.y = (row < partner ? -M_SQRT1_2 : M_SQRT1_2) * column[max(row, partner)];
    }
    return value;
}

__global__ void pack_spins(const double* vectors, const Mode* modes, int size,
                           int bands, Complex* coefficients, Complex* grid, int points) {
    const int row = threadIdx.x;
    if (row >= size) return;
    const int band = blockIdx.x;
    const auto* column = vectors + band * size;
    const auto mode = modes[row];
    const auto alpha = coefficient(column, row, mode.partner);
    const auto beta = coefficient(column + size * size, row, mode.partner);
    coefficients[band * size + row] = alpha;
    coefficients[(bands + band) * size + row] = beta;
    grid[band * points + mode.bin] = {alpha.x - beta.y, alpha.y + beta.x};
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

// One warp covers both spin spectra. Inactive lanes contribute zero and
// participate in every collective so the root search takes one common path.
namespace cg = cooperative_groups;
using SpectrumWarp = cg::thread_block_tile<32>;

// One block per spin. Save the Householder vectors below the diagonal
// until the retained tridiagonal eigenvectors have been back-transformed.
__global__ void lowest_symmetric(const double* matrix, int n, int bands,
                                 double* vectors, double* values, int* info) {
    using Sum = cub::BlockReduce<double, 128>;
    __shared__ typename Sum::TempStorage scratch;
    __shared__ double diagonal[128], off[128], v[128], w[128], scalar;
    extern __shared__ double a[];
    const int row = threadIdx.x, spin = blockIdx.x;
    matrix += spin * n * n;
    vectors += spin * n * n;
    values += spin * n;
    if (!row)
        info[spin] = 0;
    for (int i = row; i < n * n; i += 128) {
        const int r = i % n, c = i / n;
        a[i] = matrix[r >= c ? i : r * n + c];
    }
    __syncthreads();
    for (int k = 0; k < n - 1; ++k) {
        const bool active = row > k && row < n;
        const double x = active ? a[k * n + row] : 0.;
        const double norm2 = Sum(scratch).Sum(x * x);
        if (!row) {
            const double first = a[k * n + k + 1];
            const double beta = -copysign(sqrt(norm2), first);
            off[k] = beta;
            scalar = norm2 > 0. ? rsqrt(2. * (norm2 - beta * first)) : 0.;
        }
        __syncthreads();
        v[row] = (x - (row == k + 1 ? off[k] : 0.)) * scalar;
        if (active)
            vectors[k * n + row] = v[row];
        __syncthreads();
        double av = 0.;
        if (active) {
#pragma unroll 4
            for (int j = k + 1; j < n; ++j)
                av += a[j * n + row] * v[j];
        }
        const double dot = Sum(scratch).Sum(v[row] * av);
        if (!row)
            scalar = dot;
        __syncthreads();
        w[row] = 2. * (av - scalar * v[row]);
        __syncthreads();
        if (active) {
#pragma unroll 4
            for (int j = k + 1; j < n; ++j)
                a[j * n + row] -= v[row] * w[j] + w[row] * v[j];
        }
        __syncthreads();
    }
    if (row < n)
        diagonal[row] = a[row * n + row];
    if (!row)
        off[n - 1] = 0.;
    __syncthreads();

    // Gershgorin enclosure. Each half warp brackets one ordered eigenvalue
    // by counting negative LDL pivots at 15 interior points per round.
    double radius = 0.;
    for (int i = 0; i < n; ++i)
        radius = fmax(radius, fabs(diagonal[i]) + fabs(off[i])
                                  + (i ? fabs(off[i - 1]) : 0.));
    const double scale = fmax(radius, 1.);
    const int band = row / 16, lane = row % 16;
    double lo = -scale, hi = scale;
    const auto tile = cg::tiled_partition<16>(cg::this_thread_block());
    if (band < bands) {
        for (int step = 0; step < 16; ++step) {
            const double dx = (hi - lo) / 16.;
            const double shift = lo + lane * dx;
            double correction = 0.;
            int below = 0;
            for (int i = 0; i < n; ++i) {
                double pivot = diagonal[i] - shift - correction;
                if (fabs(pivot) < 1.e-280)
                    pivot = -1.e-280;
                below += pivot < 0.;
                correction = off[i] * off[i] / pivot;
            }
            const int left = __popc(tile.ballot(lane && below <= band));
            hi = lo + (left + 1) * dx;
            lo += left * dx;
        }
        if (!lane)
            values[band] = lo;
    }
    __syncthreads();

    // Inverse iteration with independent starting columns. Reuse the
    // reduced matrix for the columns and their shifted LDL factors.
    double* pivots = a + n * bands;
    if (row < bands) {
        unsigned seed = row + 1;
        for (int i = 0; i < n; ++i) {
            seed = 1664525u * seed + 1013904223u;
            a[row * n + i] = double(seed) * 0x1p-32 - .5;
        }
    }
    __syncthreads();
    for (int iteration = 0; iteration < 2; ++iteration) {
        if (row < bands) {
            double* q = a + row * n;
            double* inv = pivots + row * n;
            const double shift = values[row];
            const double floor = scale * 0x1p-48;
            for (int i = 0; i < n; ++i) {
                const double l = i ? off[i - 1] * inv[i - 1] : 0.;
                const double p =
                    diagonal[i] - shift - (i ? l * off[i - 1] : 0.);
                inv[i] = 1. / (fabs(p) < floor ? copysign(floor, p) : p);
                if (i)
                    q[i] -= l * q[i - 1];
            }
            double next = 0.;
            for (int i = n - 1; i >= 0; --i)
                q[i] = next = (q[i] - off[i] * next) * inv[i];
        }
        __syncthreads();
        // Deflate earlier columns, including repeated eigenvalues.
        for (int j = 0; j < bands; ++j) {
            double x = row < n ? a[j * n + row] : 0.;
            for (int k = 0; k < j; ++k) {
                const double y = row < n ? a[k * n + row] : 0.;
                const double dot = Sum(scratch).Sum(x * y);
                if (!row)
                    scalar = dot;
                __syncthreads();
                x -= scalar * y;
                __syncthreads();
            }
            const double squared = Sum(scratch).Sum(x * x);
            if (!row)
                scalar = rsqrt(squared);
            __syncthreads();
            if (row < n)
                a[j * n + row] = x * scalar;
            __syncthreads();
        }
    }
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    for (int j = row / 32; j < bands; j += 4) {
        auto* q = a + j * n;
        for (int k = n - 2; k >= 0; --k) {
            double dot = 0.;
            for (int i = k + 1 + row % 32; i < n; i += 32)
                dot += vectors[k * n + i] * q[i];
            dot = cg::reduce(warp, dot, cg::plus<double>{});
            for (int i = k + 1 + row % 32; i < n; i += 32)
                q[i] -= 2. * dot * vectors[k * n + i];
            warp.sync();
        }
    }
    __syncthreads();
    for (int i = row; i < n * bands; i += 128)
        vectors[i] = a[i];
}

__device__ double count_error(SpectrumWarp warp, double level, bool active,
                              double width, double mu, int target, bool mp) {
    const double weight = active ? occupation((level - mu) / width, mp) : 0.;
    return cg::reduce(warp, weight, cg::plus<double>{}) - target;
}

__device__ double shared_mu(SpectrumWarp warp, double level, bool active,
                            double width, int target, double lower, double upper) {
    double mu = 0.;
    for (int pass = 0; pass < 2; ++pass) {
        double low = lower, high = upper;
        for (int step = 0; step < 200; ++step) {
            mu = .5 * low + .5 * high;
            const double error = count_error(warp, level, active, width, mu, target, pass);
            if (fabs(error) <= 1e-10 || mu == low || mu == high) break;
            if (error < 0.) low = mu;
            else high = mu;
        }
        if (pass) return mu;
        for (int step = 0; step < 100; ++step) {
            const double error = count_error(warp, level, active, width, mu, target, true);
            if (fabs(error) <= 1e-10) return mu;
            const double arg = (level - mu) / width;
            double slope = 0., curvature = 0.;
            if (active && fabs(arg) <= 40.) {
                const double kernel = exp(-arg * arg) / sqrt(M_PI);
                slope = (1.5 - arg * arg) * kernel / width;
                curvature = arg * (5. - 2. * arg * arg) * kernel / (width * width);
            }
            const double first = cg::reduce(warp, slope, cg::plus<double>{});
            const double second = cg::reduce(warp, curvature, cg::plus<double>{});
            const double denominator = fabs(first * first + error * second);
            if (!(denominator > 0.) || !isfinite(denominator)) break;
            double delta = error * first / denominator;
            bool accepted = false;
            for (int trial = 0; trial < 30; ++trial, delta *= .5) {
                const double next = mu - delta;
                if (next >= lower && next <= upper &&
                    fabs(count_error(warp, level, active, width, next, target, true)) < fabs(error)) {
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
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const int lane = warp.thread_rank(), count = 2 * bands;
    const bool active = lane < count;
    const double level = active ? values[lane / bands * size + lane % bands] : 0.;
    const double lower = fmin(values[0], values[size]) - 10. * width;
    const double upper = fmax(values[bands - 1], values[size + bands - 1]) + 10. * width;
    const double mu = shared_mu(warp, level, active, width, electrons, lower, upper);
    if (lane) return;
    if (info[0] || info[1]) packet->error = 1;
    packet->mu = mu;
    packet->count = packet->moment = packet->entropy = packet->band = 0.;
    for (int index = 0; index < count; ++index) {
        const double energy = values[index / bands * size + index % bands];
        const double arg = (energy - mu) / width;
        const double weight = occupation(arg, true);
        weights[index] = weight;
        packet->count += weight;
        packet->moment += index < bands ? weight : -weight;
        packet->band += weight * energy;
        if (fabs(arg) <= 40.)
            packet->entropy += (.25 - .5 * arg * arg) * exp(-arg * arg) / sqrt(M_PI);
        const auto errors = diagnostics[index];
        if (!(errors.x <= 1e-10 && errors.y <= 1e-10)) packet->error = 2;
        packet->ritz = fmax(packet->ritz, errors.x);
        packet->norm_error = fmax(packet->norm_error, errors.y);
    }
    if (!(fabs(packet->count - electrons) <= 1e-10)) packet->error = 3;
}

__global__ void orbital_density(Complex* grid, const double* weights, int bands,
                                int points, double volume) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= points) return;
    Complex total{};
    for (int band = 0; band < bands; ++band) {
        const auto value = grid[band * points + point];
        total.x += weights[band] * value.x * value.x;
        total.y += weights[bands + band] * value.y * value.y;
    }
    grid[point] = {total.x / volume, total.y / volume};
}

__global__ void project_spins(const Complex* grid, const int2* bins, int count,
                              double scale, Complex* alpha, Complex* beta) {
    const int mode = blockIdx.x * blockDim.x + threadIdx.x;
    if (mode >= count) return;
    const auto positive = grid[bins[mode].x];
    const auto negative = grid[bins[mode].y];
    alpha[mode] = {scale * (positive.x + negative.x), scale * (positive.y - negative.y)};
    beta[mode] = {scale * (positive.y + negative.y), scale * (negative.x - positive.x)};
}

__global__ void finish_energy(Packet* packet, const double* terms, double ionic,
                              double width) {
    packet->energy = packet->band - terms[1] - terms[2] + terms[0] + ionic
                     - width * packet->entropy;
}

__global__ void accept(cudaGraphConditionalHandle handle, Packet* packet,
                       const double* terms, int limit, double tolerance) {
    ++packet->iterations;
    packet->residual = terms[4];
    if (!isfinite(terms[4]))
        packet->error = 4;
    packet->stopped = packet->iterations > 2 && terms[4] < tolerance;
    cudaGraphSetConditional(handle, !packet->stopped && !packet->error
                                        && packet->iterations < limit);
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
    double width, volume, ionic;
    double* weights;
    Complex* coefficients;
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
        if (params) dense().cusolverDnDestroyParams(params);
        if (solver) dense().cusolverDnDestroy(solver);
        for (auto* memory : allocations) cudaFree(memory);
    }
};

GammaMp::~GammaMp() = default;

GammaMp::GammaMp(DeviceDensity& den, const cpu::pw::internal::PWSetup& problem,
                 int bands, double width, int limit, double tolerance)
    : data_(std::make_unique<Storage>()), density_(den) {
    auto& state = *data_;
    const auto& wave = problem.mesh.gv_k.at(0);
    const auto& sphere = problem.gv0;
    const int size = wave.count(), points = den.nr_;
    if (limit < 1 || size > 128 || bands > 16 || bands < 1 || bands > size || den.depth_ > 8
        || !den.spin_ || !(width > 0.) || !std::isfinite(width)
        || points > INT_MAX / (2 * bands))
        throw std::invalid_argument("Gamma MP block shape");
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
    std::vector<int2> density_bins(sphere.count());
    for (int row = 0; row < sphere.count(); ++row) {
        density_bins[row] = {bin(sphere.h[row], sphere.k[row], sphere.l[row]),
                             bin(-sphere.h[row], -sphere.k[row], -sphere.l[row])};
        indices[density_bins[row].x] = row;
    }
    // The cosine and sine columns for ±G share both potential bins.
    // Enumerate each orbit once, including the self-conjugate zero mode.
    std::vector<int> representatives;
    representatives.reserve(size);
    for (int row = 0; row < size; ++row) {
        const int partner = modes[row].partner;
        if (row > partner) continue;
        representatives.push_back(row);
    }
    const int pairs = static_cast<int>(representatives.size());
    std::vector<int2> differences(pairs * pairs);
    for (int col = 0; col < pairs; ++col) {
        for (int row = 0; row < pairs; ++row) {
            const int left = representatives[row], right = representatives[col];
            const auto lookup = [&](int sign) {
                return indices[bin(wave.h[left] + sign * wave.h[right],
                                   wave.k[left] + sign * wave.k[right],
                                   wave.l[left] + sign * wave.l[right])];
            };
            differences[row + col * pairs] = {lookup(-1), lookup(1)};
        }
    }
    auto* device_representatives = state.reserve<int>(pairs);
    auto* device_modes = state.reserve<Mode>(size);
    auto* device_bins = state.reserve<int2>(sphere.count());
    auto* device_differences = state.reserve<int2>(differences.size());
    auto* matrix = state.reserve<double>(2 * size * size);
    auto* vectors = state.reserve<double>(2 * size * size);
    auto* values = state.reserve<double>(2 * size);
    auto* errors = state.reserve<double2>(2 * bands);
    state.weights = state.reserve<double>(2 * bands);
    auto* info = state.reserve<int>(2);
    state.packet = state.reserve<Packet>(1);
    state.coefficients = state.reserve<Complex>(2 * bands * size);
    auto* grid = state.reserve<Complex>(bands * points);
    const size_t matrix_bytes = size_t(size) * size * sizeof(double);
    int device = 0, limit_bytes = 0;
    cudaFuncAttributes attributes{};
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(
        &limit_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    ATV_CUDA_CHECK(cudaFuncGetAttributes(&attributes, lowest_symmetric));
    const bool partial =
        bands <= 8 && 2 * bands <= size
        && matrix_bytes + attributes.sharedSizeBytes <= size_t(limit_bytes);
    size_t workspace = 0;
    if (partial) {
        ATV_CUDA_CHECK(cudaFuncSetAttribute(
            lowest_symmetric, cudaFuncAttributeMaxDynamicSharedMemorySize,
            limit_bytes - int(attributes.sharedSizeBytes)));
    } else {
        size_t host_bytes = 0;
        check(dense().cusolverDnCreate(&state.solver));
        check(dense().cusolverDnSetStream(state.solver, stream));
        check(dense().cusolverDnCreateParams(&state.params));
        check(dense().cusolverDnXsyevBatched_bufferSize(
            state.solver, state.params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, size, CUDA_R_64F, vectors, size, CUDA_R_64F,
            values, CUDA_R_64F, &workspace, &host_bytes, 2));
        if (host_bytes)
            throw std::runtime_error(
                "Gamma MP requires device-only eigensolver workspace");
    }
    // Diagonalization and inverse transforms are ordered on the same
    // stream in both graphs. Their scratch lifetimes never overlap.
    size_t fft_bytes = 0;
    int dimensions[] = {sphere.nz, sphere.ny, sphere.nx};
    if (cufftCreate(&state.transform) != CUFFT_SUCCESS ||
        cufftSetAutoAllocation(state.transform, 0) != CUFFT_SUCCESS ||
        cufftMakePlanMany(state.transform, 3, dimensions, nullptr, 1, points,
                          nullptr, 1, points, CUFFT_Z2Z, bands,
                          &fft_bytes) != CUFFT_SUCCESS)
        throw std::runtime_error("Gamma MP orbital FFT setup");
    auto* work = state.reserve<unsigned char>(
        std::max({workspace, fft_bytes, size_t{1}}));
    if (cufftSetWorkArea(state.transform, work) != CUFFT_SUCCESS ||
        cufftSetStream(state.transform, stream) != CUFFT_SUCCESS)
        throw std::runtime_error("Gamma MP orbital FFT workspace");
    ATV_CUDA_CHECK(cudaMemcpyAsync(device_representatives, representatives.data(),
                                   pairs * sizeof(int), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(device_modes, modes.data(), size * sizeof(Mode), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(device_bins, density_bins.data(), density_bins.size() * sizeof(int2), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(device_differences, differences.data(), differences.size() * sizeof(int2), cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state.packet, 0, sizeof(Packet), stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        den.hartree();
        den.exchange_correlation_spin();
        assemble<<<(pairs * pairs + 255) / 256, 256, 0, stream>>>(
            den.d_V_loc_G_, den.d_V_H_G_, den.d_V_xc_spin_G_[0],
            den.d_V_xc_spin_G_[1], device_modes, device_representatives,
            device_differences, size, pairs, matrix, partial ? nullptr : vectors);
        if (partial) {
            lowest_symmetric<<<2, 128, matrix_bytes, stream>>>(
                matrix, size, bands, vectors, values, info);
        } else {
            check(dense().cusolverDnXsyevBatched(
                state.solver, state.params, CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_LOWER, size, CUDA_R_64F, vectors, size,
                CUDA_R_64F, values, CUDA_R_64F, work, workspace, nullptr, 0,
                info, 2));
        }
        check_ritz<<<2 * bands, 128, 0, stream>>>(matrix, vectors, values, size, bands, errors);
        fill<<<1, 32, 0, stream>>>(values, errors, info, size, bands, width,
                                   problem.ions.n_elec, state.weights, state.packet);
        ATV_CUDA_CHECK(cudaMemsetAsync(grid, 0, bands * points * sizeof(Complex), stream));
        pack_spins<<<bands, 128, 0, stream>>>(vectors, device_modes, size, bands,
                                             state.coefficients, grid, points);
        if (cufftExecZ2Z(state.transform, grid, grid, CUFFT_INVERSE) != CUFFT_SUCCESS)
            throw std::runtime_error("Gamma MP orbital transform");
        orbital_density<<<(points + 255) / 256, 256, 0, stream>>>(
            grid, state.weights, bands, points, state.volume);
        den.fft_.c2c_fwd(grid);
        project_spins<<<(den.ng0_ + 255) / 256, 256, 0, stream>>>(
            grid, device_bins, den.ng0_, .5 / points, den.d_rho_spin_out_G_[0],
            den.d_rho_spin_out_G_[1]);
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        cudaStreamEndCapture(stream, &state.graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &state.graph));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&state.executable, state.graph, 0));

    // Reuse the unconditional refresh graph as the first node of each
    // iteration. Only the WHILE body advances the joint Pulay history.
    ATV_CUDA_CHECK(cudaGraphCreate(&state.loop, 0));
    cudaGraphConditionalHandle handle;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &handle, state.loop, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node{};
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, state.loop, nullptr, nullptr, 0, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
        graph_capture::splice(stream, state.graph);
        den.mix_spin_device(&state.packet->iterations, &state.packet->stopped);
        accept<<<1, 1, 0, stream>>>(handle, state.packet, den.d_scalars_, limit, tolerance);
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
    finish_energy<<<1, 1, 0, state.stream>>>(state.packet, density_.d_scalars_,
                                            state.ionic, state.width);
    ATV_CUDA_CHECK(cudaGetLastError());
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
            host.ritz, host.norm_error, state.stream};
}
}
