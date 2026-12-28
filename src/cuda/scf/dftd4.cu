#include "../../cpu/scf/internal/d4_basis.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/dftd4.cuh"

#include <algorithm>
#include <cmath>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_reduce.cuh>
#include <cusolverDn.h>
#include <math_constants.h>

namespace ATV::cuda::scf {
namespace {
using Basis = cpu::scf::internal::D4Basis;
constexpr int threads = 128;
constexpr double sqrt_pi = 1.772453850905516;
struct Parameters {
    double s6, s8, a1, a2, ga, wf, charge, s9;
};

// Directed rows own the atom derivatives. Only the ATM triangle sweep
// scatters to edges, with the lower index first.
struct View {
    int n, stride;
    int *species, *neighbors, *degree, *info;
    Basis::Element* elements;
    Basis::Reference* states;
    double *coeff, *xyz, *matrix, *q, *lambda, *cn, *rhs_prime, *dedcn;
    double *weight, *dwcn, *dwq, *neutral, *dncn;
    double *c6, *dc6, *r0, *distance2, *edge_energy, *edge_grad;
    double *energies, *out;

    __device__ const Basis::Element& element(int i) const {
        return elements[species[i]];
    }
    __device__ double delta(int i, int j, int axis) const {
        return xyz[axis * n + i] - xyz[axis * n + j];
    }
    __device__ double squared(int i, int j) const {
        double x = delta(i, j, 0), y = delta(i, j, 1), z = delta(i, j, 2);
        return x * x + y * y + z * z;
    }
};

__device__ double electronegativity(double a, double b) {
    double d = fabs(a - b) + 19.08857;
    return 4.10451 * exp(-d * d / (2 * 11.28174 * 11.28174));
}

// One block writes one contiguous column of the symmetric EEQ system.
__global__ void assemble(View v, double charge) {
    int i = blockIdx.x, n = v.n, m = n + 1;
    const auto& a = v.element(i);
    ::cuda::std::array<double, 2> local{};
    for (int j = threadIdx.x; j < n; j += threads) {
        if (i == j)
            continue;
        const auto& b = v.element(j);
        double x = v.squared(i, j), r = sqrt(x);
        double gam = 1 / (a.rad * a.rad + b.rad * b.rad);
        v.matrix[i * m + j] = erf(sqrt(x * gam)) / r;
        if (x <= 900 && x >= 1e-12) {
            double rc = a.cov + b.cov;
            double c = 0.5 * (1 + erf(-7.5 * (r - rc) / rc));
            local[0] += c;
            local[1] += c * electronegativity(a.en, b.en);
        }
    }
    using Reduce = cub::BlockReduce<::cuda::std::array<double, 2>, threads>;
    __shared__ typename Reduce::TempStorage temp;
    auto totals = Reduce(temp).Reduce(local, SumComponents<double, 2>{});
    if (threadIdx.x == 0) {
        double raw = totals[0];
        double cn = log(1 + exp(8.0)) - log(1 + exp(8 - raw));
        double root = sqrt(cn + 1e-14);
        v.cn[i] = totals[1];
        v.rhs_prime[i] = a.kcn * (0.5 * cn + 1e-14) / (root * root * root)
                         / (1 + exp(raw - 8));
        v.matrix[i * m + i] = a.eta + 0.7978845608028654 / a.rad;
        v.matrix[i * m + n] = v.matrix[n * m + i] = 1;
        v.q[i] = -a.chi + a.kcn / root * cn;
        if (i == 0) {
            v.matrix[n * m + n] = 0;
            v.q[n] = charge;
            v.lambda[n] = 0;
        }
    }
}

__global__ void weights(View v, Parameters p) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= v.n)
        return;
    const auto& a = v.element(i);
    double norm = 0, dnorm = 0, maxcn = 0;
    for (int r = 0; r < a.count; ++r) {
        const auto& ref = v.states[a.offset + r];
        double d = v.cn[i] - ref.cn, w = 0, dw = 0;
        maxcn = fmax(maxcn, ref.cn);
        for (int k = 1; k <= ref.multiplicity; ++k) {
            double t = exp(-k * p.wf * d * d);
            w += t;
            dw += -2 * k * p.wf * d * t;
        }
        v.weight[r * v.n + i] = w;
        v.dwcn[r * v.n + i] = dw;
        norm += w;
        dnorm += dw;
    }
    double q = v.q[i] + a.zeff;
    for (int r = 0; r < a.count; ++r) {
        const auto& ref = v.states[a.offset + r];
        int idx = r * v.n + i;
        double w = fabs(maxcn - ref.cn) < 1e-12 ? 1 : 0, dw = 0;
        if (norm > 1e-150) {
            w = v.weight[idx] / norm;
            dw = (v.dwcn[idx] - w * dnorm) / norm;
        }
        double u = q > 0 ? exp(a.gamma * (1 - ref.charge / q)) : 0;
        double z = exp(p.ga * (1 - u));
        v.weight[idx] = w * z;
        v.dwcn[idx] = dw * z;
        v.dwq[idx] =
            q > 0 ? -w * z * p.ga * a.gamma * ref.charge * u / (q * q) : 0;
        if (p.s9 != 0) {
            v.neutral[idx] = w * ref.neutral;
            v.dncn[idx] = dw * ref.neutral;
        }
    }
}

// Contract the reference matrix against atom j first. The same inner
// products give C6 and both partial derivatives for atom i.
__global__ void pairs(View v, Parameters p) {
    int i = blockIdx.x, n = v.n;
    const auto& a = v.element(i);
    ::cuda::std::array<double, 6> row{};
    for (int j = threadIdx.x; j < n; j += threads) {
        int ij = i * n + j;
        double x = v.squared(i, j);
        bool atm = p.s9 != 0 && x <= 1600 && x >= 1e-24;
        if (p.s9 != 0)
            v.distance2[ij] = atm ? x : 0;
        if (i == j || x > 3600 || x < 1e-24)
            continue;
        const auto& b = v.element(j);
        double c = 0, dc = 0, dq = 0, cn = 0, dcn = 0;
        for (int r = 0; r < a.count; ++r) {
            double charged = 0, neutral = 0;
            for (int s = 0; s < b.count; ++s) {
                double coeff =
                    v.coeff[(a.offset + r) * v.stride + b.offset + s];
                charged += coeff * v.weight[s * n + j];
                if (atm)
                    neutral += coeff * v.neutral[s * n + j];
            }
            c += charged * v.weight[r * n + i];
            dc += charged * v.dwcn[r * n + i];
            dq += charged * v.dwq[r * n + i];
            if (atm) {
                cn += neutral * v.neutral[r * n + i];
                dcn += neutral * v.dncn[r * n + i];
            }
        }
        double ratio = 3 * a.r4r2 * b.r4r2;
        double radius = p.a1 * sqrt(ratio) + p.a2;
        if (atm) {
            v.c6[ij] = cn;
            v.dc6[ij] = dcn;
            v.r0[ij] = radius;
        }
        double r6 = x * x * x, r8 = r6 * x;
        double t6 = 1 / (r6 + pow(radius, 6)), t8 = 1 / (r8 + pow(radius, 8));
        double factor = -p.s6 * t6 - p.s8 * ratio * t8;
        double radial =
            -c * (6 * p.s6 * r6 * t6 * t6 + 8 * p.s8 * ratio * r8 * t8 * t8)
            / x;
        row[0] += 0.5 * c * factor;
        row[1] += dc * factor;
        row[2] += dq * factor;
        for (int k = 0; k < 3; ++k)
            row[3 + k] += radial * v.delta(i, j, k);
    }
    using Reduce = cub::BlockReduce<::cuda::std::array<double, 6>, threads>;
    __shared__ typename Reduce::TempStorage temp;
    auto sum = Reduce(temp).Reduce(row, SumComponents<double, 6>{});
    if (threadIdx.x == 0) {
        v.energies[i] = sum[0];
        v.dedcn[i] = sum[1];
        v.lambda[i] = sum[2];
        for (int k = 0; k < 3; ++k)
            v.out[1 + k * n + i] = sum[3 + k];
    }
}

__global__ void adjacency(View v) {
    int i = blockIdx.x;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage temp;
    int count = 0;
    for (int base = i + 1; base < v.n; base += threads) {
        int j = base + threadIdx.x;
        int valid = j < v.n && v.distance2[i * v.n + j] > 0;
        int offset, total;
        Scan(temp).ExclusiveSum(valid, offset, total);
        if (valid)
            v.neighbors[i * v.n + count + offset] = j;
        count += total;
        __syncthreads();
    }
    if (threadIdx.x == 0)
        v.degree[i] = count;
}

// Each block walks a bounded batch of forward edges. Sorted adjacency
// enforces i < j < k. Test jk independently to close the triangle.
__global__ void triples(View v, double s9) {
    int i = blockIdx.x, n = v.n;
    for (int u = blockIdx.y; u < v.degree[i]; u += gridDim.y) {
        int j = v.neighbors[i * n + u], ij = i * n + j;
        for (int t = u + 1 + threadIdx.x; t < v.degree[i]; t += threads) {
            int k = v.neighbors[i * n + t], ik = i * n + k, jk = j * n + k;
            double x = v.distance2[ij], y = v.distance2[jk],
                   z = v.distance2[ik];
            if (y == 0)
                continue;
            double prod = x * y * z, root = sqrt(prod);
            double inv3 = 1 / (prod * root), inv5 = inv3 / prod;
            double radius = v.r0[ij] * v.r0[jk] * v.r0[ik];
            double damp = 1 / (1 + 6 * pow(radius / root, 16.0 / 3));
            double poly = (x + y - z) * (x - y + z) * (-x + y + z);
            double angular = 0.375 * poly * inv5;
            double scale =
                s9 * sqrt(fabs(v.c6[ij] * v.c6[jk] * v.c6[ik])) * damp;
            double energy = scale * (angular + inv3);
            // dE/dx = common/x + scale * (3/8) P_x / prod^(5/2).
            double common = energy * (16.0 / 6) * (1 - damp)
                            - scale * (2.5 * angular + 1.5 * inv3);
            for (int side = 0; side < 3; ++side) {
                int edge = side == 0 ? ij : (side == 1 ? jk : ik);
                double derivative =
                    2 * x * (y + z) - 3 * x * x + (y - z) * (y - z);
                atomicAdd(v.edge_grad + edge,
                          common / x + scale * 0.375 * inv5 * derivative);
                atomicAdd(v.edge_energy + edge, energy);
                double old = x;
                x = y;
                y = z;
                z = old;
            }
        }
    }
}

__global__ void neutral_response(View v) {
    int i = blockIdx.x, n = v.n;
    ::cuda::std::array<double, 2> row{};
    for (int j = threadIdx.x; j < n; j += threads) {
        int ij = min(i, j) * n + max(i, j);
        if (v.distance2[ij] == 0)
            continue;
        double e = v.edge_energy[ij];
        if (i < j)
            row[0] += e / 3;
        if (fabs(v.c6[ij]) > 1e-300)
            row[1] += 0.5 * e * v.dc6[i * n + j] / v.c6[ij];
    }
    using Reduce = cub::BlockReduce<::cuda::std::array<double, 2>, threads>;
    __shared__ typename Reduce::TempStorage temp;
    auto sum = Reduce(temp).Reduce(row, SumComponents<double, 2>{});
    if (threadIdx.x == 0) {
        v.energies[i] += sum[0];
        v.dedcn[i] += sum[1];
    }
}

__global__ void response(View v, bool atm) {
    int i = blockIdx.x, n = v.n;
    const auto& a = v.element(i);
    ::cuda::std::array<double, 3> row{};
    for (int j = threadIdx.x; j < n; j += threads) {
        if (i == j)
            continue;
        double x = v.squared(i, j), r = sqrt(x);
        const auto& b = v.element(j);
        double beta = 1 / sqrt(a.rad * a.rad + b.rad * b.rad), br = beta * r;
        double dm = 2 * beta * exp(-br * br) / (sqrt_pi * r) - erf(br) / x;
        double radial = dm * (v.lambda[i] * v.q[j] + v.lambda[j] * v.q[i]);
        if (x <= 900 && x >= 1e-12) {
            double rc = a.cov + b.cov, u = -7.5 * (r - rc) / rc;
            double de =
                v.lambda[i] * v.rhs_prime[i] + v.lambda[j] * v.rhs_prime[j]
                + electronegativity(a.en, b.en) * (v.dedcn[i] + v.dedcn[j]);
            radial += de * 7.5 * exp(-u * u) / (rc * sqrt_pi);
        }
        double pref = radial / r;
        if (atm)
            pref -= 2 * v.edge_grad[min(i, j) * n + max(i, j)];
        for (int k = 0; k < 3; ++k)
            row[k] += pref * v.delta(i, j, k);
    }
    using Reduce = cub::BlockReduce<::cuda::std::array<double, 3>, threads>;
    __shared__ typename Reduce::TempStorage temp;
    auto sum = Reduce(temp).Reduce(row, SumComponents<double, 3>{});
    if (threadIdx.x == 0)
        for (int k = 0; k < 3; ++k)
            v.out[1 + k * n + i] += sum[k];
}

__global__ void validate(View v, bool forces) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= v.n)
        return;
    bool bad = v.info[0] || v.info[1] || !isfinite(v.q[i]);
    if (forces) {
        bad = bad || v.info[2] || !isfinite(v.lambda[i]);
        for (int k = 0; k < 3; ++k)
            bad = bad || !isfinite(v.out[1 + k * v.n + i]);
    }
    if (bad)
        v.energies[i] =
            CUDART_NAN; // Propagate solver failure through the energy reduction.
}

void solver_check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("D4 EEQ cuSOLVER status "
                                 + std::to_string(status));
}
} // namespace

struct D4::Workspace {
    cudaStream_t stream{};
    cusolverDnHandle_t solver{};
    View v{};
    std::vector<int> numbers;
    int device{};
    double ga{}, gc{};
    double *host{}, *lu_work{};
    int* pivots{};
    size_t bytes{};
    unsigned char* scratch{};
    std::vector<void*> allocations;

    ~Workspace() {
        if (solver)
            cusolverDnDestroy(solver);
        for (auto ptr : allocations)
            cudaFree(ptr);
        if (host)
            cudaFreeHost(host);
        if (stream)
            cudaStreamDestroy(stream);
    }

    template <class T>
    void allocate(T*& ptr, size_t count) {
        allocations.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&allocations.back(), count * sizeof(T)));
        ptr = static_cast<T*>(allocations.back());
    }

    template <class T>
    void upload(T*& ptr, const std::vector<T>& data) {
        allocate(ptr, data.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(ptr, data.data(),
                                       data.size() * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
    }

    void setup(const D4& method, const int* z, int n, int current, bool atm) {
        device = current;
        ga = method.ga;
        gc = method.gc;
        v.n = n;
        const int m = n + 1;
        numbers.assign(z, z + n);
        Basis basis(numbers, ga, gc);
        v.stride = static_cast<int>(basis.states.size());
        size_t weights_count = 0;
        for (auto& a : basis.elements)
            weights_count = std::max(weights_count, size_t(a.count) * n);
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        solver_check(cusolverDnCreate(&solver));
        solver_check(cusolverDnSetStream(solver, stream));
        upload(v.elements, basis.elements);
        upload(v.species, basis.species);
        upload(v.states, basis.states);
        upload(v.coeff, basis.coefficients);
        allocate(v.matrix, m * m);
        allocate(v.info, 3);
        allocate(pivots, m);
        allocate(v.xyz, 3 * n);
        allocate(v.out, 3 * n + 1);
        allocate(v.q, m);
        allocate(v.lambda, m);
        allocate(v.cn, n);
        allocate(v.rhs_prime, n);
        allocate(v.dedcn, n);
        allocate(v.energies, n);
        allocate(v.weight, weights_count);
        allocate(v.dwcn, weights_count);
        allocate(v.dwq, weights_count);
        if (atm) {
            allocate(v.neutral, weights_count);
            allocate(v.dncn, weights_count);
            allocate(v.degree, n);
            allocate(v.neighbors, n * n);
            allocate(v.distance2, n * n);
            allocate(v.c6, n * n);
            allocate(v.dc6, n * n);
            allocate(v.r0, n * n);
            allocate(v.edge_energy, n * n);
            allocate(v.edge_grad, n * n);
        }
        int lwork;
        solver_check(
            cusolverDnDgetrf_bufferSize(solver, m, m, v.matrix, m, &lwork));
        allocate(lu_work, lwork);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, v.energies, v.out,
                                              n, stream));
        allocate(scratch, bytes);
        ATV_CUDA_CHECK(cudaMallocHost(&host, (6 * n + 1) * sizeof(double)));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void launch(Parameters p, bool forces) {
        int n = v.n, m = n + 1, blocks = grid_size(n, threads);
        ATV_CUDA_CHECK(cudaMemcpyAsync(v.xyz, host, 3 * n * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        assemble<<<n, threads, 0, stream>>>(v, p.charge);
        solver_check(cusolverDnDgetrf(solver, m, m, v.matrix, m, lu_work,
                                      pivots, v.info));
        solver_check(cusolverDnDgetrs(solver, CUBLAS_OP_N, m, 1, v.matrix, m,
                                      pivots, v.q, m, v.info + 1));
        weights<<<blocks, threads, 0, stream>>>(v, p);
        pairs<<<n, threads, 0, stream>>>(v, p);
        const bool atm = p.s9 != 0;
        if (atm) {
            ATV_CUDA_CHECK(cudaMemsetAsync(v.edge_energy, 0,
                                           n * n * sizeof(double), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(v.edge_grad, 0,
                                           n * n * sizeof(double), stream));
            adjacency<<<n, threads, 0, stream>>>(v);
            triples<<<dim3(n, std::min(32, n)), threads, 0, stream>>>(v, p.s9);
            neutral_response<<<n, threads, 0, stream>>>(v);
        }
        if (forces) {
            solver_check(cusolverDnDgetrs(solver, CUBLAS_OP_T, m, 1, v.matrix,
                                          m, pivots, v.lambda, m, v.info + 2));
            response<<<n, threads, 0, stream>>>(v, atm);
        }
        validate<<<blocks, threads, 0, stream>>>(v, forces);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, bytes, v.energies, v.out,
                                              n, stream));
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

D4::D4(double s6, double s8, double a1, double a2, double ga, double gc,
       double wf, double charge, double s9)
    : s6(s6), s8(s8), a1(a1), a2(a2), ga(ga), gc(gc), wf(wf), charge(charge),
      s9(s9) {}
D4::~D4() = default;

cpu::scf::D4Result D4::evaluate(const cpu::Frame& frame, bool forces) const {
    if (!frame.nlocal())
        return {};
    if (frame.nlocal() > 46339)
        throw std::length_error("D4 EEQ matrix exceeds int indexing");
    int n = static_cast<int>(frame.nlocal()), device;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    auto z = frame.span(kAtom_atomic_number);
    bool atm = fabs(s9) >= 1e-30;
    if (!workspace_ || workspace_->device != device || workspace_->v.n != n
        || workspace_->ga != ga || workspace_->gc != gc
        || (workspace_->v.neutral != nullptr) != atm
        || !std::equal(workspace_->numbers.begin(), workspace_->numbers.end(),
                       z.data())) {
        auto next = std::make_unique<Workspace>();
        next->setup(*this, z.data(), n, device, atm);
        workspace_ = std::move(next);
    }
    auto& w = *workspace_;
    // The box holds no lattice sum here, so the molecule must be whole.
    cpu::Frame whole(frame);
    const cpu::internal::OpenPositions open(
        whole, cpu::internal::OpenPositions::From::images);
    auto x = whole.span(kAtom_x), y = whole.span(kAtom_y),
         posz = whole.span(kAtom_z);
    for (int i = 0; i < n; ++i) {
        w.host[i] = x[i] * units::kAngstromInBohr;
        w.host[n + i] = y[i] * units::kAngstromInBohr;
        w.host[2 * n + i] = posz[i] * units::kAngstromInBohr;
    }
    w.launch({s6, s8, a1, a2, ga, wf, charge, atm ? s9 : 0}, forces);
    double* output = w.host + 3 * n;
    int count = forces ? 3 * n + 1 : 1;
    ATV_CUDA_CHECK(cudaMemcpyAsync(output, w.v.out, count * sizeof(double),
                                   cudaMemcpyDeviceToHost, w.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(w.stream));
    if (!std::isfinite(output[0]))
        throw std::runtime_error("D4: invalid EEQ solve or dispersion result");
    cpu::scf::D4Result result;
    result.energy = output[0];
    if (forces) {
        result.forces.resize(n);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k)
                result.forces[i][k] = output[1 + k * n + i];
    }
    return result;
}

double D4::calc_energy(const cpu::Frame& frame) const {
    return evaluate(frame, false).energy;
}
std::vector<std::array<double, 3>>
D4::calc_forces(const cpu::Frame& frame) const {
    return evaluate(frame, true).forces;
}
} // namespace ATV::cuda::scf
