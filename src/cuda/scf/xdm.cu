// Molecular two-body XDM. See postg meshmod.f90 genmesh and wfnmod.f90
// propts, bhole, evalwfn, edisp and the molecular-xdm regression notes.
#include "atomiverse/core/dispersion/internal/xdm.h"
#include "atomiverse/cpu/scf/internal/xdm.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/xdm.cuh"
#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>
#include <memory>

namespace ATV::cuda::scf {
namespace {
namespace math = ATV::dispersion::internal;
namespace leb = cpu::scf::lebedev;
using Input = cpu::scf::internal::XDMInput;
using Atom = XDM::Atom;
constexpr int angular = std::size(leb::grid_194);
constexpr int lanes = 128, batch = 8192, width = 16;

struct Center {
    double3 pos;
    double scale, alpha, volume;
    size_t offset, count;
};
struct Cubic {
    double a, b, c, d;
};
struct Shell {
    double alpha[3], coeff[3], max_c;
    int center, cart;
};
struct Grid {
    double *x, *y, *z, *weight, *hole, *distance, *neutral;
};
struct Status {
    double energy;
    int invalid;
};

// One lane per point. Cache a slab of atom distances across the
// partition products. A whole block participates even in the last slab.
__global__ void grid_points(Grid g, int first, int count, int n,
                            const Center* centers,
                            const Input::RadialNode* nodes,
                            const leb::Point* directions, const double* sep,
                            const Cubic* spline) {
    __shared__ double tile[width][lanes];
    const int t = threadIdx.x, p = blockIdx.x * lanes + t;
    const int index = first + (p < count ? p : 0);
    const auto node = nodes[index / angular];
    const auto dir = directions[index % angular];
    const auto origin = centers[node.center].pos;
    const double x = origin.x + node.r * dir.x, y = origin.y + node.r * dir.y,
                 z = origin.z + node.r * dir.z;
    g.x[p] = x;
    g.y[p] = y;
    g.z[p] = z;
    double total = 0;
    bool nucleus = false;
    for (int i = 0; i < n; ++i) {
        const auto a = centers[i];
        const double dx = x - a.pos.x, dy = y - a.pos.y, dz = z - a.pos.z;
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        g.distance[i * batch + p] = r;
        nucleus |= r == 0;
        const double q = r / (r + a.scale);
        const size_t k = static_cast<size_t>(q * a.count);
        const size_t j = k < a.count ? k : a.count - 1;
        const auto c = spline[a.offset + j];
        const double u = q - double(j) / a.count;
        const double density =
            r == 0 ? 0 : fabs(c.a + u * (c.b + u * (c.c + u * c.d))) / (r * r);
        g.neutral[i * batch + p] = density;
        total += density;
    }
    double sum = 0, owner = 0;
    for (int start = 0; start < n; start += width) {
        const int length = min(width, n - start);
        for (int j = 0; j < length; ++j)
            tile[j][t] = g.distance[(start + j) * batch + p];
        __syncthreads();
        for (int j = 0; j < length; ++j) {
            const int i = start + j;
            double product = 1;
            for (int k = 0; k < n; ++k) {
                if (i == k)
                    continue;
                const double r = k >= start && k < start + length
                                     ? tile[k - start][t]
                                     : g.distance[k * batch + p];
                double u = (tile[j][t] - r) / sep[size_t(i) * n + k];
                for (int l = 0; l < 4; ++l)
                    u *= 1.5 - 0.5 * u * u;
                product *= 0.5 * (1 - u);
            }
            sum += product;
            if (i == node.center)
                owner = product;
        }
        __syncthreads();
    }
    g.weight[p] = p >= count || nucleus ? 0
                                        : 2 * node.weight * dir.w * owner / sum
                                              / fmax(total, 1e-40);
}

// The five panels of each AO are stacked along the contiguous GEMM
// dimension. As in postg, screen each primitive before taking the trace.
__global__ void gaussian(Grid g, const Center* centers, const Shell* shells,
                         int pitch, double* ao) {
    const int p = blockIdx.x * lanes + threadIdx.x;
    const auto s = shells[blockIdx.y];
    const auto a = centers[s.center].pos;
    const double d[] = {g.x[p] - a.x, g.y[p] - a.y, g.z[p] - a.z};
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const double poly = s.cart < 0 ? 1 : d[s.cart];
    double v[5] = {};
    for (int j = 0; j < 3; ++j) {
        const double u = 2 * s.alpha[j], f = s.coeff[j] * exp(-s.alpha[j] * r2);
        if (fabs(poly * f) * s.max_c > 1e-15)
            v[0] += poly * f;
        for (int k = 0; k < 3; ++k) {
            const double dp = k == s.cart, b = u * d[k];
            const double grad = (dp - b * poly) * f,
                         lap = ((b * b - u) * poly - 2 * b * dp) * f;
            if (fabs(grad) * s.max_c > 1e-15)
                v[k + 1] += grad;
            if (fabs(lap) * s.max_c > 1e-15)
                v[4] += lap;
        }
    }
    for (int k = 0; k < 5; ++k)
        ao[(size_t(blockIdx.y) * 5 + k) * pitch + p] = v[k];
}

__global__ void density(Grid g, const double* mo, int pitch, int no,
                        Status* status) {
    const int p = blockIdx.x * lanes + threadIdx.x;
    double rho = 0, lap = 0, dx = 0, dy = 0, dz = 0;
    for (int j = 0; j < no; ++j) {
        const auto* v = mo + size_t(j) * 5 * pitch + p;
        rho += v[0] * v[0];
        dx += v[0] * v[pitch];
        dy += v[0] * v[2 * pitch];
        dz += v[0] * v[3 * pitch];
        lap += v[0] * v[4 * pitch];
    }
    const double b =
        rho == 0
            ? 0
            : math::hole(rho, (lap + (dx * dx + dy * dy + dz * dz) / rho) / 3);
    if (!isfinite(b))
        atomicExch(&status->invalid, 1);
    g.hole[p] = b;
    g.weight[p] *= rho;
}

struct Add {
    __device__ Atom operator()(Atom a, Atom b) const {
        return {a.m1 + b.m1,         a.m2 + b.m2, a.m3 + b.m3,
                a.volume + b.volume, 0,           a.population + b.population};
    }
};
using Reduce = cub::BlockReduce<Atom, lanes>;
__global__ void integrate(Grid g, Atom* partial) {
    __shared__ Reduce::TempStorage storage;
    const int p = blockIdx.x * lanes + threadIdx.x, i = blockIdx.y * batch + p;
    Atom a{};
    math::accumulate(a, g.weight[p] * g.neutral[i], g.distance[i], g.hole[p]);
    a = Reduce(storage).Reduce(a, Add{});
    if (threadIdx.x == 0) {
        auto& out = partial[blockIdx.y * lanes + blockIdx.x];
        out = Add{}(out, a);
    }
}

__global__ void polarize(const Center* centers, const Atom* partial,
                         Atom* atoms, Status* status) {
    __shared__ Reduce::TempStorage storage;
    const int i = blockIdx.x;
    auto a = Reduce(storage).Reduce(partial[i * lanes + threadIdx.x], Add{});
    if (threadIdx.x == 0) {
        a.alpha = a.volume * centers[i].alpha / centers[i].volume;
        if (!(a.m1 > 0 && a.m2 > 0 && a.m3 > 0 && a.alpha > 0)
            || !isfinite(a.m1 + a.m2 + a.m3 + a.alpha + a.population))
            atomicExch(&status->invalid, 1);
        atoms[i] = a;
    }
}

__device__ void add_force(double3& a, double3 b, double sign) {
    a.x += sign * b.x;
    a.y += sign * b.y;
    a.z += sign * b.z;
}

// One triangular tile owns each pair. Row and column sums scatter to
// distinct slots, so no floating point atomic or pair matrix is needed.
__global__ void pairs(int n, const Center* centers, const Atom* atoms,
                      const double* sep, double a1, double a2, double3* forces,
                      double* energies) {
    if (blockIdx.y > blockIdx.x)
        return;
    constexpr int size = width * width;
    using Sum = cub::BlockReduce<double, size>;
    __shared__ Sum::TempStorage storage;
    __shared__ double3 f[size];
    const int t = threadIdx.x, i = blockIdx.x * width + t / width,
              j = blockIdx.y * width + t % width;
    double e = 0;
    f[t] = {};
    if (i < n && j < i) {
        const auto c = math::xdm_pair<XDM::Pair>(atoms[i], atoms[j], a1, a2);
        const double r = sep[size_t(i) * n + j], r2 = r * r,
                     d2 = c.radius * c.radius;
        const double cn[] = {c.c6, c.c8, c.c10};
        double rn = r2 * r2, dn = d2 * d2, force = 0;
        for (int k = 0; k < 3; ++k) {
            const double denom = rn * r2 + dn * d2;
            e -= cn[k] / denom;
            force += (6 + 2 * k) * cn[k] * rn / (denom * denom);
            rn *= r2;
            dn *= d2;
        }
        const auto a = centers[i].pos, b = centers[j].pos;
        f[t] = {force * (b.x - a.x), force * (b.y - a.y), force * (b.z - a.z)};
    }
    __syncthreads();
    e = Sum(storage).Sum(e);
    if (!t)
        energies[blockIdx.x * (blockIdx.x + 1) / 2 + blockIdx.y] = e;
    if (t < width) {
        double3 row{}, col{};
        for (int k = 0; k < width; ++k) {
            add_force(row, f[t * width + k], 1);
            add_force(col, f[k * width + t], -1);
        }
        const int a = blockIdx.x * width + t, b = blockIdx.y * width + t;
        if (blockIdx.x == blockIdx.y)
            add_force(row, col, 1);
        else if (b < n)
            forces[b * gridDim.x + blockIdx.x] = col;
        if (a < n)
            forces[a * gridDim.x + blockIdx.y] = row;
    }
}

__global__ void finish(int n, int tiles, const double3* partial,
                       const double* energies, double3* forces,
                       Status* status) {
    using Sum = cub::BlockReduce<double, lanes>;
    __shared__ Sum::TempStorage storage;
    const int t = threadIdx.x, i = blockIdx.x * lanes + t;
    if (i < n) {
        double3 f{};
        for (int j = 0; j < tiles; ++j)
            add_force(f, partial[i * tiles + j], 1);
        forces[i] = f;
        if (!isfinite(f.x + f.y + f.z))
            atomicExch(&status->invalid, 1);
    }
    if (blockIdx.x == 0) {
        double e = 0;
        for (int j = t; j < tiles * (tiles + 1) / 2; j += lanes)
            e += energies[j];
        e = Sum(storage).Sum(e);
        if (!t)
            status->energy = e;
    }
}

void check_blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("XDM cuBLAS error " + std::to_string(s));
}

struct Workspace {
    cudaStream_t stream{};
    cublasHandle_t blas{};
    void* output{};
    std::vector<std::unique_ptr<void, decltype(&cudaFree)>> buffers;
    ~Workspace() {
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
        if (output)
            cudaFreeHost(output);
    }
    template <class T>
    T* alloc(size_t count) {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
        std::unique_ptr<void, decltype(&cudaFree)> owner(ptr, cudaFree);
        buffers.push_back(std::move(owner));
        return ptr;
    }
    template <class T>
    T* upload(std::span<const T> v) {
        auto p = alloc<T>(v.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, v.data(), v.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
        return p;
    }
};
} // namespace

XDM::XDM(cpu::scf::BasisSet basis, double a1, double a2,
         std::vector<Reference> refs)
    : basis_(basis), a1_(a1), a2_(a2), references_(std::move(refs)) {
    cpu::scf::internal::validate_xdm(basis_, a1_, a2_, references_);
}
XDM::Pair XDM::pair(std::size_t i, std::size_t j) const {
    return math::xdm_pair<Pair>(atoms_.at(i), atoms_.at(j), a1_, a2_);
}

double XDM::run(const cpu::Frame& frame,
                const cpu::scf::SlaterDeterminant& det) {
    const Input in(frame, det, basis_, references_);
    const int n = frame.nlocal(), nao = in.shells.n_basis, no = in.no;
    if (nao > 65535)
        throw std::length_error("XDM AO count exceeds CUDA grid height");
    std::vector<Center> centers;
    std::vector<Cubic> spline;
    std::vector<size_t> offsets;
    for (const auto& ref : references_) {
        offsets.push_back(spline.size());
        for (auto c : ref.spline)
            spline.push_back({c[0], c[1], c[2], c[3]});
    }
    for (int i = 0; i < n; ++i) {
        const auto* p = in.mol.atoms[i].pos;
        const auto* ref = in.refs[i];
        centers.push_back({{p[0], p[1], p[2]},
                           in.scale[i],
                           ref->alpha,
                           ref->volume,
                           offsets[ref - references_.data()],
                           ref->spline.size()});
    }
    std::vector<Shell> shells(nao);
    for (int i = 0; i < nao; ++i) {
        const auto& s = in.shells.shells[i];
        auto& out = shells[i];
        if (s.n_prim != 3)
            throw std::logic_error("XDM expected STO-3G contraction");
        std::copy_n(s.alpha, 3, out.alpha);
        std::copy_n(s.coeff, 3, out.coeff);
        out.max_c = in.max_c[i];
        out.center = in.shells.atom_of[i];
        out.cart = s.l ? s.cart : -1;
    }

    Workspace w;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
    const auto stream = w.stream;
    check_blas(cublasCreate(&w.blas));
    check_blas(cublasSetStream(w.blas, stream));
    constexpr size_t bytes = 32 << 20;
    check_blas(cublasSetWorkspace(w.blas, w.alloc<char>(bytes), bytes));
    Grid g{w.alloc<double>(batch),    w.alloc<double>(batch),
           w.alloc<double>(batch),    w.alloc<double>(batch),
           w.alloc<double>(batch),    w.alloc<double>(batch * n),
           w.alloc<double>(batch * n)};
    auto ao = w.alloc<double>(size_t(batch) * 5 * nao),
         mo = w.alloc<double>(size_t(batch) * 5 * no);
    const int tiles = (n + width - 1) / width;
    auto partial = w.alloc<Atom>(lanes * n);
    auto force_tiles = w.alloc<double3>(tiles * n);
    auto energies = w.alloc<double>(tiles * (tiles + 1) / 2);
    const size_t result_size =
        sizeof(Status) + n * (sizeof(Atom) + sizeof(double3));
    ATV_CUDA_CHECK(cudaMallocHost(&w.output, result_size));
    auto result = w.alloc<char>(result_size);
    auto status = reinterpret_cast<Status*>(result);
    auto atoms = reinterpret_cast<Atom*>(status + 1);
    auto forces = reinterpret_cast<double3*>(atoms + n);
    auto a = w.upload<Center>(centers);
    auto s = w.upload<Shell>(shells);
    auto cubics = w.upload<Cubic>(spline);
    auto nodes = w.upload<Input::RadialNode>(in.nodes);
    auto dirs = w.upload<leb::Point>(leb::grid_194);
    auto sep = w.upload<double>(in.sep);
    auto coeff = w.upload<double>(in.occupied);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(partial, 0, sizeof(Atom) * lanes * n, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(Status), stream));

    const double one = 1, zero = 0;
    const int points = in.nodes.size() * angular;
    for (int first = 0; first < points; first += batch) {
        const int count = std::min(batch, points - first);
        const int blocks = (count + lanes - 1) / lanes, pitch = blocks * lanes;
        grid_points<<<blocks, lanes, 0, stream>>>(g, first, count, n, a, nodes,
                                                  dirs, sep, cubics);
        gaussian<<<dim3(blocks, nao), lanes, 0, stream>>>(g, a, s, pitch, ao);
        check_blas(cublasDgemm(w.blas, CUBLAS_OP_N, CUBLAS_OP_T, 5 * pitch, no,
                               nao, &one, ao, 5 * pitch, coeff, no, &zero, mo,
                               5 * pitch));
        density<<<blocks, lanes, 0, stream>>>(g, mo, pitch, no, status);
        integrate<<<dim3(blocks, n), lanes, 0, stream>>>(g, partial);
    }
    polarize<<<n, lanes, 0, stream>>>(a, partial, atoms, status);
    pairs<<<dim3(tiles, tiles), width * width, 0, stream>>>(
        n, a, atoms, sep, a1_, a2_, force_tiles, energies);
    finish<<<(n + lanes - 1) / lanes, lanes, 0, stream>>>(
        n, tiles, force_tiles, energies, forces, status);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(w.output, result, result_size,
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto* h = static_cast<const Status*>(w.output);
    if (h->invalid || !std::isfinite(h->energy))
        throw std::runtime_error(
            "XDM invalid integrated atom, hole root or pair result");
    const auto* values = reinterpret_cast<const Atom*>(h + 1);
    const auto* f = reinterpret_cast<const double3*>(values + n);
    std::vector<std::array<double, 3>> out(n);
    for (int i = 0; i < n; ++i)
        out[i] = {f[i].x, f[i].y, f[i].z};
    atoms_.assign(values, values + n);
    forces_ = std::move(out);
    return h->energy;
}
} // namespace ATV::cuda::scf
