// Molecular two-body XDM. See the molecular-xdm regression notes.
#include "atomiverse/core/dispersion/internal/xdm.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/xdm.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/xdm.cuh"
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <limits>
#include <memory>
#include <numbers>

namespace ATV::cuda::scf
{
namespace
{
namespace math = ATV::dispersion::internal;
namespace leb = cpu::scf::lebedev;
using Input = cpu::scf::internal::XDMInput;
using Atom = XDM::Atom;
constexpr int angular = std::size(leb::grid_194);
constexpr int lanes = 128, batch = 8192, width = 16;

struct Center
{
    double3 pos;
    double scale, alpha, volume;
    size_t offset, count;
    int start, nr;
};
struct Cubic
{
    double a, b, c, d;
};
struct Basis
{
    const double *alpha, *coeff;
    const int *center, *cart;
    double* max_c;
};
struct Grid
{
    double *x, *y, *z, *weight, *hole, *distance, *neutral, *product;
};
struct Status
{
    double energy, trace;
    int invalid;
};

using Node = cpu::scf::internal::XDMQuadrature::RadialNode;
__global__ void radial(const Center* centers, Node* nodes)
{
    int i = blockIdx.x;
    int j = threadIdx.x;
    auto a = centers[i];
    if (j >= a.nr)
        return;
    double q = static_cast<double>(j + 1) / (a.nr + 1);
    double r = a.scale * q / (1 - q);
    nodes[a.start + j] = {i, r, 4 * std::numbers::pi * r * r * a.scale / ((a.nr + 1) * (1 - q) * (1 - q))};
}

__global__ void separations(int n, const Center* centers, double* inverse, Status* status)
{
    int i = blockIdx.y;
    int j = blockIdx.x * lanes + threadIdx.x;
    if (j >= n || i == j)
        return;
    auto a = centers[i].pos;
    auto b = centers[j].pos;
    double x = a.x - b.x;
    double y = a.y - b.y;
    double z = a.z - b.z;
    double r = sqrt(x * x + y * y + z * z);
    if (!isfinite(r) || r <= 1e-5)
    {
        atomicOr(&status->invalid, 2);
        r = 1;
    }
    inverse[static_cast<size_t>(i) * n + j] = 1 / r;
}

__global__ void gather(double* maxima, const double* raw, const int* columns, int k, int no, double* coeff,
                       Status* status)
{
    using Max = cub::BlockReduce<double, lanes>;
    __shared__ Max::TempStorage temp;
    int i = blockIdx.x;
    double m = 0;
    for (int j = threadIdx.x; j < no; j += lanes)
    {
        double c = raw[static_cast<size_t>(columns[j]) * k + i];
        if (!isfinite(c))
        {
            atomicOr(&status->invalid, 4);
            c = 0;
        }
        coeff[static_cast<size_t>(i) * no + j] = c;
        m = fmax(m, fabs(c));
    }
    m = Max(temp).Reduce(m, ::cuda::maximum<>{});
    if (!threadIdx.x)
        maxima[i] = m;
}

__global__ void validate(int k, const double* p, const double* ps, const double* psp, Status* status)
{
    int i = blockIdx.y;
    int j = blockIdx.x * lanes + threadIdx.x;
    if (j >= k)
        return;
    size_t t = static_cast<size_t>(i) * k + j;
    if (!(fabs(psp[t] - p[t]) <= 1e-8))
        atomicOr(&status->invalid, 1);
    if (i == j)
        atomicAdd(&status->trace, ps[t]);
}

__global__ void grid_points(Grid g, int first, int count, const Center* centers, const Node* nodes,
                            const leb::Point* directions, const Cubic* spline)
{
    int p = blockIdx.x * lanes + threadIdx.x;
    int i = blockIdx.y;
    int index = first + (p < count ? p : 0);
    auto node = nodes[index / angular];
    auto dir = directions[index % angular];
    auto origin = centers[node.center].pos;
    double x = origin.x + node.r * dir.x;
    double y = origin.y + node.r * dir.y;
    double z = origin.z + node.r * dir.z;
    if (!i)
    {
        g.x[p] = x;
        g.y[p] = y;
        g.z[p] = z;
    }
    const auto a = centers[i];
    const double dx = x - a.pos.x;
    const double dy = y - a.pos.y;
    const double dz = z - a.pos.z;
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    g.distance[i * batch + p] = r;

    const double q = isfinite(r) ? r / (r + a.scale) : 0;
    const auto k = static_cast<size_t>(q * a.count);
    const size_t j = k < a.count ? k : a.count - 1;
    const auto c = spline[a.offset + j];
    const double u = q - static_cast<double>(j) / a.count;
    const double density = r == 0 ? 0 : fabs(c.a + u * (c.b + u * (c.c + u * c.d))) / (r * r);
    g.neutral[i * batch + p] = density;
}

// Four groups of eight adjacent points per warp. Each group takes
// every fourth partner, then exchanges products for the same point.
constexpr int partners = 4;
__global__ void partition(Grid g, int n, const double* inverse)
{
    constexpr int span = 32 / partners;
    int p = (blockIdx.x * lanes + threadIdx.x) / 32 * span + threadIdx.x % span;
    int i = blockIdx.y;
    int group = threadIdx.x % 32 / span;
    double r = g.distance[i * batch + p];
    double product = 1;
    for (int k = group; k < n && product != 0; k += partners)
    {
        if (i == k)
            continue;
        double u = (r - g.distance[k * batch + p]) * inverse[static_cast<size_t>(i) * n + k];
        for (int l = 0; l < 4; ++l)
            u *= 1.5 - 0.5 * u * u;
        product *= 0.5 * (1 - u);
    }
    for (int offset = span; offset < 32; offset *= 2)
        product *= warp::shuffle_xor(product, offset);
    if (!group)
        g.product[i * batch + p] = product;
}

constexpr int rows = 8;
__device__ double column_sum(double value)
{
    __shared__ double buf[rows][32];
    int x = threadIdx.x;
    int y = threadIdx.y;
    buf[y][x] = value;
    __syncthreads();
    for (int stride = rows / 2; stride; stride /= 2)
    {
        if (y < stride)
            buf[y][x] += buf[y + stride][x];
        __syncthreads();
    }
    double result = buf[0][x];
    __syncthreads();
    return result;
}

__global__ void weights(Grid g, int first, int count, int n, const Node* nodes, const leb::Point* directions)
{
    int p = blockIdx.x * 32 + threadIdx.x;
    double total = 0;
    double sum = 0;
    for (int i = threadIdx.y; i < n; i += rows)
    {
        int j = i * batch + p;
        total += g.neutral[j];
        sum += g.distance[j] == 0 ? INFINITY : g.product[j];
    }
    total = column_sum(total);
    sum = column_sum(sum);
    if (!threadIdx.y)
    {
        auto node = nodes[(first + (p < count ? p : 0)) / angular];
        g.weight[p] = p >= count ? 0
                                 : 2 * node.weight * directions[(first + p) % angular].w *
                                       g.product[node.center * batch + p] / sum / fmax(total, 1e-40);
    }
}

// The five panels of each AO are stacked along the contiguous GEMM dimension.
// Screen each primitive before taking the trace.
__global__ void gaussian(Grid g, const Center* centers, Basis basis, int pitch, double* ao)
{
    const int p = blockIdx.x * lanes + threadIdx.x;
    const int i = blockIdx.y;
    const int cart = basis.cart[i];
    const auto a = centers[basis.center[i]].pos;
    const double max_c = basis.max_c[i];
    const double d[] = {g.x[p] - a.x, g.y[p] - a.y, g.z[p] - a.z};
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const double poly = cart < 0 ? 1 : d[cart];
    double v[5] = {};
    for (int j = 0; j < 3; ++j)
    {
        const double alpha = basis.alpha[3 * i + j];
        const double u = 2 * alpha;
        const double f = basis.coeff[3 * i + j] * exp(-alpha * r2);
        if (fabs(poly * f) * max_c > 1e-15)
            v[0] += poly * f;
        for (int k = 0; k < 3; ++k)
        {
            const double dp = k == cart ? 1 : 0;
            const double b = u * d[k];
            const double grad = (dp - b * poly) * f;
            const double lap = ((b * b - u) * poly - 2 * b * dp) * f;
            if (fabs(grad) * max_c > 1e-15)
                v[k + 1] += grad;
            if (fabs(lap) * max_c > 1e-15)
                v[4] += lap;
        }
    }
    for (int k = 0; k < 5; ++k)
        ao[(static_cast<size_t>(blockIdx.y) * 5 + k) * pitch + p] = v[k];
}

__global__ void density(Grid g, const double* mo, int pitch, int no, Status* status)
{
    const int p = blockIdx.x * 32 + threadIdx.x;
    double rho = 0;
    double lap = 0;
    double dx = 0;
    double dy = 0;
    double dz = 0;
    for (int j = threadIdx.y; j < no; j += rows)
    {
        const auto* v = mo + static_cast<size_t>(j) * 5 * pitch + p;
        rho += v[0] * v[0];
        dx += v[0] * v[pitch];
        dy += v[0] * v[2 * pitch];
        dz += v[0] * v[3 * pitch];
        lap += v[0] * v[4 * pitch];
    }
    rho = column_sum(rho);
    lap = column_sum(lap);
    dx = column_sum(dx);
    dy = column_sum(dy);
    dz = column_sum(dz);
    if (threadIdx.y)
        return;
    const double b = rho == 0 ? 0 : math::hole(rho, (lap + (dx * dx + dy * dy + dz * dz) / rho) / 3);
    if (!isfinite(b))
        atomicOr(&status->invalid, 1);
    g.hole[p] = b;
    g.weight[p] *= rho;
}

struct Add
{
    __device__ Atom operator()(Atom a, Atom b) const
    {
        return {a.m1 + b.m1, a.m2 + b.m2, a.m3 + b.m3, a.volume + b.volume, 0, a.population + b.population};
    }
};
using Reduce = cub::BlockReduce<Atom, lanes>;
__global__ void integrate(Grid g, Atom* partial)
{
    __shared__ Reduce::TempStorage storage;
    const int p = blockIdx.x * lanes + threadIdx.x;
    const int i = blockIdx.y * batch + p;
    Atom a{};
    math::accumulate(a, g.weight[p] * g.neutral[i], g.distance[i], g.hole[p]);
    a = Reduce(storage).Reduce(a, Add{});
    if (threadIdx.x == 0)
    {
        auto& out = partial[blockIdx.y * lanes + blockIdx.x];
        out = Add{}(out, a);
    }
}

__global__ void polarize(const Center* centers, const Atom* partial, Atom* atoms, Status* status)
{
    __shared__ Reduce::TempStorage storage;
    const int i = blockIdx.x;
    auto a = Reduce(storage).Reduce(partial[i * lanes + threadIdx.x], Add{});
    if (threadIdx.x == 0)
    {
        a.alpha = a.volume * centers[i].alpha / centers[i].volume;
        if (!(a.m1 > 0 && a.m2 > 0 && a.m3 > 0 && a.alpha > 0) ||
            !isfinite(a.m1 + a.m2 + a.m3 + a.alpha + a.population))
        {
            atomicOr(&status->invalid, 1);
            // Keep the pair denominators positive until retrieval rejects the run.
            a = {1, 1, 1, 1, 1, 1};
        }
        atoms[i] = a;
    }
}

__device__ void add_force(double3& a, double3 b, double sign)
{
    a.x += sign * b.x;
    a.y += sign * b.y;
    a.z += sign * b.z;
}

// One triangular tile owns each pair. Combine tile totals on device.
__global__ void pairs(int n, const Center* centers, const Atom* atoms, const double* sep, double a1, double a2,
                      double3* forces, Status* status)
{
    if (blockIdx.y > blockIdx.x)
        return;
    constexpr int size = width * width;
    using Sum = cub::BlockReduce<double, size>;
    __shared__ Sum::TempStorage storage;
    __shared__ double3 f[size];
    const int t = threadIdx.x;
    const int i = blockIdx.x * width + t / width;
    const int j = blockIdx.y * width + t % width;
    double e = 0;
    f[t] = {};
    if (i < n && j < i)
    {
        const auto c = math::xdm_pair<XDM::Pair>(atoms[i], atoms[j], a1, a2);
        const double r = 1 / sep[static_cast<size_t>(i) * n + j];
        const auto [energy, force] = math::damped_pair(c, r * r);
        e = energy;
        const auto a = centers[i].pos;
        const auto b = centers[j].pos;
        f[t] = {force * (b.x - a.x), force * (b.y - a.y), force * (b.z - a.z)};
    }
    __syncthreads();
    e = Sum(storage).Sum(e);
    if (!t)
        atomicAdd(&status->energy, e);
    if (t < width)
    {
        double3 row{};
        double3 col{};
        for (int k = 0; k < width; ++k)
        {
            add_force(row, f[t * width + k], 1);
            add_force(col, f[k * width + t], -1);
        }
        int a = blockIdx.x * width + t;
        int b = blockIdx.y * width + t;
        auto scatter = [&](int index, double3 v) {
            if (index < n)
            {
                atomicAdd(&forces[index].x, v.x);
                atomicAdd(&forces[index].y, v.y);
                atomicAdd(&forces[index].z, v.z);
                if (!isfinite(v.x + v.y + v.z))
                    atomicOr(&status->invalid, 1);
            }
        };
        scatter(a, row);
        scatter(b, col);
    }
}

struct Workspace
{
    cudaStream_t stream{};
    cublasHandle_t blas{};
    void* output{};
    std::vector<std::unique_ptr<void, decltype(&cudaFree)>> buffers;
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
        if (output)
            cudaFreeHost(output);
    }
    template <class T>
    T* alloc(size_t count)
    {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
        std::unique_ptr<void, decltype(&cudaFree)> owner(ptr, cudaFree);
        buffers.push_back(std::move(owner));
        return ptr;
    }
    template <class T>
    T* upload(std::span<const T> v)
    {
        auto p = alloc<T>(v.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, v.data(), v.size_bytes(), cudaMemcpyHostToDevice, stream));
        return p;
    }
};
} // namespace

XDM::XDM(cpu::scf::BasisSet basis, double a1, double a2, std::vector<Reference> references)
    : basis_(basis), a1_(a1), a2_(a2), references_(std::move(references))
{
    cpu::scf::internal::validate_xdm(basis_, a1_, a2_, references_);
}
XDM::Pair XDM::pair(std::size_t i, std::size_t j) const
{
    return math::xdm_pair<Pair>(atoms_.at(i), atoms_.at(j), a1_, a2_);
}

double XDM::calc_energy(const cpu::Frame& frame, const cpu::scf::SlaterDeterminant& det)
{
    // The same image of each atom as in the HF run that made the determinant.
    cpu::Frame whole(frame);
    const cpu::internal::OpenPositions open(whole);
    const Input in(whole, det, basis_, references_);
    const int n = frame.nlocal();
    const int nao = in.shells.n_basis;
    const int no = in.no;
    if (nao > 65535)
        throw std::length_error("XDM AO count exceeds CUDA grid height");
    std::vector<Center> centers;
    std::vector<Cubic> spline;
    std::vector<size_t> offsets;
    for (const auto& ref : references_)
    {
        offsets.push_back(spline.size());
        for (auto c : ref.spline)
            spline.push_back({c[0], c[1], c[2], c[3]});
    }
    int radial_count = 0;
    for (int i = 0; i < n; ++i)
    {
        const auto* p = in.mol.atoms[i].pos;
        const auto* ref = in.refs[i];
        centers.push_back({{p[0], p[1], p[2]},
                           ref->z == 1 ? 1. : 0.5,
                           ref->alpha,
                           ref->volume,
                           offsets[ref - references_.data()],
                           ref->spline.size(),
                           radial_count,
                           ref->z == 1 ? 40 : 60});
        radial_count += centers.back().nr;
    }
    // ShellList carries primitive normalization already. Both sides of
    // the overlap and the derivative panels use those exact coefficients.
    std::vector<double> alpha(3 * nao);
    std::vector<double> contraction(3 * nao);
    std::vector<double> pos(3 * nao);
    std::vector<int> l(nao);
    std::vector<int> cart(nao);
    std::vector<int> index(nao);
    std::vector<int> offset(nao + 1);
    for (int i = 0; i < nao; ++i)
    {
        const auto& s = in.shells.shells[i];
        if (s.n_prim != 3)
            throw std::logic_error("XDM expected STO-3G contraction");
        std::copy_n(s.alpha, 3, alpha.data() + 3 * i);
        std::copy_n(s.coeff, 3, contraction.data() + 3 * i);
        std::copy_n(in.mol.atoms[in.shells.atom_of[i]].pos, 3, pos.data() + 3 * i);
        l[i] = s.l;
        cart[i] = s.l ? s.cart : -1;
        index[i] = i;
        offset[i + 1] = 3 * (i + 1);
    }

    Workspace w;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
    auto* const stream = w.stream;
    check_blas(cublasCreate(&w.blas));
    check_blas(cublasSetStream(w.blas, stream));
    constexpr size_t bytes = 32 << 20;
    check_blas(cublasSetWorkspace(w.blas, w.alloc<char>(bytes), bytes));
    Grid g{w.alloc<double>(batch), w.alloc<double>(batch),     w.alloc<double>(batch),     w.alloc<double>(batch),
           w.alloc<double>(batch), w.alloc<double>(batch * n), w.alloc<double>(batch * n), w.alloc<double>(batch * n)};
    auto* ao = w.alloc<double>(static_cast<size_t>(batch) * 5 * nao);
    auto* mo = w.alloc<double>(static_cast<size_t>(batch) * 5 * no);
    const int tiles = (n + width - 1) / width;
    auto* partial = w.alloc<Atom>(lanes * n);
    const size_t result_size = sizeof(Status) + n * (sizeof(Atom) + sizeof(double3));
    ATV_CUDA_CHECK(cudaMallocHost(&w.output, result_size));
    auto* result = w.alloc<char>(result_size);
    auto* status = reinterpret_cast<Status*>(result);
    auto* atoms = reinterpret_cast<Atom*>(status + 1);
    auto* forces = reinterpret_cast<double3*>(atoms + n);
    auto* a = w.upload<Center>(centers);
    Basis s{w.upload<double>(alpha), w.upload<double>(contraction), w.upload<int>(in.shells.atom_of),
            w.upload<int>(cart), w.alloc<double>(nao)};
    auto* xyz = w.upload<double>(pos);
    auto* angular_momentum = w.upload<int>(l);
    auto* identity = w.upload<int>(index);
    auto* starts = w.upload<int>(offset);
    auto* cubics = w.upload<Cubic>(spline);
    auto* nodes = w.alloc<Node>(radial_count);
    auto* dirs = w.upload<leb::Point>(leb::grid_194);
    auto* sep = w.alloc<double>(static_cast<size_t>(n) * n);
    auto* coeff = w.alloc<double>(static_cast<size_t>(nao) * no);
    ATV_CUDA_CHECK(cudaMemsetAsync(partial, 0, sizeof(Atom) * lanes * n, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(result, 0, result_size, stream));

    const double one = 1;
    const double zero = 0;
    const auto& c = det.coefficients(cpu::scf::SlaterDeterminant::Spin::alpha);
    auto* raw = w.upload<double>({c.data(), c.size()});
    auto* columns = w.upload<int>(in.columns);
    const size_t square = static_cast<size_t>(nao) * nao;
    auto* metric = w.alloc<double>(square);
    auto* p = w.alloc<double>(square);
    auto* ps = w.alloc<double>(square);
    const dim3 matrix((nao + lanes - 1) / lanes, nao);
    radial<<<n, 64, 0, stream>>>(a, nodes);
    separations<<<dim3((n + lanes - 1) / lanes, n), lanes, 0, stream>>>(n, a, sep, status);
    gather<<<nao, lanes, 0, stream>>>(s.max_c, raw, columns, nao, no, coeff, status);
    // The shared FP64 launcher uses a signed linear index. Split wide
    // matrices by columns so rounding the grid up cannot overflow.
    const int columns_per_launch = (std::numeric_limits<int>::max() - lanes) / nao;
    for (int j = 0; j < nao; j += columns_per_launch)
    {
        launch_overlap_minao_sp(metric + static_cast<size_t>(j) * nao, s.alpha, s.coeff, xyz, angular_momentum,
                                identity, s.cart, nao, 3, s.alpha, s.coeff, starts, angular_momentum, identity,
                                identity + j, s.cart + j, std::min(nao - j, columns_per_launch), xyz, stream);
    }
    // SlaterDeterminant::validate for integer occupations. Reuse S for PSP.
    check_blas(cublasDgemm(w.blas, CUBLAS_OP_T, CUBLAS_OP_N, nao, nao, no, &one, coeff, no, coeff, no, &zero, p, nao));
    check_blas(cublasDgemm(w.blas, CUBLAS_OP_N, CUBLAS_OP_N, nao, nao, nao, &one, p, nao, metric, nao, &zero, ps, nao));
    check_blas(cublasDgemm(w.blas, CUBLAS_OP_N, CUBLAS_OP_N, nao, nao, nao, &one, ps, nao, p, nao, &zero, metric, nao));
    validate<<<matrix, lanes, 0, stream>>>(nao, p, ps, metric, status);
    const int points = radial_count * angular;
    for (int first = 0; first < points; first += batch)
    {
        const int count = std::min(batch, points - first);
        const int blocks = (count + lanes - 1) / lanes;
        const int pitch = blocks * lanes;
        const dim3 slab(blocks, n);
        grid_points<<<slab, lanes, 0, stream>>>(g, first, count, a, nodes, dirs, cubics);
        partition<<<dim3(blocks * partners, n), lanes, 0, stream>>>(g, n, sep);
        weights<<<pitch / 32, dim3(32, rows), 0, stream>>>(g, first, count, n, nodes, dirs);
        gaussian<<<dim3(blocks, nao), lanes, 0, stream>>>(g, a, s, pitch, ao);
        check_blas(cublasDgemm(w.blas, CUBLAS_OP_N, CUBLAS_OP_T, 5 * pitch, no, nao, &one, ao, 5 * pitch, coeff, no,
                               &zero, mo, 5 * pitch));
        density<<<pitch / 32, dim3(32, rows), 0, stream>>>(g, mo, pitch, no, status);
        integrate<<<dim3(blocks, n), lanes, 0, stream>>>(g, partial);
    }
    polarize<<<n, lanes, 0, stream>>>(a, partial, atoms, status);
    pairs<<<dim3(tiles, tiles), width * width, 0, stream>>>(n, a, atoms, sep, a1_, a2_, forces, status);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(w.output, result, result_size, cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto* h = static_cast<const Status*>(w.output);
    if (h->invalid & 2)
        throw std::invalid_argument("XDM invalid interatomic distance");
    if (h->invalid & 4)
        throw std::invalid_argument("XDM nonfinite occupied coefficient");
    if (!(std::abs(h->trace - no) <= 1e-8))
        throw std::runtime_error("XDM determinant trace mismatch");
    if (h->invalid || !std::isfinite(h->energy))
        throw std::runtime_error("XDM invalid density, integrated atom, hole root or pair result");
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
