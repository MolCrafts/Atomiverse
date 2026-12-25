#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <numeric>

namespace ATV::cuda::pw::internal {
namespace {
constexpr int block = 128;
using Offset = long long;
using Sum = cub::BlockReduce<double, block>;
struct Mesh {
    int n, nr, np;
    double dv, reduced, tolerance, cell[9];
    Offset *rows, *columns, *order;
    int *grid, *atom, *a, *b;
    double *q, *weight, *direct, *response, *dx[3], *offset[3], *c6,
        *free_volume, *radius0;
    double *density, *u, *values, *volume, *ratio, *radius, *adjoint, *pair,
        *site, *energy, *delta;
    int *shell, *failed;
};
__device__ double sum(double x) {
    __shared__ typename Sum::TempStorage temp;
    double total = Sum(temp).Sum(x);
    __syncthreads();
    return total;
}
__global__ void contributions(Mesh m) {
    for (Offset i = Offset(blockIdx.x) * block + threadIdx.x; i < m.rows[m.n];
         i += Offset(gridDim.x) * block)
        m.values[i] = m.weight[i] * m.density[m.grid[i]];
}
__global__ void scale(Mesh m) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i >= m.n)
        return;
    double v = m.volume[i] * m.reduced;
    if (!(v > 0) || !isfinite(v))
        atomicExch(m.failed, 1);
    m.volume[i] = v;
    m.ratio[i] = v / m.free_volume[i];
    m.radius[i] = m.radius0[i] * cbrt(m.ratio[i]);
}
#if CUDART_VERSION >= 12040
__global__ void start(Mesh m, cudaGraphConditionalHandle handle) {
    *m.shell = 0;
    *m.energy = 0;
    cudaGraphSetConditional(handle, !*m.failed);
}
// Each face pair excludes edges already covered by earlier axes.
__global__ void images(Mesh m) {
    int p = blockIdx.x, a = m.a[p], b = m.b[p];
    int s = *m.shell;
    Offset width = 2LL * s + 1, count = s ? 24LL * s * s + 2 : 1;
    double radii = m.radius[a] + m.radius[b];
    const ATV::pw::internal::d2::D2Pair scaled{
        m.c6[p] * m.ratio[a] * m.ratio[b], .94 * radii};
    double part[12] = {};
    for (Offset i = threadIdx.x; i < count; i += block) {
        int xyz[3] = {};
        if (s) {
            Offset j = i / 2;
            for (int k = 0; k < 3; ++k) {
                Offset u = width - (k > 0 ? 2 : 0), v = width - (k > 1 ? 2 : 0);
                if (j >= u * v) {
                    j -= u * v;
                    continue;
                }
                xyz[k] = (i & 1) ? s : -s;
                xyz[k == 0 ? 1 : 0] = int(j % u) - s + (k > 0);
                xyz[k == 2 ? 1 : 2] = int(j / u) - s + (k > 1);
                break;
            }
        }
        if (a == b && (xyz[0] ? xyz[0] : xyz[1] ? xyz[1] : xyz[2]) <= 0)
            continue;
        double d[3], r2 = 0;
        for (int k = 0; k < 3; ++k) {
            d[k] = m.offset[k][p];
            for (int l = 0; l < 3; ++l)
                d[k] += m.cell[3 * k + l] * xyz[l];
            r2 += d[k] * d[k];
        }
        const auto t = ATV::pw::internal::d2::pair(scaled, r2);
        part[0] += t.energy;
        part[1] += ATV::pw::internal::ts::volume_derivative(
            t, r2, m.radius[a] / radii, m.volume[a]);
        part[2] += ATV::pw::internal::ts::volume_derivative(
            t, r2, m.radius[b] / radii, m.volume[b]);
        if (a != b) {
            int lane = 6;
            for (int k = 0; k < 3; ++k) {
                double f = -2 * t.derivative * d[k];
                part[3 + k] += f;
                for (int l = k; l < 3; ++l)
                    part[lane++] += f * d[l];
            }
        }
    }
    for (int k = 0; k < 12; ++k) {
        double v = sum(part[k]);
        if (!threadIdx.x) {
            double& out = m.pair[Offset(k) * m.np + p];
            out = (!s || !k ? 0 : out) + v;
        }
    }
}
__global__ void advance(Mesh m, cudaGraphConditionalHandle handle) {
    double e = 0;
    for (Offset p = threadIdx.x; p < m.np; p += block)
        e += m.pair[p];
    e = sum(e);
    if (!threadIdx.x) {
        *m.energy += e;
        int s = *m.shell;
        // 24s²+2 must fit the signed image index including the final stride.
        if (!isfinite(*m.energy) || s >= 619925131)
            *m.failed = 1;
        *m.shell = s + 1;
        cudaGraphSetConditional(handle,
                                !*m.failed && (!s || fabs(e) > m.tolerance));
    }
}
#endif
__global__ void gather_pairs(Mesh m) {
    int i = blockIdx.x;
    double v[10] = {};
    for (int j = threadIdx.x; j < m.n; j += block) {
        int a = max(i, j), b = min(i, j);
        Offset p = Offset(a) * (a + 1) / 2 + b;
        if (i == a)
            v[0] += m.pair[m.np + p];
        if (i == b)
            v[0] += m.pair[2LL * m.np + p];
        for (int k = 0; k < 3; ++k)
            v[1 + k] += (i == a ? 1 : -1) * m.pair[Offset(3 + k) * m.np + p];
        if (i == a)
            for (int k = 0; k < 6; ++k)
                v[4 + k] += m.pair[Offset(6 + k) * m.np + p];
    }
    for (int k = 0; k < 10; ++k) {
        double x = sum(v[k]);
        if (!threadIdx.x) {
            if (!k)
                m.adjoint[i] = x;
            else
                m.site[(k - 1) * m.n + i] = x;
        }
    }
}
__global__ void potential(Mesh m) {
    int g = blockIdx.x * block + threadIdx.x;
    if (g >= m.nr)
        return;
    double u = 0;
    for (Offset j = m.columns[g]; j < m.columns[g + 1]; ++j) {
        auto i = m.order[j];
        u += m.adjoint[m.atom[i]] * m.q[i];
    }
    m.u[g] = u;
}
__global__ void correction_energy(Mesh m) {
    double dot = 0;
    for (Offset i = threadIdx.x; i < m.nr; i += block)
        dot += m.u[i] * m.density[i];
    dot = sum(dot);
    if (!threadIdx.x)
        *m.delta = *m.failed ? NAN : *m.energy - m.dv * dot;
}
__global__ void response(Mesh m, double* force) {
    int a = blockIdx.x;
    double v[9] = {};
    for (Offset i = m.rows[a] + threadIdx.x; i < m.rows[a + 1]; i += block) {
        int g = m.grid[i];
        double r2 = 0;
        for (int k = 0; k < 3; ++k)
            r2 += m.dx[k][i] * m.dx[k][i];
        double r = sqrt(r2);
        double factor = m.dv * m.density[g]
                        * (m.adjoint[a] * m.direct[i] - m.u[g] * m.response[i]);
        int lane = 3;
        for (int k = 0; k < 3; ++k) {
            double f = factor * (r < 1e-12 ? 1 : m.dx[k][i] / r);
            v[k] += f;
            for (int l = k; l < 3; ++l)
                v[lane++] -= f * m.dx[l][i];
        }
    }
    for (int k = 0; k < 9; ++k) {
        double x = sum(v[k]);
        if (!threadIdx.x) {
            m.site[k * m.n + a] += x;
            if (force && k < 3)
                force[3 * a + k] += m.site[k * m.n + a];
        }
    }
}
__global__ void publish_terms(Mesh m, double* force, double* virial) {
    int k = blockIdx.x;
    if (k < 3 && !force)
        return;
    if (k >= 3 && !virial)
        return;
    double x = 0;
    for (int i = threadIdx.x; i < m.n; i += block)
        x += k < 3 ? force[3 * i + k] : m.site[k * m.n + i];
    x = sum(x);
    if (k < 3) {
        __shared__ double drift;
        if (!threadIdx.x)
            drift = x / m.n;
        __syncthreads();
        for (int i = threadIdx.x; i < m.n; i += block)
            force[3 * i + k] -= drift;
    } else if (!threadIdx.x) {
        constexpr int index[] = {0, 1, 2, 4, 5, 8};
        int j = index[k - 3];
        virial[j] += x;
        if (j % 4)
            virial[3 * (j % 3) + j / 3] += x;
    }
}
} // namespace
struct TsDispersion::Storage {
    Mesh m{};
    cudaStream_t stream;
    cufftDoubleComplex* ug;
    double* host{};
    void* scratch{};
    size_t bytes{};
    std::vector<void*> allocations;
    template <class T>
    T* allocate(size_t n) {
        T* ptr{};
        allocations.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)));
        allocations.back() = ptr;
        return ptr;
    }
    template <class T>
    T* upload(const std::vector<T>& v) {
        auto* ptr = allocate<T>(v.size());
        if (!v.empty())
            ATV_CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T),
                                      cudaMemcpyHostToDevice));
        return ptr;
    }
    void reduce() {
        ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(scratch, bytes, m.values,
                                                       m.volume, m.n, m.rows,
                                                       m.rows + 1, stream));
    }
    ~Storage() {
        if (host)
            cudaFreeHost(host);
        for (auto p : allocations)
            cudaFree(p);
    }
};
TsDispersion::~TsDispersion() = default;
TsDispersion::TsDispersion(const cpu::Frame& frame,
                           const cpu::pw::internal::PWSetup& setup,
                           double tolerance, cudaStream_t stream)
    : data_(std::make_unique<Storage>()) {
    const cpu::pw::internal::TsGeometry geo(frame, setup, tolerance);
    auto& d = *data_;
    d.stream = stream;
    auto& m = d.m;
    if (geo.pairs_.size() > INT_MAX)
        throw std::length_error("TS pair grid overflow");
    m.n = geo.points_.size();
    m.np = geo.pairs_.size();
    m.nr = setup.gv0.nx * setup.gv0.ny * setup.gv0.nz;
    m.dv = geo.dv_;
    m.reduced = geo.reduced_dv_;
    m.tolerance = tolerance;
    std::vector<Offset> rows{0}, columns(size_t(m.nr) + 1);
    std::vector<int> grid, atom, a, b;
    std::vector<double> weight, q, direct, response, dx[3], offset[3], c6;
    for (int i = 0; i < m.n; ++i) {
        for (const auto& p : geo.points_[i]) {
            ++columns[p.grid + 1];
            grid.push_back(p.grid);
            atom.push_back(i);
            weight.push_back(p.reduced ? p.q : 0);
            q.push_back(p.q);
            direct.push_back(p.direct);
            response.push_back(p.response);
            for (int k = 0; k < 3; ++k)
                dx[k].push_back(p.delta[k]);
        }
        rows.push_back(grid.size());
    }
    std::partial_sum(columns.begin(), columns.end(), columns.begin());
    auto cursor = columns;
    std::vector<Offset> order(grid.size());
    for (size_t i = 0; i < grid.size(); ++i)
        order[cursor[grid[i]]++] = i;
    for (const auto& p : geo.pairs_) {
        a.push_back(p.a);
        b.push_back(p.b);
        c6.push_back(p.c6);
        for (int k = 0; k < 3; ++k)
            offset[k].push_back(p.offset[k]);
    }
    for (int k = 0; k < 3; ++k) {
        m.dx[k] = d.upload(dx[k]);
        m.offset[k] = d.upload(offset[k]);
        for (int j = 0; j < 3; ++j)
            m.cell[3 * k + j] = geo.cell_(k, j);
    }
    m.rows = d.upload(rows);
    m.columns = d.upload(columns);
    m.order = d.upload(order);
    m.grid = d.upload(grid);
    m.atom = d.upload(atom);
    m.a = d.upload(a);
    m.b = d.upload(b);
    m.weight = d.upload(weight);
    m.q = d.upload(q);
    m.direct = d.upload(direct);
    m.response = d.upload(response);
    m.c6 = d.upload(c6);
    m.free_volume = d.upload(geo.free_);
    m.radius0 = d.upload(geo.radius0_);
    m.energy = d.allocate<double>(1 + 2 * m.n);
    m.volume = m.energy + 1;
    m.ratio = m.volume + m.n;
    m.delta = d.allocate<double>(1);
    m.shell = d.allocate<int>(2);
    m.failed = m.shell + 1;
    m.radius = d.allocate<double>(m.n);
    m.adjoint = d.allocate<double>(m.n);
    m.site = d.allocate<double>(9 * m.n);
    m.pair = d.allocate<double>(12LL * m.np);
    m.values = d.allocate<double>(grid.size());
    m.density = d.allocate<double>(m.nr);
    m.u = d.allocate<double>(m.nr);
    d.ug = d.allocate<cufftDoubleComplex>(setup.gv0.count());
    d.reduce();
    d.scratch = d.allocate<char>(d.bytes);
    ATV_CUDA_CHECK(cudaMallocHost(&d.host, (1 + 2 * m.n) * sizeof(double)));
}
double* TsDispersion::evaluate(double* valence) {
#if CUDART_VERSION >= 12040
    auto& d = *data_;
    auto m = d.m;
    auto stream = d.stream;
    cudaGraph_t graph{};
    cudaStreamCaptureStatus status;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
    cudaGraphConditionalHandle handle;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &handle, graph, 0, cudaGraphCondAssignDefault));
    ATV_CUDA_CHECK(cudaMemcpyAsync(m.density, valence, m.nr * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.failed, 0, sizeof(int), stream));
    contributions<<<(m.nr - 1) / block + 1, block, 0, stream>>>(m);
    d.reduce();
    scale<<<(m.n + block - 1) / block, block, 0, stream>>>(m);
    start<<<1, 1, 0, stream>>>(m, handle);
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr,
                                            &tails, nullptr, &count));
    std::vector<cudaGraphNode_t> deps(tails, tails + count);
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.handle = handle;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    ATV_CUDA_CHECK(
        cudaGraphAddNode(&node, graph, deps.data(), nullptr, count, &params));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
        cudaStreamCaptureModeThreadLocal));
    images<<<m.np, block, 0, stream>>>(m);
    advance<<<1, block, 0, stream>>>(m, handle);
    cudaGraph_t sub{};
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &sub));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, graph, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
    gather_pairs<<<m.n, block, 0, stream>>>(m);
    potential<<<(m.nr - 1) / block + 1, block, 0, stream>>>(m);
    correction_energy<<<1, block, 0, stream>>>(m);
    return m.u;
#else
    throw std::runtime_error("TS requires CUDA 12.4");
#endif
}
cufftDoubleComplex* TsDispersion::potential_g() { return data_->ug; }
const double* TsDispersion::correction() const { return data_->m.delta; }
void TsDispersion::add_derivatives(double* forces, double* virial) {
    auto& d = *data_;
    response<<<d.m.n, block, 0, d.stream>>>(d.m, forces);
    publish_terms<<<9, block, 0, d.stream>>>(d.m, forces, virial);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void TsDispersion::stage() {
    auto& d = *data_;
    ATV_CUDA_CHECK(cudaMemcpyAsync(d.host, d.m.energy,
                                   (1 + 2 * d.m.n) * sizeof(double),
                                   cudaMemcpyDeviceToHost, d.stream));
}
void TsDispersion::publish(cpu::pw::PWResult& result) const {
    auto& d = *data_;
    result.ts_energy_ha = d.host[0];
    result.ts_volumes.assign(d.host + 1, d.host + 1 + d.m.n);
    result.ts_ratios.assign(d.host + 1 + d.m.n, d.host + 1 + 2 * d.m.n);
}
} // namespace ATV::cuda::pw::internal
