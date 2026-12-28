/// @file cuda/dynamics/qeq.cu
/// @brief Paired Jacobi-PCG on the full geometric neighbor CSR.
#include "atomiverse/core/internal/qeq_pcg.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"

#ifndef ATV_GPU_HIP
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/minimum_image.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include <cub/device/device_scan.cuh>
#include <cusolverDn.h>
#include <thrust/device_vector.h>
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV::cuda::md {
namespace {
namespace pcg = ATV::internal::qeq;
using Vec = ::cuda::std::array<double, 2>;
struct Param {
    int type;
    double chi, eta;
};
struct Control {
    Vec initial, rho, alpha, beta;
    bool active[2];
    int failed, iterations[2];
    double u, energy;
};
struct Work {
    int n;
    Vec *x, *r, *p, *hp, *coeff, *partial;
    Control* c;
};

enum class Stage { initial, curvature, residual, check, constraint, objective };

// Two fixed CUB block reductions. Only the first pass needs global scratch,
// one pair per block, so there is no DeviceReduce temporary storage to query.
__device__ void partial(Vec v, Vec* out) {
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    Vec sum = Reduce(temp).Reduce(v, SumComponents<double, 2>{});
    if (threadIdx.x == 0)
        out[blockIdx.x] = sum;
}

__global__ void finish(Work w, int blocks, Stage stage, double total) {
    Control& c = *w.c;
    if ((stage == Stage::curvature || stage == Stage::residual) && !c.active[0]
        && !c.active[1])
        return;
    Vec v{};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
        v = SumComponents<double, 2>{}(v, w.partial[i]);
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    const Vec sum = Reduce(temp).Reduce(v, SumComponents<double, 2>{});
    if (threadIdx.x != 0)
        return;
    if (stage == Stage::constraint) {
        c.u = (sum[0] - total) / sum[1];
        if (!(sum[1] < 0) || !isfinite(sum[1]) || !isfinite(c.u))
            c.failed = 1;
        return;
    }
    if (stage == Stage::objective) {
        c.energy = 0.5 * (sum[0] + c.u * total);
        if (sum[1] != 0 || !isfinite(c.energy))
            c.failed = 1;
        return;
    }
    for (int d = 0; d < 2; ++d) {
        double a = sum[d];
        if (!isfinite(a))
            c.failed = 1;
        switch (stage) {
        case Stage::initial:
            c.iterations[d] = 0;
            c.initial[d] = c.rho[d] = a;
            c.active[d] = a > 0;
            break;
        case Stage::curvature:
            if (c.active[d]) {
                if (!(a > 0))
                    c.failed = 1;
                c.alpha[d] = c.rho[d] / a;
                if (!isfinite(c.alpha[d]))
                    c.failed = 1;
            }
            break;
        case Stage::residual:
            if (c.active[d]) {
                ++c.iterations[d];
                c.beta[d] = a / c.rho[d];
                c.rho[d] = a;
                c.active[d] = a > pcg::residual_tol_sq * c.initial[d];
            }
            break;
        case Stage::check:
            if (c.active[d] && !c.failed)
                c.failed = 2;
            else if (!c.failed && a > pcg::recomputed_tol_sq * c.initial[d])
                c.failed = 1;
            break;
        default:
            break;
        }
    }
}

__global__ void initialize(Work w, const Param* params, int count,
                           const int* types) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec dot{};
    if (i < w.n) {
        int t = 0;
        while (t < count && params[t].type != types[i])
            ++t;
        if (t == count) {
            w.coeff[i] = {NAN, NAN};
            w.x[i] = w.r[i] = w.p[i] = {};
            atomicExch(&w.c->failed, 1);
        } else {
            const Param a = params[t];
            w.coeff[i] = {a.chi, a.eta};
            w.x[i] = {};
            w.r[i] = {-a.chi, -1};
            for (int d = 0; d < 2; ++d) {
                w.p[i][d] = w.r[i][d] / a.eta;
                dot[d] = w.r[i][d] * w.p[i][d];
            }
        }
    }
    partial(dot, w.partial);
}

// Slot order changes at rebuild. All Krylov vectors stay in Frame order.
// Every lane participates in the broadcasts, including padding lanes.
__global__ void multiply(Work w, PairList list, Box geometry, double k,
                         double rc2, bool check) {
    if (!check && !w.c->active[0] && !w.c->active[1])
        return;
    constexpr int width = kNeighborClusterSize;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int ci = slot / width;
    Vec dot{};
    if (ci < list.num_clusters) {
        const int i = list.cl_orig_index[slot];
        const Vec* v = check ? w.x : w.p;
        const Box box = geometry.current();
        const double x = list.cl_x[slot], y = list.cl_y[slot],
                     z = list.cl_z[slot];
        Vec hv{};
        if (i >= 0) {
            if (!isfinite(x) || !isfinite(y) || !isfinite(z))
                atomicExch(&w.c->failed, 1);
            for (int d = 0; d < 2; ++d)
                hv[d] = w.coeff[i][1] * v[i][d];
        }
        for (int e = list.cl_row_ptr[ci]; e < list.cl_row_ptr[ci + 1]; ++e) {
            int s = list.cl_col_idx[e] * width + slot % width;
            int j = list.cl_orig_index[s];
            Vec b = j >= 0 ? v[j] : Vec{};
            const double bx = list.cl_x[s], by = list.cl_y[s],
                         bz = list.cl_z[s];
            for (int lane = 0; lane < width; ++lane) {
                int row = warp::shuffle(j, lane);
                double dx = x - warp::shuffle(bx, lane),
                       dy = y - warp::shuffle(by, lane),
                       dz = z - warp::shuffle(bz, lane);
                Vec q{warp::shuffle(b[0], lane), warp::shuffle(b[1], lane)};
                if (i < 0 || row < 0 || i == row)
                    continue;
                box.min_image(dx, dy, dz);
                double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0) || !isfinite(r2))
                    atomicExch(&w.c->failed, 1);
                else if (r2 <= rc2) {
                    const double h = k / sqrt(r2);
                    for (int d = 0; d < 2; ++d)
                        hv[d] += h * q[d];
                }
            }
        }
        if (i >= 0) {
            w.hp[i] = hv;
            for (int d = 0; d < 2; ++d) {
                const double r = hv[d] + (d == 0 ? w.coeff[i][0] : 1.);
                dot[d] = check ? r * r / w.coeff[i][1] : hv[d] * v[i][d];
            }
        }
    }
    partial(dot, w.partial);
}

__global__ void advance(Work w) {
    if (!w.c->active[0] && !w.c->active[1])
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec dot{};
    if (i < w.n) {
        for (int d = 0; d < 2; ++d) {
            if (!w.c->active[d])
                continue;
            w.x[i][d] += w.c->alpha[d] * w.p[i][d];
            double r = w.r[i][d] - w.c->alpha[d] * w.hp[i][d];
            w.r[i][d] = r;
            dot[d] = r * r / w.coeff[i][1];
        }
    }
    partial(dot, w.partial);
}

__global__ void direction(Work w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n)
        return;
    for (int d = 0; d < 2; ++d)
        if (w.c->active[d])
            w.p[i][d] = w.r[i][d] / w.coeff[i][1] + w.c->beta[d] * w.p[i][d];
}

__global__ void sums(Work w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    partial(i < w.n ? w.x[i] : Vec{}, w.partial);
}

__global__ void objective(Work w, double* solution, bool md) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec value{};
    if (i < w.n && !w.c->failed) {
        double q = w.x[i][0] - w.c->u * w.x[i][1];
        solution[i] = q;
        if (!isfinite(q) || (md && !isfinite(static_cast<force_t>(q))))
            value[1] = 1;
        value[0] = q * w.coeff[i][0];
    }
    partial(value, w.partial);
}

// No Frame row may change until the whole candidate passes both checks.
__global__ void publish(Work w, force_t* charge, const double* solution) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n && !w.c->failed)
        charge[i] = static_cast<force_t>(solution[i]);
}
} // namespace

struct QEq::State {
    std::vector<Param> params;
    Param* types = nullptr;
    Work w{};
    double* solution = nullptr;
    int blocks = 0;
    void allocate(const std::vector<Param>& parameters, size_t cap) {
        ATV_CUDA_CHECK(
            device_malloc(&types, parameters.size() * sizeof(Param)));
        ATV_CUDA_CHECK(cudaMemcpy(types, parameters.data(),
                                  parameters.size() * sizeof(Param),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(device_malloc(&w.c, sizeof(Control)));
        ATV_CUDA_CHECK(cudaMemset(w.c, 0, sizeof(Control)));
        ATV_CUDA_CHECK(device_malloc(&solution, cap * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&w.x, (5 * cap + blocks) * sizeof(Vec)));
        w.r = w.x + cap;
        w.p = w.r + cap;
        w.hp = w.p + cap;
        w.coeff = w.hp + cap;
        w.partial = w.coeff + cap;
    }
    void release() {
        if (types)
            cudaFree(types);
        if (w.x)
            cudaFree(w.x);
        if (w.c)
            cudaFree(w.c);
        if (solution)
            cudaFree(solution);
        types = nullptr;
        solution = nullptr;
        w = {};
    }
    ~State() { release(); }
};

QEq::QEq(double radius, double target)
    : cutoff(radius), qtot(target), state_(std::make_unique<State>()) {
    if (!std::isfinite(target))
        throw std::invalid_argument("QEq: invalid total charge");
    if (!(cutoff > 0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: invalid cutoff");
}
QEq::~QEq() = default;
#ifndef ATV_GPU_HIP
namespace {
constexpr int B = kDefaultBlock;
using Offset = unsigned long long;
struct Geometry {
    const double *x, *y, *z;
    Box box;
    double scale, rc2, k;
    // Orthogonal rotations preserve length. For a skew box use the same
    // size-reduced QR basis as cpu::Box. Each successive R diagonal is
    // at least 1/sqrt(2) times the preceding one. Nearest-plane rounding
    // thus gives radius <= sqrt(7)/2 times R22, and for fixed z the
    // remaining radius <= sqrt(3)/2 times R11. Only adjacent integers
    // can improve either choice. For fixed y,z just round x.
    double q[9]{}, r[9]{};
    __device__ void skew_image(double* a) const {
        double t[3];
        for (int i = 0; i < 3; ++i)
            t[i] = q[i] * a[0] + q[i + 3] * a[1] + q[i + 6] * a[2];
        double best = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        for (int j = -1; j <= 1; ++j) {
            double z = nearbyint(t[2] / r[8]) + j;
            double w = t[2] - r[8] * z;
            double b = t[1] - r[5] * z;
            for (int l = -1; l <= 1; ++l) {
                double y = nearbyint(b / r[4]) + l;
                double v = b - r[4] * y;
                double u = t[0] - r[2] * z - r[1] * y;
                u -= r[0] * nearbyint(u / r[0]);
                double d = u * u + v * v + w * w;
                if (d < best) {
                    best = d;
                    a[0] = u;
                    a[1] = v;
                    a[2] = w;
                }
            }
        }
    }
    template <bool fully_periodic_ortho>
    __device__ double weight(int i, int j, int* failure) const {
        double a[3] = {x[i] - x[j], y[i] - y[j], z[i] - z[j]};
        if (fully_periodic_ortho
            || (box.ortho && box.periodic[0] && box.periodic[1]
                && box.periodic[2]))
            box.min_image(a[0], a[1], a[2]);
        else if (box.ortho) {
            for (int d = 0; d < 3; ++d)
                if (box.periodic[d])
                    a[d] -= box.cell[4 * d] * nearbyint(a[d] / box.cell[4 * d]);
        } else
            skew_image(a);
        for (double& v : a)
            v *= scale;
        double r2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        if (!(r2 > 0) || !isfinite(r2)) {
            atomicExch(failure, 1);
            return 0;
        }
        return r2 <= rc2 ? k / sqrt(r2) : 0;
    }
};

__global__ void wrap_sites(Geometry g, Frame::Atoms atoms, int n, int* failed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double a = g.x[i], b = g.y[i], c = g.z[i];
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        atomicExch(failed, 1);
        a = b = c = 0;
    }
    atoms.x[i] = a - floor(a * g.box.inv_l[0]) * g.box.cell[0];
    atoms.y[i] = b - floor(b * g.box.inv_l[1]) * g.box.cell[4];
    atoms.z[i] = c - floor(c * g.box.inv_l[2]) * g.box.cell[8];
}

struct Edges {
    Offset* row;
    int* col;
    double* weight;
};

// One warp owns one tile row. The second pass repeats the exact cutoff
// predicate and writes a contiguous segment for each ballot.
template <bool fill>
__global__ void compact(Geometry g, PairList list, Work w, Edges edges,
                        int* dense) {
    auto group = warp::subgroup();
    int lane = group.thread_rank();
    int slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int ci = slot / 32;
    if (ci >= list.num_clusters)
        return;
    int i = list.cl_orig_index[slot];
    if (i < 0)
        return;
    Offset cursor = fill ? edges.row[i] : 0;
    double sum = 0;
    for (int e = list.cl_row_ptr[ci]; e < list.cl_row_ptr[ci + 1]; ++e) {
        // The inflated search mask excludes padding and self. Recheck
        // candidates in Frame precision at the physical cutoff.
        unsigned candidates = cluster_mask_jbits(list.cl_mask, e, slot % 32);
        if (!candidates)
            continue;
        int j = list.cl_orig_index[list.cl_col_idx[e] * 32 + lane];
        double h = (candidates & warp::lane_bit(lane))
                       ? g.weight<true>(i, j, &w.c->failed)
                       : 0;
        unsigned mask = group.ballot(h != 0);
        if constexpr (fill) {
            if (h != 0) {
                Offset p = cursor + __popc(mask & ((1u << lane) - 1));
                edges.col[p] = j;
                edges.weight[p] = h;
            }
        } else
            sum += h;
        cursor += __popc(mask);
    }
    if constexpr (!fill) {
        sum = warp::reduce(group, sum, cooperative_groups::plus<double>());
        if (!lane) {
            edges.row[i] = cursor;
            if (sum > .9 * w.coeff[i][1])
                atomicExch(dense, 1);
        }
    }
}

__global__ void product(Work w, Edges edges, bool check) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec dot{};
    if (i < w.n) {
        auto v = check ? w.x : w.p;
        Vec hv{w.coeff[i][1] * v[i][0], w.coeff[i][1] * v[i][1]};
        for (Offset e = edges.row[i]; e < edges.row[i + 1]; ++e) {
            auto b = v[edges.col[e]];
            for (int d = 0; d < 2; ++d)
                hv[d] += edges.weight[e] * b[d];
        }
        w.hp[i] = hv;
        for (int d = 0; d < 2; ++d) {
            double r = hv[d] + (d == 0 ? w.coeff[i][0] : 1.);
            dot[d] = check ? r * r / w.coeff[i][1] : hv[d] * v[i][d];
        }
    }
    partial(dot, w.partial);
}

__global__ void gate(Control* c, cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,
                            !c->failed && (c->active[0] || c->active[1])
                                && max(c->iterations[0], c->iterations[1])
                                       < pcg::max_iterations);
}

__global__ void assemble(Work w, Geometry g, double* matrix, double* rhs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= w.n || j > i)
        return;
    matrix[size_t(j) * w.n + i] =
        i == j ? w.coeff[i][1] : g.weight<false>(i, j, &w.c->failed);
    if (i == j) {
        rhs[i] = -w.coeff[i][0];
        rhs[i + w.n] = -1;
    }
}
__global__ void unpack(Work w, const double* rhs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n)
        w.x[i] = {rhs[i], rhs[i + w.n]};
}

struct IterationGraph {
    cudaStream_t stream{}, side{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~IterationGraph() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (side)
            cudaStreamDestroy(side);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
void solver_check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("QEq: cuSOLVER status "
                                 + std::to_string(status));
}
void direct(Work w, Geometry g) {
    int n = w.n;
    cusolverDnHandle_t handle;
    solver_check(cusolverDnCreate(&handle));
    std::unique_ptr<std::remove_pointer_t<cusolverDnHandle_t>,
                    decltype(&cusolverDnDestroy)>
        owner(handle, cusolverDnDestroy);
    thrust::device_vector<double> matrix(size_t(n) * n), rhs(2 * n);
    thrust::device_vector<int> info(1);
    auto a = matrix.data().get(), b = rhs.data().get();
    int size;
    solver_check(cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, n,
                                             a, n, &size));
    thrust::device_vector<double> scratch(size);
    assemble<<<dim3(grid_size(n, 32), grid_size(n, 8)), dim3(32, 8)>>>(w, g, a,
                                                                       b);
    solver_check(cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, n, a, n,
                                  scratch.data().get(), size,
                                  info.data().get()));
    if (info[0] != 0)
        throw std::runtime_error(
            "QEq: hardness matrix is not positive definite");
    solver_check(cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_LOWER, n, 2, a, n, b,
                                  n, info.data().get()));
    if (info[0] != 0)
        throw std::runtime_error("QEq: Cholesky solve failed");
    unpack<<<grid_size(n), B>>>(w, b);
}

__global__ void combine(const Vec* input, int n, Vec* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    partial(i < n ? input[i] : Vec{}, output);
}
} // namespace
void QEq::run(cpu::Frame& frame, std::string_view style) {
    auto run_units = units::from_style(style);
    units::Conversion length, restore;
    if (units::needs_conversion(frame, style)) {
        auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        auto target = units::PhysicalUnits::from_style(style);
        length = units::Conversion(source.length(), target.length());
        restore = units::Conversion(target.charge(), source.charge());
    }
    double k = units::for_frame(run_units, frame).coulomb_constant();
    if (!(cutoff > 0) || !std::isfinite(cutoff) || !std::isfinite(qtot))
        throw std::invalid_argument("QEq: invalid cutoff or total charge");
    int n = frame.nlocal();
    if (!n) {
        if (qtot != 0)
            throw std::invalid_argument(
                "QEq: nonzero target on an empty frame");
        charges_.clear();
        energy_ = 0;
        iterations_ = {};
        return;
    }
    auto types = frame.span(kAtom_type);
    auto& params = state_->params;
    for (int i = 0; i < n; ++i) {
        const int t = types[i];
        if (std::none_of(params.begin(), params.end(),
                         [&](Param p) { return p.type == t; }))
            throw std::runtime_error(
                "QEq: no set_type parameters for atom type "
                + std::to_string(t));
    }
    State work;
    int blocks = work.blocks = grid_size(n);
    work.w.n = n;
    work.allocate(params, n);
    Work w = work.w;
    thrust::device_vector<int> ids(types.data(), types.data() + n);
    auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
         z = frame.span(kAtom_z);
    thrust::device_vector<double> dx(x.data(), x.data() + n),
        dy(y.data(), y.data() + n), dz(z.data(), z.data() + n);
    Box box{};
    double cell[9];
    for (int i = 0; i < 9; ++i)
        cell[i] = frame.box.cell()(i / 3, i % 3);
    box.assign_cell(cell);
    box.ortho = frame.box.is_orthorhombic();
    bool periodic = box.ortho;
    double span = 0;
    for (int d = 0; d < 3; ++d) {
        box.periodic[d] = frame.box.periodic()[d];
        periodic = periodic && box.periodic[d] && box.length(d) > 0;
        span = std::max(span, box.length(d));
    }
    Geometry geometry{dx.data().get(),
                      dy.data().get(),
                      dz.data().get(),
                      box,
                      length.scale(),
                      cutoff * cutoff,
                      k};
    if (!box.ortho) {
        cpu::internal::MicMatrix q, r;
        cpu::internal::mic_reduce(frame.box.cell(), q, r);
        std::copy(q.begin(), q.end(), geometry.q);
        std::copy(r.begin(), r.end(), geometry.r);
    }
    thrust::device_vector<Vec> scratch(grid_size(blocks));
    auto reduce = [&](Stage stage, cudaStream_t stream = nullptr) {
        Work current = w;
        int count = blocks;
        Vec* output = scratch.data().get();
        while (count > B) {
            combine<<<grid_size(count), B, 0, stream>>>(current.partial, count,
                                                        output);
            std::swap(current.partial, output);
            count = grid_size(count);
        }
        finish<<<1, B, 0, stream>>>(current, count, stage, qtot);
    };
    initialize<<<blocks, B>>>(w, work.types, params.size(), ids.data().get());
    reduce(Stage::initial);
    bool sparse = false;
    if (periodic && n >= 16 && length(span) * (1. - 1e-10) >= 4 * cutoff) {
        // Inflate the geometric search for rounded cluster copies. Only
        // unrounded displacements in Frame units enter the hardness matrix.
        double radius = length.inverse(cutoff)
                        + 32 * std::numeric_limits<pos_t>::epsilon() * span;
        NeighborList list(radius, 0);
        Context ctx{};
        ctx.host_box = box;
        Frame sites{};
        sites.n_atoms_ = sites.n_local_ = sites.capacity_ = n;
        thrust::device_vector<pos_t> xyz(3 * n);
        sites.atoms.x = xyz.data().get();
        sites.atoms.y = sites.atoms.x + n;
        sites.atoms.z = sites.atoms.y + n;
        thrust::device_vector<double> lattice(cell, cell + 9);
        sites.box = lattice.data().get();
        thrust::device_vector<ForceFault> fault(1);
        sites.force_fault = fault.data().get();
        wrap_sites<<<blocks, B>>>(geometry, sites.atoms, n, &w.c->failed);
        list.build({ctx, sites});
        list.rebuild_issue({ctx, sites, 0, 0});
        const auto pairs = *ctx.md.pair_list;
        int tiles = grid_size(pairs.num_clusters * 32, B / 32);
        thrust::device_vector<int> dense(1);
        thrust::device_vector<Offset> offsets(n + 1);
        Edges edges{offsets.data().get(), nullptr, nullptr};
        compact<false>
            <<<tiles, B>>>(geometry, pairs, w, edges, dense.data().get());
        ForceFault verdict = fault[0];
        if (verdict.kinds)
            throw std::runtime_error("QEq: neighbor construction failed");
        if (!dense[0]) {
            sparse = true;
            size_t bytes = 0;
            ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                nullptr, bytes, edges.row, edges.row, n + 1));
            thrust::device_vector<char> temp(bytes);
            ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                temp.data().get(), bytes, edges.row, edges.row, n + 1));
            Offset count = offsets[n];
            thrust::device_vector<int> col(count);
            thrust::device_vector<double> weights(count);
            edges.col = col.data().get();
            edges.weight = weights.data().get();
            compact<true><<<tiles, B>>>(geometry, pairs, w, edges, nullptr);
            IterationGraph graph;
            // Blocking streams preserve ordering with default-stream setup
            // and final projection, without a host wait between phases.
            ATV_CUDA_CHECK(cudaStreamCreate(&graph.stream));
            ATV_CUDA_CHECK(cudaStreamCreate(&graph.side));
            auto stream = graph.stream;
            ATV_CUDA_CHECK(cudaStreamBeginCapture(
                stream, cudaStreamCaptureModeThreadLocal));
            graph_capture::splice_conditional(
                stream, graph.side, cudaGraphCondTypeWhile,
                [&](auto handle) { gate<<<1, 1, 0, stream>>>(w.c, handle); },
                [&](cudaStream_t side, auto handle) {
                    product<<<blocks, B, 0, side>>>(w, edges, false);
                    reduce(Stage::curvature, side);
                    advance<<<blocks, B, 0, side>>>(w);
                    reduce(Stage::residual, side);
                    direction<<<blocks, B, 0, side>>>(w);
                    gate<<<1, 1, 0, side>>>(w.c, handle);
                });
            product<<<blocks, B, 0, stream>>>(w, edges, true);
            reduce(Stage::check, stream);
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
            ATV_CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
            ATV_CUDA_CHECK(cudaGraphLaunch(graph.exec, stream));
        }
    }
    if (!sparse)
        direct(w, geometry);
    sums<<<blocks, B>>>(w);
    reduce(Stage::constraint);
    objective<<<blocks, B>>>(w, work.solution, false);
    reduce(Stage::objective);
    ATV_CUDA_CHECK(cudaGetLastError());
    Control result{};
    ATV_CUDA_CHECK(
        cudaMemcpy(&result, w.c, sizeof(result), cudaMemcpyDeviceToHost));
    if (result.failed == 2)
        throw std::runtime_error("QEq: iteration limit exceeded");
    if (result.failed)
        throw std::runtime_error(
            "QEq: coincident sites, nonfinite result or failed residual check");
    std::vector<double> solution(n);
    ATV_CUDA_CHECK(cudaMemcpy(solution.data(), work.solution,
                              n * sizeof(double), cudaMemcpyDeviceToHost));
    auto charge = frame.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
        charge[i] = restore(solution[i]);
    charges_ = std::move(solution);
    energy_ = result.energy;
    iterations_ = {result.iterations[0], result.iterations[1]};
}
#endif
QEq::QEq(QEq&&) noexcept = default;
QEq& QEq::operator=(QEq&&) noexcept = default;

QEq& QEq::set_type(int type, double chi, double eta) & {
    if (!std::isfinite(chi) || !(eta > 0) || !std::isfinite(eta))
        throw std::invalid_argument(
            "QEq: require finite chi and positive finite eta");
    if (state_->types)
        throw std::logic_error("QEq: register types before building the run");
    auto& params = state_->params;
    auto it = std::find_if(params.begin(), params.end(),
                           [&](Param p) { return p.type == type; });
    if (it == params.end())
        params.push_back({type, chi, eta});
    else
        *it = {type, chi, eta};
    return *this;
}
QEq QEq::set_type(int type, double chi, double eta) && {
    set_type(type, chi, eta);
    return std::move(*this);
}

std::uint64_t QEq::graph_epoch() const {
    return std::bit_cast<std::uint64_t>(cutoff) * 0x9E3779B97F4A7C15ull
           ^ std::bit_cast<std::uint64_t>(qtot);
}

void QEq::build(const BuildContext& ctx) {
    auto& s = *state_;
    auto& md = ctx.runtime.md;
    const int n = ctx.frame.n_atoms();
    if (!(cutoff > 0) || !std::isfinite(cutoff) || !std::isfinite(qtot))
        throw std::invalid_argument("QEq: invalid cutoff or total charge");
    if (n != ctx.frame.n_local() || ctx.frame.n_ghost())
        throw std::runtime_error("QEq: requires the full Frame on one device");
    if (!md.pair_list || md.neighbor_cutoff < cutoff)
        throw std::runtime_error(
            "QEq: set a neighbor list covering the QEq cutoff");
    if (s.params.empty()
        || (n && (!ctx.frame.atoms.type || !ctx.frame.atoms.charge)))
        throw std::runtime_error(
            "QEq: supply Frame types, charges and set_type parameters");
    if (!n)
        return;
    std::vector<int> types(n);
    ATV_CUDA_CHECK(cudaMemcpy(types.data(), ctx.frame.atoms.type,
                              n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int type : types)
        if (std::none_of(s.params.begin(), s.params.end(),
                         [&](Param p) { return p.type == type; }))
            throw std::runtime_error("QEq: missing set_type for type "
                                     + std::to_string(type));
    s.release();
    auto& w = s.w;
    w.n = n;
    const size_t cap = ctx.frame.capacity();
    s.blocks = grid_size(md.pair_list->num_clusters * kNeighborClusterSize);
    s.allocate(s.params, cap);
    md.dynamic_charges = true;
}

void QEq::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    Work w = s.w;
    if (!w.n)
        return;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    if (!(cutoff > 0 && cutoff <= ctx.runtime.md.neighbor_cutoff)
        || !std::isfinite(qtot))
        throw std::invalid_argument(
            "QEq: invalid total charge or uncovered cutoff");
    const auto& list = *ctx.runtime.md.pair_list;
    const double k = ctx.runtime.units.coulomb_constant();
    auto reduce = [&](Stage stage) {
        finish<<<1, kDefaultBlock, 0, stream>>>(w, s.blocks, stage, qtot);
    };
    initialize<<<s.blocks, kDefaultBlock, 0, stream>>>(
        w, s.types, s.params.size(), ctx.frame.atoms.type);
    reduce(Stage::initial);
    // A fixed graph shape. Inactive right-hand sides stay frozen independently.
    for (int iter = 0; iter < pcg::max_iterations; ++iter) {
        multiply<<<s.blocks, kDefaultBlock, 0, stream>>>(
            w, list, ctx.runtime.host_box, k, cutoff * cutoff, false);
        reduce(Stage::curvature);
        advance<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
        reduce(Stage::residual);
        direction<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
    }
    multiply<<<s.blocks, kDefaultBlock, 0, stream>>>(
        w, list, ctx.runtime.host_box, k, cutoff * cutoff, true);
    reduce(Stage::check);
    sums<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
    reduce(Stage::constraint);
    objective<<<s.blocks, kDefaultBlock, 0, stream>>>(w, s.solution, true);
    reduce(Stage::objective);
    publish<<<s.blocks, kDefaultBlock, 0, stream>>>(w, ctx.frame.atoms.charge,
                                                    s.solution);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void QEq::on_retrieve(const BuildContext&) {
    const auto& s = *state_;
    Control result{};
    if (s.w.n) {
        ATV_CUDA_CHECK(
            cudaMemcpy(&result, s.w.c, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.failed) {
            // The driver can retry after restoring the last good input.
            ATV_CUDA_CHECK(cudaMemset(s.w.c, 0, sizeof(Control)));
            if (result.failed == 2)
                throw std::runtime_error("QEq: iteration limit exceeded");
            throw std::runtime_error("QEq: invalid input, nonpositive "
                                     "curvature or failed residual check");
        }
    }
    iterations_ = {result.iterations[0], result.iterations[1]};
    energy_ = result.energy;
    charges_.resize(s.w.n);
    if (s.w.n)
        ATV_CUDA_CHECK(cudaMemcpy(charges_.data(), s.solution,
                                  s.w.n * sizeof(double),
                                  cudaMemcpyDeviceToHost));
}

double QEq::net_charge() const {
    return std::accumulate(charges_.begin(), charges_.end(), 0.);
}
void QEq::destroy(const DestroyContext& ctx) {
    ctx.runtime.md.dynamic_charges = false;
    state_->release();
}
} // namespace ATV::cuda::md
