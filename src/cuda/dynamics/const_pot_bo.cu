#include "atomiverse/core/internal/electrode_sites.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/const_pot_bo.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <cfloat>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <numeric>
#include <stdexcept>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

namespace ATV::cuda::md {
namespace {
constexpr int B = kDefaultBlock;
using Reduce = cub::BlockReduce<double, B>;
struct Site {
    int group, column;
    double eta, psi, hardness;
};
struct Status {
    int kind, pivot;
    long long step;
};
struct System {
    int n, m, c, images;
    bool global, forces, conq;
    double k;
    double3 field;
    Site* sites;
    std::int64_t* tags;
    int *rows, *mask;
    double3 *pos, *gradient;
    double *matrix, *factor, *response, *schur, *targets, *lambda, *rhs, *q,
        *totals, *target, *residual, *diag;
    int* info;
    Status* status;
    const long long* step;
    long long fallback;
    __device__ void fail(int kind, int pivot) const {
        if (atomicCAS(&status->kind, 0, kind) == 0) {
            status->pivot = pivot;
            status->step = step ? *step : fallback;
        }
    }
};
__device__ double3 position(Frame::Atoms a, int i) {
    return {load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i),
            load_position(a.z, a.z_corr, i)};
}
__global__ void resolve(System s, Frame::Atoms a) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= s.n)
        return;
    auto it = thrust::lower_bound(thrust::seq, s.tags, s.tags + s.m, a.tag[i]);
    bool found = it != s.tags + s.m && *it == a.tag[i];
    s.mask[i] = found;
    if (found) {
        int j = it - s.tags;
        s.rows[j] = i;
        s.pos[j] = position(a, i);
    }
}

// Gaussian Green function and minus its gradient, including the overlap limit.
// Use the same small-r series as cpu::GaussianChargeKernel::dgreens_dr.
__device__ double interaction(System s, const BoxGeometry<double>& box,
                              double3 a, double3 b, double eta, double weight,
                              double3* field, int distinct = -1) {
    constexpr double C = 1.12837916709551257390;
    double value = 0;
    for (int x = -s.images; x <= s.images; ++x)
        for (int y = -s.images; y <= s.images; ++y) {
            double dx = a.x - b.x + x * box.length(0),
                   dy = a.y - b.y + y * box.length(1), dz = a.z - b.z;
            if (!s.images)
                box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 == 0) {
                if (distinct >= 0)
                    s.fail(1, distinct);
                value += weight * C * eta;
                continue;
            }
            // Beyond eta*r = 27 both Gaussian corrections are below FP64
            // precision. Reuse the Coulomb inverse distance for the field.
            const double inv = rsqrt(r2);
            if (eta > 27 * inv) {
                const double potential = weight * inv;
                value += potential;
                if (field) {
                    const double scale = potential * inv * inv;
                    field->x += scale * dx;
                    field->y += scale * dy;
                    field->z += scale * dz;
                }
                continue;
            }
            const double r = sqrt(r2), t = r * eta, u = t * t;
            const double g = erf(t) / r;
            value += weight * g;
            if (field) {
                double scale =
                    t < 0.05
                        ? 2 * C * eta * eta * eta
                              * (1. / 3 - u * (1. / 5 - u * (1. / 14 - u / 54)))
                        : (g - C * eta * exp(-u)) / (r * r);
                field->x += weight * scale * dx;
                field->y += weight * scale * dy;
                field->z += weight * scale * dz;
            }
        }
    return value;
}
__global__ void assemble(System s, Box box) {
    int i = blockIdx.x * blockDim.x + threadIdx.x,
        j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= s.m || j > i)
        return;
    double a = s.sites[i].eta, b = s.sites[j].eta,
           ratio = fmin(a, b) / fmax(a, b);
    double v = interaction(s, box.current().as<double>(), s.pos[j], s.pos[i],
                           fmin(a, b) / sqrt(1 + ratio * ratio), s.k, nullptr,
                           i != j && a == b ? i : -1);
    if (i == j)
        v += s.sites[i].hardness;
    size_t offset = size_t(j) * s.m + i;
    s.factor[offset] = s.matrix[offset] = s.matrix[size_t(i) * s.m + j] = v;
}
__global__ void pivots(System s, int n, const double* L, const double* diagonal,
                       int stride, int kind) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= n)
        return;
    double d = L[size_t(i) * (n + 1)];
    if (*s.info || !isfinite(d) || d <= 0
        || d * d <= n * DBL_EPSILON * diagonal[size_t(i) * stride])
        s.fail(kind, *s.info ? *s.info : i + 1);
}
__global__ void indicators(System s) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < s.m)
        s.response[size_t(blockIdx.y) * s.m + i] =
            s.sites[i].column == int(blockIdx.y);
}
// Scatter each nonzero of D once per RHS. No scan over unrelated groups.
__global__ void project(System s, bool matrix) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= s.m)
        return;
    int col = s.sites[i].column;
    if (col < 0)
        return;
    if (matrix)
        atomicAdd(s.schur + size_t(blockIdx.y) * s.c + col,
                  s.response[size_t(blockIdx.y) * s.m + i]);
    else
        atomicAdd(s.lambda + col, -s.q[i]);
}
__global__ void finish_projection(System s, bool matrix) {
    int col = blockIdx.x * B + threadIdx.x;
    if (col >= s.c)
        return;
    if (matrix)
        s.diag[col] = s.schur[size_t(col) * (s.c + 1)];
    else
        s.lambda[col] += s.global ? *s.target : s.targets[col];
}
using Moments = ::cuda::std::array<double, 5>;
// Each warp handles one electrode and a strip of ions. Adjacent warps reuse a coalesced tile
// of ion positions and charges. Padded warps still load their tile rows.
constexpr int sites_per_tile = 4;
constexpr int lanes = warp::kSubgroupSize;
constexpr int tile_size = sites_per_tile * lanes;
__global__ void electrolyte(System s, Frame::Atoms a, Box box) {
    const int w = threadIdx.x / lanes, lane = threadIdx.x % lanes;
    const int i = blockIdx.y * sites_per_tile + w;
    const auto p = i < s.m ? s.pos[i] : double3{};
    const auto geometry = box.current().as<double>();
    __shared__ double3 coordinates[tile_size];
    __shared__ double charges[tile_size];
    double3 grad{};
    double phi = 0, total = 0;
    for (int base = blockIdx.x * tile_size; base < s.n;
         base += gridDim.x * tile_size) {
        const int j = base + threadIdx.x;
        const double q = j < s.n && !s.mask[j] ? a.charge[j] : 0;
        charges[threadIdx.x] = q;
        if (q != 0)
            coordinates[threadIdx.x] = position(a, j);
        __syncthreads();
        if (i < s.m)
            for (int k = lane; k < tile_size; k += lanes) {
                const double ion = charges[k];
                if (ion == 0)
                    continue;
                if (!i && s.global)
                    total -= ion;
                phi +=
                    interaction(s, geometry, p, coordinates[k], s.sites[i].eta,
                                s.k * ion, s.forces ? &grad : nullptr);
            }
        __syncthreads();
    }
    using Sum = cub::WarpReduce<Moments, lanes>;
    __shared__ Sum::TempStorage tmp[sites_per_tile];
    auto v = Sum(tmp[w]).Reduce(Moments{phi, grad.x, grad.y, grad.z, total},
                                SumComponents<double, 5>{});
    if (!lane && i < s.m) {
        if (!i && s.global)
            atomicAdd(s.target, v[4]);
        if (s.forces) {
            atomicAdd(&s.gradient[i].x, v[1]);
            atomicAdd(&s.gradient[i].y, v[2]);
            atomicAdd(&s.gradient[i].z, v[3]);
        }
        atomicAdd(s.rhs + i, v[0]);
    }
}
__global__ void finish_rhs(System s) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < s.m) {
        const auto p = s.pos[i];
        s.q[i] = s.rhs[i] = s.sites[i].psi - s.rhs[i] + s.field.x * p.x
                            + s.field.y * p.y + s.field.z * p.z;
    }
}
__global__ void validate_charges(System s) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= s.m)
        return;
    const double q = s.q[i];
    const auto g = s.forces ? s.gradient[i] : double3{};
    if (!isfinite(force_t(q))
        || (s.forces
            && (!isfinite(q * g.x) || !isfinite(q * g.y)
                || !isfinite(q * g.z))))
        s.fail(4, i);
}
__global__ void diagnose(System s) {
    int i = blockIdx.x;
    double v = 0;
    for (int j = threadIdx.x; j < s.m; j += B)
        v += s.matrix[size_t(i) * s.m + j] * s.q[j];
    __shared__ Reduce::TempStorage tmp;
    v = Reduce(tmp).Sum(v);
    if (!threadIdx.x) {
        auto site = s.sites[i];
        double error =
            v - s.rhs[i]
            - (s.conq && site.column >= 0 ? s.lambda[site.column] : 0);
        if (!isfinite(error))
            s.fail(4, i);
        else
            atomic_max_nonneg(s.residual, fabs(error));
        double old = atomicAdd(s.totals + site.group, s.q[i]);
        if (!isfinite(old + s.q[i]))
            s.fail(4, i);
    }
}
__global__ void publish(System s, Frame::Atoms a, ForceFault* fault) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= s.m || s.status->kind)
        return;
    int row = s.rows[i];
    double q = s.q[i];
    a.charge[row] = force_t(q);
    if (s.forces) {
        auto g = s.gradient[i];
        add_force(a.fx, row, q * g.x, fault);
        add_force(a.fy, row, q * g.y, fault);
        add_force(a.fz, row, q * g.z, fault);
    }
}
void check(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("ConstPotBO: cuBLAS failure "
                                 + std::to_string(result));
}
void check(cusolverStatus_t result) {
    if (result != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("ConstPotBO: cuSOLVER failure "
                                 + std::to_string(result));
}
} // namespace
struct ConstPotBO::State {
    System s{};
    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    std::vector<void*> buffers;
    std::vector<int> prescribed;
    std::vector<double> potentials;
    int work_size = 0;
    double* work = nullptr;
    ~State() {
        if (blas)
            cublasDestroy(blas);
        if (solver)
            cusolverDnDestroy(solver);
        for (auto ptr : buffers)
            cudaFree(ptr);
    }
    template <class T>
    void reserve(T*& ptr, size_t n, const T* source = nullptr) {
        if (!n)
            return;
        buffers.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&ptr, n * sizeof(T)));
        buffers.back() = ptr;
        if (source)
            ATV_CUDA_CHECK(
                cudaMemcpy(ptr, source, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void solve(int n, int columns, const double* L, double* x) {
        constexpr double one = 1;
        for (auto op : {CUBLAS_OP_N, CUBLAS_OP_T})
            check(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                              op, CUBLAS_DIAG_NON_UNIT, n, columns, &one, L, n,
                              x, n));
    }
    void factor(int n, double* L, const double* diagonal, int stride,
                int kind) {
        check(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, n, L, n, work,
                               work_size, s.info));
        pivots<<<grid_size(n), B, 0, stream>>>(s, n, L, diagonal, stride, kind);
    }
    void rebuild(Box box) {
        dim3 tile(16, 16);
        int blocks = grid_size(s.m, 16);
        assemble<<<dim3(blocks, blocks), tile, 0, stream>>>(s, box);
        factor(s.m, s.factor, s.matrix, s.m + 1, 2);
        if (s.c) {
            indicators<<<dim3(grid_size(s.m), s.c), B, 0, stream>>>(s);
            solve(s.m, s.c, s.factor, s.response);
            ATV_CUDA_CHECK(cudaMemsetAsync(
                s.schur, 0, size_t(s.c) * s.c * sizeof(double), stream));
            project<<<dim3(grid_size(s.m), s.c), B, 0, stream>>>(s, true);
            finish_projection<<<grid_size(s.c), B, 0, stream>>>(s, true);
            factor(s.c, s.schur, s.diag, 1, 3);
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void verify() const {
        Status status{};
        ATV_CUDA_CHECK(cudaMemcpy(&status, s.status, sizeof(status),
                                  cudaMemcpyDeviceToHost));
        if (status.kind) {
            const char* errors[] = {
                "", "coincident identical Gaussian sites", "singular elastance",
                "singular Schur matrix", "nonfinite solution"};
            throw std::runtime_error(std::string("ConstPotBO: ")
                                     + errors[status.kind] + " at pivot/site "
                                     + std::to_string(status.pivot) + " step "
                                     + std::to_string(status.step));
        }
    }
};

ConstPotBO::ConstPotBO(double width) : eta(width) {
    if (!std::isfinite(eta) || eta <= 0)
        throw std::invalid_argument("ConstPotBO: supply finite positive eta");
}
ConstPotBO::~ConstPotBO() = default;
ConstPotBO::ConstPotBO(ConstPotBO&&) noexcept = default;
ConstPotBO& ConstPotBO::add_electrode(int type, double psi) & {
    groups_.push_back({type, psi});
    return *this;
}
ConstPotBO& ConstPotBO::add_electrode(int type, double psi, double width) & {
    if (!std::isfinite(width) || width <= 0)
        throw std::invalid_argument(
            "ConstPotBO: supply finite positive electrode eta");
    groups_.push_back({type, psi, width});
    return *this;
}
ConstPotBO& ConstPotBO::add_electrode_charge(int type, double q) & {
    if (!std::isfinite(q))
        throw std::invalid_argument("ConstPotBO: q_total must be finite [e]");
    groups_.push_back({type, 0, 0, true, q});
    return *this;
}
ConstPotBO ConstPotBO::add_electrode(int type, double psi) && {
    add_electrode(type, psi);
    return std::move(*this);
}
ConstPotBO ConstPotBO::add_electrode(int type, double psi, double width) && {
    add_electrode(type, psi, width);
    return std::move(*this);
}
ConstPotBO ConstPotBO::add_electrode_charge(int type, double q) && {
    add_electrode_charge(type, q);
    return std::move(*this);
}
double ConstPotBO::neutrality_residual() const {
    return std::abs(std::accumulate(q_.begin(), q_.end(), 0.));
}
double ConstPotBO::capacitance() const {
    return totals_.empty() || std::abs(delta_psi()) < 1e-30
               ? 0
               : std::abs(totals_.back() / delta_psi());
}

void ConstPotBO::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    const auto& a = f.atoms;
    if (f.row_counts || f.n_ghost() || f.n_local() != f.n_atoms() || !a.type
        || !a.tag || !a.charge)
        throw std::invalid_argument("ConstPotBO: supply single-GPU kAtom_type, "
                                    "kAtom_tag and kAtom_charge");
    if (groups_.empty() || !std::isfinite(eta) || eta <= 0)
        throw std::invalid_argument(
            "ConstPotBO: add an electrode and supply positive eta");
    state_ = std::make_unique<State>();
    auto& st = *state_;
    auto& s = st.s;
    st.stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    s.n = f.n_local();
    s.k = ctx.runtime.units.coulomb_constant();
    auto field = ctx.runtime.units.electric_field;
    s.field = {field(Ex), field(Ey), field(Ez)};
    s.images = std::max(0, xy_image_range);
    s.forces = write_electrode_forces;
    if (!std::isfinite(l_tf) || l_tf < 0
        || (l_tf > 0
            && ((site_density > 0) == !site_volume.empty()
                || (!site_volume.empty()
                    && site_volume.size() != size_t(s.n)))))
        throw std::invalid_argument(
            "ConstPotBO: supply nonnegative screening length and either "
            "density or per-row volume for screening");
    std::vector<int> types(s.n), order(s.n);
    std::vector<std::int64_t> tags(s.n), selected;
    ATV_CUDA_CHECK(cudaStreamSynchronize(st.stream));
    ATV_CUDA_CHECK(cudaMemcpy(types.data(), a.type, s.n * sizeof(int),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(tags.data(), a.tag, s.n * sizeof(tags[0]),
                              cudaMemcpyDeviceToHost));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int i, int j) { return tags[i] < tags[j]; });
    std::vector<Site> sites;
    ATV::internal::electrode_sites(
        groups_, types, order, electroneutrality, st.prescribed,
        [&](int i, int g, int column) {
            const auto& group = groups_[g];
            selected.push_back(tags[i]);
            double hardness = 0;
            if (l_tf > 0) {
                double density =
                    site_volume.empty() ? site_density : 1 / site_volume[i];
                if (!std::isfinite(density) || density <= 0)
                    throw std::invalid_argument(
                        "ConstPotBO: invalid electrode density");
                hardness =
                    4 * 3.14159265358979323846 * s.k * l_tf * l_tf * density;
            }
            sites.push_back(
                {g, column, group.eta ? group.eta : eta,
                 group.const_charge
                     ? 0
                     : ctx.runtime.units.electric_potential(group.psi),
                 hardness});
        });
    std::vector<double> targets;
    for (int g : st.prescribed)
        targets.push_back(groups_[g].q_target);
    st.potentials.resize(st.prescribed.size());
    s.conq = !targets.empty();
    if (!s.conq && electroneutrality) {
        targets.push_back(0);
        s.global = global_electroneutrality;
    }
    s.c = targets.size();
    for (int i = 1; i < s.n; ++i)
        if (tags[order[i]] == tags[order[i - 1]])
            throw std::invalid_argument(
                "ConstPotBO: supply distinct kAtom_tag values");
    s.m = sites.size();
    q_.resize(s.m);
    totals_.resize(groups_.size());
    st.reserve(s.tags, s.m, selected.data());
    st.reserve(s.sites, s.m, sites.data());
    st.reserve(s.rows, s.m);
    st.reserve(s.mask, s.n);
    st.reserve(s.pos, s.m);
    st.reserve(s.gradient, s.m);
    st.reserve(s.matrix, size_t(s.m) * s.m);
    st.reserve(s.factor, size_t(s.m) * s.m);
    st.reserve(s.response, size_t(s.m) * s.c);
    st.reserve(s.schur, size_t(s.c) * s.c);
    st.reserve(s.diag, s.c);
    st.reserve(s.lambda, s.c);
    st.reserve(s.targets, s.c, targets.data());
    st.reserve(s.rhs, s.m);
    st.reserve(s.q, s.m);
    st.reserve(s.totals, groups_.size());
    st.reserve(s.target, 1);
    st.reserve(s.residual, 1);
    st.reserve(s.info, 1);
    Status clear{};
    st.reserve(s.status, 1, &clear);
    check(cublasCreate(&st.blas));
    check(cublasSetStream(st.blas, st.stream));
    unsigned char* workspace = nullptr;
    constexpr size_t bytes = 4 << 20;
    st.reserve(workspace, bytes);
    check(cublasSetWorkspace(st.blas, workspace, bytes));
    check(cusolverDnCreate(&st.solver));
    check(cusolverDnSetStream(st.solver, st.stream));
    for (int n : {s.m, s.c})
        if (n) {
            int size = 0;
            check(cusolverDnDpotrf_bufferSize(st.solver, CUBLAS_FILL_MODE_LOWER,
                                              n, s.factor, n, &size));
            st.work_size = std::max(st.work_size, size);
        }
    st.reserve(st.work, st.work_size);
    resolve<<<grid_size(s.n), B, 0, st.stream>>>(s, a);
    st.rebuild(ctx.runtime.host_box);
    ATV_CUDA_CHECK(cudaStreamSynchronize(st.stream));
    st.verify();
}

void ConstPotBO::invalidate_inputs(InputChange changes,
                                   const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Geometry | InputChange::Cell))
        build(ctx);
}

void ConstPotBO::launch(const LaunchContext& ctx) {
    auto& st = *state_;
    auto& s = st.s;
    auto stream = st.stream;
    s.step = ctx.runtime.device_step;
    s.fallback = ctx.step;
    resolve<<<grid_size(s.n), B, 0, stream>>>(s, ctx.frame.atoms);
    if (rebuild_matrix_every_step)
        st.rebuild(ctx.runtime.host_box);
    ATV_CUDA_CHECK(cudaMemsetAsync(s.target, 0, sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.rhs, 0, s.m * sizeof(double), stream));
    if (s.forces)
        ATV_CUDA_CHECK(
            cudaMemsetAsync(s.gradient, 0, s.m * sizeof(double3), stream));
    dim3 tiles(grid_size(s.n, 4 * tile_size), grid_size(s.m, sites_per_tile));
    electrolyte<<<tiles, tile_size, 0, stream>>>(s, ctx.frame.atoms,
                                                 ctx.runtime.host_box);
    finish_rhs<<<grid_size(s.m), B, 0, stream>>>(s);
    st.solve(s.m, 1, s.factor, s.q);
    if (s.c) {
        ATV_CUDA_CHECK(
            cudaMemsetAsync(s.lambda, 0, s.c * sizeof(double), stream));
        project<<<grid_size(s.m), B, 0, stream>>>(s, false);
        finish_projection<<<grid_size(s.c), B, 0, stream>>>(s, false);
        st.solve(s.c, 1, s.schur, s.lambda);
        constexpr double one = 1;
        check(cublasDgemv(st.blas, CUBLAS_OP_N, s.m, s.c, &one, s.response, s.m,
                          s.lambda, 1, &one, s.q, 1));
    }
    validate_charges<<<grid_size(s.m), B, 0, stream>>>(s);
    ATV_CUDA_CHECK(cudaMemsetAsync(s.residual, 0, sizeof(double), stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.totals, 0, groups_.size() * sizeof(double), stream));
    diagnose<<<s.m, B, 0, stream>>>(s);
    publish<<<grid_size(s.m), B, 0, stream>>>(s, ctx.frame.atoms,
                                              ctx.frame.force_fault);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void ConstPotBO::on_retrieve(const BuildContext& ctx) {
    state_->verify();
    const auto& s = state_->s;
    ATV_CUDA_CHECK(cudaMemcpy(q_.data(), s.q, s.m * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(totals_.data(), s.totals,
                              totals_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(
        cudaMemcpy(&target_, s.target, sizeof(double), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&residual_, s.residual, sizeof(double),
                              cudaMemcpyDeviceToHost));
    auto& potentials = state_->potentials;
    if (!potentials.empty())
        ATV_CUDA_CHECK(cudaMemcpy(potentials.data(), s.lambda,
                                  potentials.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
    for (size_t e = 0; e < potentials.size(); ++e)
        groups_[state_->prescribed[e]].psi =
            ctx.runtime.units.electric_potential.inverse(potentials[e]);
}
void ConstPotBO::destroy(const DestroyContext&) { state_.reset(); }
} // namespace ATV::cuda::md
