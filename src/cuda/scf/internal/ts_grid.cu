#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/scf/internal/ts_grid.cuh"
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
namespace ATV::cuda::scf::internal
{
namespace
{
using cpu::scf::GridPoint;
using cpu::scf::internal::BeckeGrid;
using cpu::scf::internal::NeutralAtom;
constexpr int batch = 16384;
template <class T>
T* ptr(thrust::device_vector<T>& v)
{
    return v.data().get();
}

// Translate element templates on the same device positions as the AOs.
__global__ void translate(const GridPoint* templates, const int* starts, const int* offsets, const double* xyz,
                          GridPoint* points)
{
    int a = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= starts[a + 1] - starts[a])
        return;
    auto p = templates[offsets[a] + j];
    p.parent_atom = a;
    p.x += xyz[3 * a];
    p.y += xyz[3 * a + 1];
    p.z += xyz[3 * a + 2];
    points[starts[a] + j] = p;
}

// Point-contiguous columns for the two signed quadrature GEMMs.
__global__ void basis(SCFWorkspace w, const GridPoint* points, int count, double* phi, double* derivative)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count * w.n)
        return;
    int j = p / count;
    int g = p % count;
    int s = w.d_ao_shell[j];
    auto x = points[g];
    auto* center = w.d_shell_center + 3 * s;
    double r[] = {x.x - center[0], x.y - center[1], x.z - center[2]};
    double rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    double f = 0;
    double df = 0;
    for (int k = s * w.n_prim; k < (s + 1) * w.n_prim; k++)
    {
        double t = w.d_shell_coeff[k] * exp(-w.d_shell_alpha[k] * rr);
        f += t;
        df -= 2 * w.d_shell_alpha[k] * t;
    }
    int axis = w.d_shell_L[s] ? w.d_ao_cart[j] : -1;
    double angular = axis < 0 ? 1. : r[axis];
    phi[p] = angular * f;
    if (derivative)
    {
        for (int d = 0; d < 3; d++)
            derivative[p + d * count * w.n] = angular * df * r[d] + (axis == d ? f : 0.);
    }
}
__device__ double inverse(double v) { return fabs(v) > 1e-14 ? 1 / v : 0.; }
__device__ double switch_value(double mu, double adjust, double& slope)
{
    double x = mu + adjust * (1 - mu * mu);
    slope = .5 * (1 - 2 * adjust * mu);
    for (int k = 0; k < 3; k++)
    {
        slope *= 1.5 * (1 - x * x);
        x = .5 * x * (3 - x * x);
    }
    return .5 * (1 - x);
}

__global__ void pair_geometry(const double* pos, const int* z, const double* adjust, BeckeGrid::Pair* pairs)
{
    int a = blockIdx.y;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= a)
        return;
    double rr = 0;
    for (int d = 0; d < 3; d++)
    {
        double t = pos[3 * a + d] - pos[3 * b + d];
        rr += t * t;
    }
    double r = sqrt(rr);
    double inv = r >= 1e-14 ? 1 / r : 0;
    pairs[a * (a - 1) / 2 + b] = {a, b, r, inv, inv * inv * inv, adjust[9 * z[a] + z[b]], {}};
}
constexpr int lanes = 128;
__device__ double block_sum(double x)
{
    using Reduce = cub::BlockReduce<double, lanes>;
    __shared__ Reduce::TempStorage scratch;
    __shared__ double sum;
    double result = Reduce(scratch).Sum(x);
    if (threadIdx.x == 0)
        sum = result;
    __syncthreads();
    result = sum;
    __syncthreads();
    return result;
}
// Differentiate the normalized Becke product in reverse. Accumulate one
// gradient per centre, then give its opposite to the moving grid parent.
template <bool reverse>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a batch of grid points
__global__ void integrate(SCFWorkspace w, const GridPoint* points, int count, const NeutralAtom::View* neutral,
                          const BeckeGrid::Pair* pairs, int np, const double* phi, double* product, double* volumes,
                          const TsContribution* terms, double* grad, int* invalid)
{
    extern __shared__ double scratch[];
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    const int na = w.natm;
    const int n = w.n;
    const int stride = na;
    auto point = points[g];
    const int parent = point.parent_atom;
    const double x[] = {point.x, point.y, point.z};
    const auto* pos = w.d_atom_pos;
    auto* dist = scratch;
    auto* raw = dist + stride;
    auto* pop = raw + stride;
    auto* slope = pop + stride;
    auto* local = slope + stride;
    double rho = 0;
    double sum = 0;
    for (int j = lane; j < n; j += lanes)
        rho += phi[g + j * count] * product[g + j * count];
    for (int a = lane; a < na; a += lanes)
    {
        double rr = 0;
        for (int d = 0; d < 3; d++)
        {
            double t = x[d] - pos[3 * a + d];
            rr += t * t;
        }
        int i = a;
        double r = sqrt(rr);
        dist[i] = r;
        raw[i] = 1;
        auto sample = neutral[a].evaluate(r);
        pop[i] = sample.density + 1e-100;
        slope[i] = sample.slope;
        sum += pop[i];
    }

    rho = block_sum(rho);
    sum = block_sum(sum);
    // Eight lanes per site reduce the product of its pair switches.
    // The lower triangle keeps the CPU orientation even at rounded zeros.
    constexpr int group = 8;
    for (int a = lane / group; a < na; a += lanes / group)
    {
        double value = 1;
        for (int b = lane % group; b < na; b += group)
        {
            if (a == b)
                continue;
            int hi = max(a, b);
            int lo = min(a, b);
            const auto& pair = pairs[hi * (hi - 1) / 2 + lo];
            if (pair.inverse == 0)
                continue;
            double ds = 0.0;
            double sa = switch_value((dist[hi] - dist[lo]) * pair.inverse, pair.adjustment, ds);
            value *= a == hi ? sa : 1 - sa;
        }
        for (int step = group / 2; step; step /= 2)
            value *= warp::shuffle_down(value, step, group);
        if (lane % group == 0)
            raw[a] = value;
    }
    __syncthreads();
    double norm = 0;
    for (int a = lane; a < na; a += lanes)
        norm += raw[a];
    norm = block_sum(norm);
    if (!isfinite(sum) || sum == 0 || !(norm > 0))
    {
        atomicExch(invalid, 1);
        return;
    }
    double weight = point.volume * raw[parent] / norm;
    double L = 0;
    double mean = 0;
    for (int a = lane; a < na; a += lanes)
    {
        int i = a;
        double r = dist[i];
        double q = r * r * r / neutral[a].moment;
        double h = fmin(1., fmax(0., pop[i] / sum));
        if constexpr (reverse)
        {
            double term = terms[a].adjoint * h * q;
            L += term;
            if (h > 0 && h < 1)
                mean += term;
        }
        else
        {
            atomicAdd(volumes + a, weight * rho * h * q);
        }
    }
    if constexpr (reverse)
    {
        L = block_sum(L);
        mean = block_sum(mean);
        for (int a = lane; a < na; a += lanes)
        {
            int i = a;
            double r = dist[i];
            double h = fmin(1., fmax(0., pop[i] / sum));
            double c = terms[a].adjoint * r * r / neutral[a].moment;
            double radial = 3 * h * c + ((h > 0 && h < 1 ? c * r : 0) - mean) * slope[i] / sum;
            for (int d = 0; d < 3; d++)
                local[i + d * stride] = r > 0 ? weight * rho * radial * (pos[3 * a + d] - x[d]) / r : 0.;
        }
        __syncthreads();
        for (int k = lane; k < np; k += lanes)
        {
            const auto& pair = pairs[k];
            int a = pair.a;
            int b = pair.b;
            int i = a;
            int j = b;
            if (pair.inverse == 0)
                continue;
            double dr = dist[i] - dist[j];
            double ds = 0.0;
            double sa = switch_value(dr * pair.inverse, pair.adjustment, ds);
            double scale = rho * L * weight * ds *
                           ((static_cast<double>(b == parent) - raw[j] / norm) * inverse(1 - sa) -
                            (static_cast<double>(a == parent) - raw[i] / norm) * inverse(sa));
            for (int d = 0; d < 3; d++)
            {
                double delta = (pos[3 * a + d] - pos[3 * b + d]) * pair.inverse3 * dr;
                atomicAdd(local + i + d * stride,
                          scale * ((pos[3 * a + d] - x[d]) * inverse(dist[i]) * pair.inverse - delta));
                atomicAdd(local + j + d * stride,
                          -scale * ((pos[3 * b + d] - x[d]) * inverse(dist[j]) * pair.inverse - delta));
            }
        }
        for (int j = lane; j < n; j += lanes)
        {
            int p = g + j * count;
            int a = w.d_shell_atom[w.d_ao_shell[j]];
            for (int d = 0; d < 3; d++)
                atomicAdd(local + a + d * stride, -2 * weight * L * product[p] * phi[p + (1 + d) * count * n]);
            product[p] = weight * L * phi[p];
        }
        __syncthreads();
        for (int d = 0; d < 3; d++)
        {
            double total = 0;
            for (int a = lane; a < na; a += lanes)
            {
                if (a != parent)
                {
                    double value = local[a + d * stride];
                    atomicAdd(grad + d * na + a, value);
                    total += value;
                }
            }
            total = block_sum(total);
            if (!lane)
                atomicAdd(grad + d * na + parent, -total);
        }
    }
}
} // namespace
TsGrid::TsGrid(const cpu::Frame& frame, double sr, double damping) : sr_(sr), damping_(damping)
{
    int n = frame.nlocal();
    if (!n)
        throw std::invalid_argument("TS requires atoms");
    auto z = frame.span(kAtom_atomic_number);
    std::vector<cpu::scf::native::Atom> atoms;
    std::vector<Atom> free(n);
    std::vector<Neutral::View> views;
    std::vector<Neutral::Sample> data;
    std::vector<double> slopes;
    for (int i = 0; i < n; i++)
    {
        Neutral ref(z[i]);
        auto view = ref.view();
        views.push_back(view);
        data.insert(data.end(), ref.samples.begin(), ref.samples.end());
        slopes.insert(slopes.end(), ref.tangents.begin(), ref.tangents.end());
        const auto& row = ATV::dispersion::internal::kTsFreeAtom[z[i] - 1];
        free[i] = {row[0], row[1], row[2]};
        if (std::ranges::none_of(atoms, [&](auto& a) { return a.Z == z[i]; }))
        {
            auto& atom = atoms.emplace_back();
            atom.Z = z[i];
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                atom.pos[d++] = frame.span(key)[i];
        }
    }
    samples = data;
    tangent = slopes;
    int offset = 0;
    for (auto& v : views)
    {
        v.samples = ptr(samples) + offset;
        v.tangents = ptr(tangent) + offset;
        offset += v.n;
    }
    neutral = views;
    free_atoms = free;
    BeckeGrid grid(atoms.data(), static_cast<int>(atoms.size()), cpu::scf::GridLevel::Fine);
    // Only H, C and O have neutral tables. Cache the species adjustments.
    std::vector<double> adjust(9 * 9);
    for (const auto& pair : grid.pairs())
    {
        int a = atoms[pair.a].Z;
        int b = atoms[pair.b].Z;
        adjust[9 * a + b] = pair.adjustment;
        adjust[9 * b + a] = -pair.adjustment;
    }
    adjustments = adjust;
    pairs.resize(n * (n - 1) / 2);
    auto atomic = grid.atomic_templates();
    std::array<int, atomic.size()> base{};
    std::vector<GridPoint> flat;
    for (size_t i = 0; i < atomic.size(); ++i)
    {
        base[i] = static_cast<int>(flat.size());
        flat.insert(flat.end(), atomic[i].begin(), atomic[i].end());
    }
    templates = flat;
    std::vector<int> start(n + 1);
    std::vector<int> offsets_by_atom(n);
    for (int i = 0; i < n; i++)
    {
        start[i + 1] = start[i] + static_cast<int>(atomic[z[i]].size());
        offsets_by_atom[i] = base[z[i]];
    }
    starts = start;
    offsets = offsets_by_atom;
    points.resize(start.back());
}
TsGrid::~TsGrid()
{
    if (ready)
        cudaEventDestroy(ready);
    if (output)
        cudaFreeHost(output);
    if (params)
        cudaFreeHost(params);
    if (contributions)
        cudaFreeHost(contributions);
}
void TsGrid::prepare(const SCFWorkspace& w, cudaStream_t s)
{
    stream = s;
    if (!w.device_sp_shells)
        throw std::invalid_argument("TS requires STO-3G s/p shells");
    response.prepare(w, s);
    int na = w.natm;
    int n = w.n;
    ATV_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    ATV_CUDA_CHECK(cudaMallocHost(&output, 4 * na * sizeof(double)));
    ATV_CUDA_CHECK(cudaMallocHost(&params, na * sizeof(Atom)));
    ATV_CUDA_CHECK(cudaMallocHost(&contributions, na * sizeof(TsContribution)));
    volumes.resize(na);
    gradient.resize(3 * na);
    invalid.resize(1);
    scaled.resize(na);
    terms.resize(na);

    phi.resize(4 * n * batch);
    product.resize(n * batch);
    potential.resize(n * n);
    pair_geometry<<<dim3((na + 127) / 128, na), 128, 0, s>>>(w.d_atom_pos, w.d_atom_Z, ptr(adjustments), ptr(pairs));
    translate<<<dim3((templates.size() + 255) / 256, na), 256, 0, s>>>(ptr(templates), ptr(starts), ptr(offsets),
                                                                       w.d_atom_pos, ptr(points));
    ATV_CUDA_CHECK(cudaGetLastError());
}
void TsGrid::evaluate(const SCFWorkspace& w)
{
    const int n = w.n;
    const double one = 1;
    const double zero = 0;
    auto sweep = [&]<bool reverse> {
        for (size_t start = 0; start < points.size(); start += batch)
        {
            int count = static_cast<int>(std::min<size_t>(batch, points.size() - start));
            auto* p = ptr(points) + start;
            basis<<<(count * n + 255) / 256, 256, 0, stream>>>(w, p, count, ptr(phi),
                                                               reverse ? ptr(phi) + n * count : nullptr);
            if (cublasDgemm(response.blas(), CUBLAS_OP_N, CUBLAS_OP_N, count, n, n, &one, ptr(phi), count, w.P, n,
                            &zero, ptr(product), count))
                throw std::runtime_error("TS density GEMM failed");
            integrate<reverse><<<count, lanes, 7 * w.natm * sizeof(double), stream>>>(
                w, p, count, ptr(neutral), ptr(pairs), pairs.size(), ptr(phi), ptr(product), ptr(volumes), ptr(terms),
                ptr(gradient), ptr(invalid));
            if constexpr (reverse)
            {
                if (cublasDgemm(response.blas(), CUBLAS_OP_T, CUBLAS_OP_N, n, n, count, &one, ptr(phi), count,
                                ptr(product), count, &one, ptr(potential), n))
                    throw std::runtime_error("TS potential GEMM failed");
            }
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    };
    sweep.template operator()<false>();
    ts_pairs(w.natm, w.d_atom_pos, ptr(free_atoms), ptr(volumes), sr_, damping_, ptr(scaled), ptr(terms), ptr(invalid),
             stream);
    sweep.template operator()<true>();
    response.solve(w, ptr(potential));
    ts_skeleton(w, ptr(response.density()), ptr(response.overlap()), ptr(gradient), stream);
    auto download = [&](auto* destination, auto& source) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(destination, ptr(source), source.size() * sizeof(*destination),
                                       cudaMemcpyDeviceToHost, stream));
    };
    download(output, volumes);
    download(output + w.natm, gradient);
    download(params, scaled);
    download(contributions, terms);
    ATV_CUDA_CHECK(cudaEventRecord(ready, stream));
}
cpu::scf::TkatchenkoScheffler::Correction TsGrid::retrieve() const
{
    ATV_CUDA_CHECK(cudaEventSynchronize(ready));
    response.check();
    if (invalid[0])
        throw std::runtime_error("Invalid TS volume or density");
    int n = static_cast<int>(volumes.size());
    const auto* v = output;
    const auto* g = output + n;
    const auto* t = contributions;
    cpu::scf::TkatchenkoScheffler::Correction ts;
    ts.grid_points = points.size();
    ts.atoms.resize(n);
    ts.fixed_forces.resize({static_cast<size_t>(n), static_cast<size_t>(3)});
    xt::xtensor<double, 2> grad = xt::zeros<double>({n, 3});
    double energy = 0;
    for (int a = 0; a < n; a++)
    {
        ts.atoms[a] = {v[a], params[a].alpha, params[a].c6, params[a].radius, t[a].adjoint};
        energy += t[a].energy;
        ts.fixed_forces(a, 0) = t[a].fx;
        ts.fixed_forces(a, 1) = t[a].fy;
        ts.fixed_forces(a, 2) = t[a].fz;
        for (int d = 0; d < 3; d++)
        {
            grad(a, d) = g[d * n + a] - ts.fixed_forces(a, d);
            if (!std::isfinite(grad(a, d)))
                throw std::runtime_error("Nonfinite TS force");
        }
    }
    ts.total = {cpu::scf::FromHartreeBohr{}, grad, energy};
    return ts;
}
} // namespace ATV::cuda::scf::internal
