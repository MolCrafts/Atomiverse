#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_sk_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "atomiverse/semiempirical/internal/dftb0_density.h"
#include <algorithm>
#include <cmath>
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cusolverDn.h>
#include <math_constants.h>
#include <stdexcept>
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical {
namespace {
using namespace cpu::semiempirical::basis_data;
struct Site {
    int z, first, count;
    double valence, s, p;
};
struct Table {
    int offset, grid, splines;
    double step, cut, a, b, c;
};
struct Bond {
    double f[3];
};

// Neville interpolation with the same correction order as MioSkTable.
// Fixed lane-local storage replaces its three heap vectors.
__device__ double interpolate(const double* y, int end, double step, double x) {
    double d[8], c[8], t[8];
    for (int i = 0; i < 8; i++) {
        t[i] = (end - 7 + i) * step;
        c[i] = d[i] = y[end - 8 + i];
    }
    int j = min(8, max(1, int(ceil((x - t[0]) / (t[1] - t[0]))))) - 1;
    double result = c[j];
    for (int m = 1; m < 8; m++) {
        for (int i = 0; i < 8 - m; i++) {
            double q = (c[i + 1] - d[i]) / (t[i] - t[i + m]);
            c[i] = (t[i] - x) * q;
            d[i] = (t[i + m] - x) * q;
        }
        result += 2 * j < 8 - m ? c[j] : d[--j];
    }
    return result;
}

__device__ double radial(Table t, const double* y, double r) {
    double x = r * kMioSk_AToBohr;
    double last = t.grid * t.step, cut = last + kMioSk_distFudge_Bohr;
    if (x >= cut)
        return 0;
    int i = int(x / t.step);
    if (i < t.grid)
        return interpolate(y, min(t.grid, max(8, i + 4)), t.step, x);
    constexpr double h = 1e-5;
    double a = interpolate(y, t.grid, t.step, last - h),
           b = interpolate(y, t.grid, t.step, last + h);
    double v = y[t.grid - 1], u = (cut - x) / kMioSk_distFudge_Bohr;
    double first = (a - b) / (2 * h) * kMioSk_distFudge_Bohr;
    double second = (b + a - 2 * v) / (h * h) * kMioSk_distFudge_Bohr
                    * kMioSk_distFudge_Bohr;
    return u * u * u
           * ((10 * v - 4 * first + 0.5 * second)
              + u
                    * ((-15 * v + 7 * first - second)
                       + u * (6 * v - 3 * first + 0.5 * second)));
}

// Repulsive knots and cubic/quintic coefficients follow the eight grids.
__device__ double repulsion(Table t, const double* data, double r,
                            bool derivative) {
    double x = r * kMioSk_AToBohr;
    if (x >= t.cut)
        return 0;
    auto start = data + t.offset + 8 * t.grid;
    double value;
    if (x < start[0]) {
        double e = exp(t.b - t.a * x);
        value = derivative ? -t.a * e : e + t.c;
    } else {
        int lo = 0, hi = t.splines;
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (start[mid] <= x)
                lo = mid;
            else
                hi = mid;
        }
        auto c = start + t.splines + 4 * lo;
        value = 0;
        for (int k = lo + 1 == t.splines ? 5 : 3; k >= int(derivative); --k)
            value = value * (x - start[lo]) + c[k] * (derivative ? k : 1);
    }
    return value * kMioSk_HaToEV * (derivative ? kMioSk_AToBohr : 1);
}

// One warp per unordered bond. Ten lanes interpolate H,S (ss,sp,ppσ,ppπ,ps).
// Sixteen lanes own the AO products. Replaying with P,W contracts the gradient
// immediately, without storing any derivative matrices.
template <bool Gradient>
__global__ void pairs(Frame::Atoms atoms, Box box, int count, const Site* sites,
                      const Table* tables, const double* data, int n, double* h,
                      double* s, double* terms, Bond* bonds, int* error,
                      unsigned char* needed) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int id = blockIdx.x * 4 + warp;
    if (id >= count * count)
        return;
    int a = id / count, b = id % count;
    if (a >= b)
        return;
    Site A = sites[a], B = sites[b];
    auto x = atoms.x, y = atoms.y, z = atoms.z;
    double dx =
        load_position(x, atoms.x_corr, b) - load_position(x, atoms.x_corr, a);
    double dy =
        load_position(y, atoms.y_corr, b) - load_position(y, atoms.y_corr, a);
    double dz =
        load_position(z, atoms.z_corr, b) - load_position(z, atoms.z_corr, a);
    box.current().min_image(dx, dy, dz);
    // Match CPU DFTB0 rounding before differencing the radial interpolant.
    double r = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
    if (!(r > 1e-12) || !isfinite(r)) {
        if (!lane)
            atomicExch(error, 1);
        return;
    }
    double inv = 1.0 / r;
    double u[] = {dx * inv, dy * inv, dz * inv};
    Table t = tables[9 * A.z + B.z];
    double rep = lane == 0 ? repulsion(t, data, r, Gradient) : 0;
    if (!Gradient && !lane)
        terms[id] = rep;
    __shared__ double channel[4][20];
    double* v = channel[warp];
    if (lane < 10) {
        int k = lane % 5;
        Table row = k == 4 ? tables[9 * B.z + A.z] : t;
        auto grid =
            data + row.offset + ((lane / 5) * 4 + (k == 4 ? 1 : k)) * row.grid;
        double scale = lane < 5 ? kMioSk_HaToEV : 1;
        v[lane] = scale * radial(row, grid, r);
        if (Gradient) {
            constexpr double step = 1e-5;
            v[10 + lane] = scale
                           * ((radial(row, grid, r + step)
                               - radial(row, grid, fmax(r - step, 1e-8)))
                              / (2 * step));
        }
    }
    __syncwarp();
    int i = lane % 4, j = lane / 4;
    double f[3] = {};
    if (i < A.count && j < B.count
        && r <= (t.grid * t.step + kMioSk_distFudge_Bohr) * kMioSk_BohrToA) {
        int ij = A.first + i + (B.first + j) * n,
            ji = B.first + j + (A.first + i) * n;
        int p = max(i - 1, 0), q = max(j - 1, 0);
        int k = i ? (j ? 2 : 4) : (j ? 1 : 0);
        double w = i ? (j ? u[p] * u[q] : -u[p]) : (j ? u[q] : 1);
        double pi = k == 2 ? double(i == j) - w : 0;
        if (!Gradient) {
            // Angular derivatives may survive a zero matrix element.
            needed[ij] = 1;
            h[ij] = h[ji] = w * (v[k] - (k == 2 ? v[3] : 0))
                            + (k == 2 && i == j ? v[3] : 0);
            s[ij] = s[ji] = w * (v[k + 5] - (k == 2 ? v[8] : 0))
                            + (k == 2 && i == j ? v[8] : 0);
        } else {
            double P = h[ij], W = s[ij];
            double radialPart = P * (w * v[k + 10] + pi * v[13])
                                - W * (w * v[k + 15] + pi * v[18]);
            double angular = P * (v[k] - (k == 2 ? v[3] : 0))
                             - W * (v[k + 5] - (k == 2 ? v[8] : 0));
            for (int l = 0; l < 3; l++) {
                double dp = ((p == l) - u[p] * u[l]) / r,
                       dq = ((q == l) - u[q] * u[l]) / r;
                double dw =
                    i ? (j ? dp * u[q] + u[p] * dq : -dp) : (j ? dq : 0);
                f[l] = 2 * (radialPart * u[l] + angular * dw);
            }
        }
    }
    if (Gradient) {
        using Reduce = cub::WarpReduce<double>;
        __shared__ Reduce::TempStorage temp[4];
        for (int l = 0; l < 3; l++) {
            double sum = Reduce(temp[warp]).Sum(f[l]);
            if (!lane)
                bonds[id].f[l] = sum + rep * u[l];
            __syncwarp();
        }
    }
}

__global__ void diagonal(Frame::Atoms atoms, int count, const Site* sites,
                         int n, double* h, double* s, int* error) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count)
        return;
    Site site = sites[a];
    if (site.z != atoms.atomic_number[a] || !isfinite(atoms.x[a])
        || !isfinite(atoms.y[a]) || !isfinite(atoms.z[a]))
        atomicExch(error, 1);
    for (int i = 0; i < site.count; i++) {
        int index = (site.first + i) * (n + 1);
        h[index] = i ? site.p : site.s;
        s[index] = 1;
    }
}

// Pair four-column panels by round robin, as in the plane-wave projection
// solver. Each warp builds a real 8x8 orthogonal factor in shared memory.
// Missing columns in the final panel have identity rows and columns.
struct Panel {
    int first, second;
    __device__ Panel(int pair, int round, int ring)
        : first(4 * ((round + pair) % ring)),
          second(4 * (pair ? (round + ring - pair) % ring : ring)) {}
    __device__ int operator[](int k) const {
        return (k < 4 ? first : second) + (k & 3);
    }
};

constexpr int threads = 128;
__global__ void blocked_jacobi(double* a, double* vectors, double* factors,
                               int n, int* pending, int* info) {
    auto grid = cooperative_groups::this_grid();
    const int rank = grid.thread_rank(), stride = grid.size();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int pairs = (n + 7) / 8, ring = 2 * pairs - 1;
    const int strips = (n + 31) / 32;
    double* changed = factors + 64 * pairs;
    __shared__ double local[threads / 32][2][8][8];
    auto& b = local[warp][0];
    auto& q = local[warp][1];
    for (int i = rank; i < n * n; i += stride)
        vectors[i] = double(i % (n + 1) == 0);
    if (!rank) {
        *pending = 0;
        *info = 0;
    }
    grid.sync();
    // Defer weak pivots while large rotations still mix the panels. This
    // leaves more identity factors for the tile and eigenvector updates.
    // Only the original full-precision test below can end the solve.
    constexpr double tolerance = 1e-14;
    double threshold = 1.0; // eV
    for (int sweep = 1; sweep <= 64; ++sweep) {
        for (int round = 0; round < ring; ++round) {
            for (int pair = rank / 32; pair < pairs; pair += stride / 32) {
                Panel panel(pair, round, ring);
                int row = lane / 4, k = lane % 4;
                for (int col = k; col < 8; col += 4) {
                    int i = panel[row], j = panel[col];
                    b[row][col] = i < n && j < n ? a[i + n * j] : 0;
                    q[row][col] = double(row == col);
                }
                __syncwarp();
                bool active = false;
                // Seven matchings visit each local pivot once. Revisit
                // within-panel entries as well as the cross-panel block.
                for (int step = 0; step < 7; ++step) {
                    int x = (step + k) % 7, y = k ? (step + 7 - k) % 7 : 7;
                    double z = .5 * (b[x][y] + b[y][x]);
                    if (!__any_sync(0xffffffff, fabs(z) > threshold))
                        continue;
                    active = true;
                    double gap = .5 * (b[y][y] - b[x][x]);
                    double t =
                        fabs(z) > threshold
                            ? z / (gap + copysign(sqrt(gap * gap + z * z), gap))
                            : 0;
                    double c = rsqrt(1 + t * t), s = c * t;
                    __syncwarp();
                    auto rotate = [=](double& u, double& v) {
                        double tmp = c * u - s * v;
                        v = s * u + c * v;
                        u = tmp;
                    };
                    rotate(b[row][x], b[row][y]);
                    rotate(q[row][x], q[row][y]);
                    __syncwarp();
                    rotate(b[x][row], b[y][row]);
                    __syncwarp();
                }
                if (!lane)
                    changed[pair] = active;
                if (!active)
                    continue;
                for (int col = k; col < 8; col += 4) {
                    factors[64 * pair + 8 * col + row] = q[row][col];
                    int i = panel[row], j = panel[col];
                    if (i < n && j < n)
                        a[i + n * j] = b[row][col];
                }
                __syncwarp();
            }
            grid.sync();
            // Each warp owns an off-diagonal tile and its transpose. Fuse
            // Q_r^T (A_rc Q_c) in shared memory to avoid a strided global
            // left pass and a third grid barrier. U only needs U Q_c.
            const int tiles = pairs * (pairs - 1) / 2;
            for (int task = rank / 32; task < tiles + pairs * strips;
                 task += stride / 32) {
                if (task >= tiles) {
                    int pair = (task - tiles) % pairs;
                    int row = (task - tiles) / pairs * 32 + lane;
                    if (row < n && changed[pair]) {
                        Panel panel(pair, round, ring);
                        double v[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            v[i] =
                                panel[i] < n ? vectors[row + n * panel[i]] : 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            double value = 0;
#pragma unroll
                            for (int k = 0; k < 8; ++k)
                                value += v[k] * factors[64 * pair + 8 * i + k];
                            if (panel[i] < n)
                                vectors[row + n * panel[i]] = value;
                        }
                    }
                    continue;
                }
                int r = int(.5 + sqrt(2. * task + .25));
                int c = task - r * (r - 1) / 2;
                if (!changed[r] && !changed[c])
                    continue;
                Panel rows(r, round, ring), cols(c, round, ring);
                int i = lane % 8, j = lane / 8;
#pragma unroll
                for (int l = j; l < 8; l += 4)
                    b[l][i] = rows[i] < n && cols[l] < n
                                  ? a[rows[i] + n * cols[l]]
                                  : 0;
                __syncwarp();
#pragma unroll
                for (int l = j; l < 8; l += 4) {
                    double v = b[l][i];
                    if (changed[c]) {
                        v = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            v += b[k][i] * factors[64 * c + 8 * l + k];
                    }
                    q[i][l] = v;
                }
                __syncwarp();
#pragma unroll
                for (int l = j; l < 8; l += 4) {
                    double v = q[l][i];
                    if (changed[r]) {
                        v = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            v += q[k][i] * factors[64 * r + 8 * l + k];
                    }
                    if (rows[l] < n && cols[i] < n) {
                        a[rows[l] + n * cols[i]] = v;
                        a[cols[i] + n * rows[l]] = v;
                    }
                }
                __syncwarp();
            }
            grid.sync();
        }
        bool active = false;
        for (int i = rank; i < n * n; i += stride) {
            int r = i % n, c = i / n;
            if (r < c)
                active |= !(fabs(.5 * (a[i] + a[c + n * r])) <= tolerance);
        }
        if (__syncthreads_or(active) && !threadIdx.x)
            atomicExch(pending, sweep);
        grid.sync();
        if (*pending != sweep)
            return;
        threshold = fmax(tolerance, threshold * .1);
    }
    if (!rank)
        *info = 1;
}

// One reduction per eigenpair. Original column breaks ties. Treat NaNs
// as infinity for ranking so failed solves still have disjoint writes.
__global__ void order_eigenpairs(int n, const double* a, const double* vectors,
                                 double* eps, double* sorted) {
    using Sum = cub::BlockReduce<int, threads>;
    __shared__ Sum::TempStorage temp;
    __shared__ int dest;
    int i = blockIdx.x;
    double e = fmin(a[i * (n + 1)], CUDART_INF);
    int rank = 0;
    for (int j = threadIdx.x; j < n; j += threads) {
        double other = fmin(a[j * (n + 1)], CUDART_INF);
        rank += other < e || (other == e && j < i);
    }
    int total = Sum(temp).Sum(rank);
    if (!threadIdx.x) {
        dest = total;
        eps[dest] = e;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += threads)
        sorted[j + n * dest] = vectors[j + n * i];
}

__global__ void check_solution(int n, int occ, const double* eps,
                               const double* hc, const double* sc,
                               const double* metric, double* terms,
                               int* status) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * n)
        return;
    int j = id / n;
    double residual = hc[id] - sc[id] * eps[j];
    double delta = metric[id] - double(id % n == j);
    if (status[1] || status[2] || !(fabs(residual) <= 1e-9 * (1 + fabs(hc[id])))
        || !(fabs(delta) <= 1e-10) || (j && eps[j] < eps[j - 1]))
        atomicCAS(status, 0, 2);
    if (id < occ)
        terms[id] = 2 * eps[id];
}

using ATV::semiempirical::internal::Dftb0Density;

// A warp of residual outputs shares one list across all occupied states.
// Compact only columns with a nonzero H or S entry in these rows.
constexpr int row_tile = 32;
__global__ void active_columns(int n, const double* h, const double* s,
                               int* lists) {
    using Scan = cub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage temp;
    int first = blockIdx.x * row_tile;
    int* list = lists + blockIdx.x * (n + 1);
    int count = 0;
    for (int base = 0; base < n; base += threads) {
        int col = base + threadIdx.x;
        int active = 0;
        if (col < n)
            for (int i = first; i < min(first + row_tile, n); ++i)
                if (h[i + n * col] != 0 || s[i + n * col] != 0) {
                    active = 1;
                    break;
                }
        int offset, total;
        Scan(temp).ExclusiveSum(active, offset, total);
        if (active)
            list[1 + count + offset] = col;
        count += total;
        __syncthreads();
    }
    if (!threadIdx.x)
        list[0] = count;
}

__global__ void residual(Dftb0Density d, const double* h, const double* s,
                         double* sc, double* low, double* r, const int* lists) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < d.n) {
        const int* list = lists + (row / row_tile) * (d.n + 1);
        d.residual(row + blockIdx.y * d.n, h, s, sc, low, r, list + 1, list[0]);
    }
}

__global__ void correction(Dftb0Density d, const double* sc, const double* low,
                           const double* r, double* x, double* y) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < d.n * d.occ)
        d.correction(id, sc, low, r, x, y);
}

__global__ void contract(Dftb0Density d, const double* cx, const double* cy,
                         double* p, double* w, const unsigned char* needed) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < d.n * d.n && (needed[id] || id % d.n == id / d.n))
        d.contract(id, cx, cy, p, w);
}

__global__ void observables(int count, const Site* sites, int n,
                            const double* density, const double* overlap,
                            const Bond* bonds, double* q, Bond* force,
                            int* error) {
    int a = blockIdx.x;
    Site site = sites[a];
    double pop = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        for (int i = 0; i < site.count; i++) {
            int index = site.first + i + n * j;
            if (overlap[index] != 0) {
                int row = site.first + i;
                pop += density[min(row, j) + n * max(row, j)] * overlap[index];
            }
        }
    }
    using Reduce = cub::BlockReduce<double, 128>;
    __shared__ Reduce::TempStorage temp;
    double total = Reduce(temp).Sum(pop);
    if (!threadIdx.x) {
        q[a] = site.valence - total;
        if (!isfinite(q[a]))
            atomicCAS(error, 0, 3);
    }
    if (!bonds)
        return;
    for (int k = 0; k < 3; k++) {
        double f = 0;
        for (int b = threadIdx.x; b < count; b += blockDim.x) {
            if (b > a)
                f += bonds[a * count + b].f[k];
            if (b < a)
                f -= bonds[b * count + a].f[k];
        }
        __syncthreads();
        double sum = Reduce(temp).Sum(f);
        if (!threadIdx.x) {
            force[a].f[k] = sum;
            if (!isfinite(sum))
                atomicCAS(error, 0, 3);
        }
    }
}
__global__ void publish(Frame::Atoms atoms, ForceFault* fault,
                        SystemScalars* scalars, int count, const double* energy,
                        const double* q, const Bond* force, const int* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || *error || !isfinite(*energy))
        return;
    if (!i && scalars)
        scalars->energy += *energy;
    atoms.charge[i] = q[i];
    if (force) {
        add_force_owned(atoms.fx, i, force[i].f[0], fault);
        add_force_owned(atoms.fy, i, force[i].f[1], fault);
        add_force_owned(atoms.fz, i, force[i].f[2], fault);
    }
}

void check_library(int code, const char* call) {
    if (code)
        throw std::runtime_error(std::string("CUDA DFTB0: ") + call
                                 + " failed (" + std::to_string(code) + ")");
}
#define DFTB_CHECK(call) check_library((call), #call)
} // namespace

struct DFTB0::Workspace {
    int count = 0, n = 0, occ = 0, lwork = 0;
    size_t bytes = 0;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    syevjInfo_t params{};
    thrust::device_vector<Site> sites;
    thrust::device_vector<Table> tables;
    thrust::device_vector<double> data, storage, work;
    thrust::device_vector<double*> factor;
    thrust::device_vector<int> status, columns;
    thrust::device_vector<Bond> bonds, force;
    int jacobi_blocks = 0;
    thrust::device_vector<unsigned char> scratch, blas_work, needed;
    double *h, *s, *l, *a, *c, *p, *w, *scaled, *eps, *terms, *energy, *q;

    ~Workspace() {
        if (params)
            cusolverDnDestroySyevjInfo(params);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
    }

    void prepare(const BuildContext& ctx) {
        stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        count = ctx.frame.n_local();
        if (ctx.runtime.units.style != units::Style::metal)
            throw std::invalid_argument(
                "CUDA DFTB0 requires metal units for attached evaluations");
        if (count < 1 || count > 46340 || !ctx.frame.atoms.atomic_number)
            throw std::invalid_argument(
                "CUDA DFTB0 requires atoms with atomic numbers");
        std::vector<int> species(count);
        ATV_CUDA_CHECK(cudaMemcpyAsync(
            species.data(), ctx.frame.atoms.atomic_number, count * sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<Site> host;
        for (int z : species) {
            auto row =
                std::find_if(std::begin(kDftbElements), std::end(kDftbElements),
                             [z](auto& e) { return e.z == z; });
            if (row == std::end(kDftbElements))
                throw std::runtime_error("CUDA DFTB0 supports H/C/N/O only");
            host.push_back({z, n, row->n_ao, row->n_val, row->e_s, row->e_p});
            n += row->n_ao;
            occ += int(row->n_val);
        }
        if (occ % 2)
            throw std::invalid_argument(
                "CUDA DFTB0: odd valence electron count");
        occ /= 2;
        if (n > 46340)
            throw std::invalid_argument(
                "CUDA DFTB0: AO matrix exceeds 32-bit indexing");
        sites = host;
        std::vector<Table> index(81);
        std::vector<double> packed;
        for (auto& t : kMioSkPairs) {
            index[t.za * 9 + t.zb] = {int(packed.size()), int(t.n_grid),
                                      int(t.n_spline),    t.grid_dist_bohr,
                                      t.rep_cutoff_bohr,  t.exp_coeffs[0],
                                      t.exp_coeffs[1],    t.exp_coeffs[2]};
            for (auto channel : {t.H_sss, t.H_sps, t.H_pps, t.H_ppp, t.S_sss,
                                 t.S_sps, t.S_pps, t.S_ppp})
                packed.insert(packed.end(), channel, channel + t.n_grid);
            packed.insert(packed.end(), t.x_start_bohr,
                          t.x_start_bohr + t.n_spline);
            packed.insert(packed.end(), t.sp_coeffs,
                          t.sp_coeffs + 4 * (t.n_spline - 1));
            packed.insert(packed.end(), t.sp_last_coeffs, t.sp_last_coeffs + 6);
        }
        tables = index;
        data = packed;
        status.resize(4);
        columns.resize(((n + row_tile - 1) / row_tile) * (n + 1));
        force.resize(count);
        bonds.resize(count * count);
        const size_t nn = size_t(n) * n;
        needed.resize(nn);
        storage.resize(8 * nn + n + count * count + occ + 1 + count);
        h = storage.data().get();
        s = h + nn;
        l = s + nn;
        a = l + nn;
        c = a + nn;
        p = c + nn;
        w = p + nn;
        scaled = w + nn;
        eps = scaled + nn;
        terms = eps + n;
        energy = terms + count * count + occ;
        q = energy + 1;
        factor.resize(1);
        factor[0] = l;
        DFTB_CHECK(cublasCreate(&blas));
        DFTB_CHECK(cublasSetStream(blas, stream));
        blas_work.resize(4 << 20);
        DFTB_CHECK(
            cublasSetWorkspace(blas, blas_work.data().get(), blas_work.size()));
        DFTB_CHECK(cusolverDnCreate(&solver));
        DFTB_CHECK(cusolverDnSetStream(solver, stream));
        if (n <= 32) {
            DFTB_CHECK(cusolverDnCreateSyevjInfo(&params));
            DFTB_CHECK(cusolverDnXsyevjSetSortEig(params, 1));
            DFTB_CHECK(cusolverDnDsyevjBatched_bufferSize(
                solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a,
                n, eps, &lwork, params, 1));
            work.resize(lwork);
        } else {
            int device, per_sm, sms;
            ATV_CUDA_CHECK(cudaGetDevice(&device));
            ATV_CUDA_CHECK(cudaDeviceGetAttribute(
                &sms, cudaDevAttrMultiProcessorCount, device));
            ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, blocked_jacobi, threads, 0));
            int pairs = (n + 7) / 8;
            work.resize(65 * pairs);
            int warps = pairs * (pairs - 1) / 2 + pairs * ((n + 31) / 32);
            jacobi_blocks = std::min(per_sm * sms, (warps + threads / 32 - 1)
                                                       / (threads / 32));
        }
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, terms, energy,
                                              count * count + occ, stream));
        scratch.resize(bytes);
    }
};

DFTB0::DFTB0() = default;
DFTB0::~DFTB0() = default;
void DFTB0::build(const BuildContext& ctx) {
    energy_ = std::numeric_limits<double>::quiet_NaN();
    charges_.clear();
    work_ = std::make_unique<Workspace>();
    work_->prepare(ctx);
}
void DFTB0::destroy(const DestroyContext&) { work_.reset(); }

void DFTB0::launch(const LaunchContext& ctx) {
    auto& d = *work_;
    auto& f = ctx.frame;
    auto stream = d.stream;
    int n = d.n, m = d.count;
    size_t bytes = size_t(n) * n * sizeof(double);
    int* status = d.status.data().get();
    auto sites = d.sites.data().get();
    auto tables = d.tables.data().get();
    auto data = d.data.data().get();
    auto bonds = d.bonds.data().get();
    auto needed = d.needed.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(needed, 0, d.needed.size(), stream));
    int blocks = (m + 127) / 128, tiles = (m * m + 3) / 4;
    ATV_CUDA_CHECK(cudaMemsetAsync(d.h, 0, bytes, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d.s, 0, bytes, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d.terms, 0, m * m * sizeof(double), stream));
    diagonal<<<blocks, 128, 0, stream>>>(f.atoms, m, sites, n, d.h, d.s,
                                         status);
    pairs<false><<<tiles, 128, 0, stream>>>(f.atoms, ctx.runtime.host_box, m,
                                            sites, tables, data, n, d.h, d.s,
                                            d.terms, nullptr, status, needed);

    // Reduce to L^-1 H L^-T, retaining both inputs for the residual.
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d.l, d.s, bytes, cudaMemcpyDeviceToDevice, stream));
    double* matrix = n <= 32 ? d.a : d.c;
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(matrix, d.h, bytes, cudaMemcpyDeviceToDevice, stream));
    DFTB_CHECK(cusolverDnDpotrfBatched(d.solver, CUBLAS_FILL_MODE_LOWER, n,
                                       d.factor.data().get(), n, status + 1,
                                       1));
    const double one = 1, zero = 0, two = 2;
    auto solve = [&](double* x, cublasSideMode_t side, cublasOperation_t op) {
        DFTB_CHECK(cublasDtrsm(d.blas, side, CUBLAS_FILL_MODE_LOWER, op,
                               CUBLAS_DIAG_NON_UNIT, n, n, &one, d.l, n, x, n));
    };
    solve(matrix, CUBLAS_SIDE_LEFT, CUBLAS_OP_N);
    solve(matrix, CUBLAS_SIDE_RIGHT, CUBLAS_OP_T);
    double* c = d.a;
    if (n <= 32) {
        DFTB_CHECK(cusolverDnDsyevjBatched(
            d.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, d.a,
            n, d.eps, d.work.data().get(), d.lwork, status + 2, d.params, 1));
    } else {
        double* factors = d.work.data().get();
        int *pending = status + 3, *info = status + 2;
        void* args[] = {&d.c, &d.p, &factors, &n, &pending, &info};
        ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(
            blocked_jacobi, d.jacobi_blocks, threads, args, 0, stream));
        order_eigenpairs<<<n, threads, 0, stream>>>(n, d.c, d.p, d.eps, c);
    }
    solve(c, CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
    auto product = [&](cublasOperation_t left, cublasOperation_t right,
                       int cols, int k, const double* alpha, double* x,
                       double* y, double* z) {
        DFTB_CHECK(cublasDgemm(d.blas, left, right, n, cols, k, alpha, x, n, y,
                               n, &zero, z, n));
    };
    product(CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, d.h, c, d.p);
    product(CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, d.s, c, d.w);
    product(CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, c, d.w, d.l);
    check_solution<<<(n * n + 127) / 128, 128, 0, stream>>>(
        n, d.occ, d.eps, d.p, d.w, d.l, d.terms + m * m, status);
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(d.scratch.data().get(), d.bytes,
                                          d.terms, d.energy, m * m + d.occ,
                                          stream));
    if (!ctx.forces_requested) {
        product(CUBLAS_OP_N, CUBLAS_OP_T, n, d.occ, &two, c, c, d.p);
    } else {
        // Reuse the metric and the unused eigenvector buffer after validation.
        Dftb0Density density{n, d.occ, c, d.eps};
        double* r = d.c;
        int blocks = (n * d.occ + 127) / 128;
        auto columns = d.columns.data().get();
        active_columns<<<(n + row_tile - 1) / row_tile, threads, 0, stream>>>(
            n, d.h, d.s, columns);
        dim3 grid((n + threads - 1) / threads, d.occ);
        residual<<<grid, threads, 0, stream>>>(density, d.h, d.s, d.l, d.scaled,
                                               r, columns);
        correction<<<blocks, 128, 0, stream>>>(density, d.l, d.scaled, r, d.p,
                                               d.w);
        product(CUBLAS_OP_N, CUBLAS_OP_N, d.occ, n, &one, c, d.p, d.l);
        product(CUBLAS_OP_N, CUBLAS_OP_N, d.occ, n, &one, c, d.w, d.scaled);
        contract<<<(n * n + 127) / 128, 128, 0, stream>>>(
            density, d.l, d.scaled, d.p, d.w, needed);
        pairs<true><<<tiles, 128, 0, stream>>>(f.atoms, ctx.runtime.host_box, m,
                                               sites, tables, data, n, d.p, d.w,
                                               nullptr, bonds, status, nullptr);
    }
    observables<<<m, 128, 0, stream>>>(m, sites, n, d.p, d.s,
                                       ctx.forces_requested ? bonds : nullptr,
                                       d.q, d.force.data().get(), status);
    publish<<<blocks, 128, 0, stream>>>(
        f.atoms, f.force_fault, ctx.energy_requested ? f.scalars : nullptr, m,
        d.energy, d.q, ctx.forces_requested ? d.force.data().get() : nullptr,
        status);
    ATV_CUDA_CHECK(cudaGetLastError());
}
#undef DFTB_CHECK

void DFTB0::on_retrieve(const BuildContext&) {
    auto& d = *work_;
    int error;
    ATV_CUDA_CHECK(cudaMemcpy(&error, d.status.data().get(), sizeof(int),
                              cudaMemcpyDeviceToHost));
    if (error == 1)
        throw std::invalid_argument(
            "CUDA DFTB0: invalid geometry or changed species");
    if (error == 2)
        throw std::runtime_error("CUDA DFTB0: generalized eigensolver failed "
                                 "convergence or metric check");
    double e;
    ATV_CUDA_CHECK(
        cudaMemcpy(&e, d.energy, sizeof(double), cudaMemcpyDeviceToHost));
    if (error || !std::isfinite(e))
        throw std::runtime_error("CUDA DFTB0: non-finite result");
    charges_.resize(d.count);
    ATV_CUDA_CHECK(cudaMemcpy(charges_.data(), d.q, d.count * sizeof(double),
                              cudaMemcpyDeviceToHost));
    // The single-precision device Frame truncates forces to a fixed-point
    // grid. Preserve the solver output for standalone electronic retrieval
    // while attached methods still add to the shared Frame accumulator.
    if (!standalone_forces_.empty()) {
        static_assert(sizeof(Bond) == 3 * sizeof(double));
        ATV_CUDA_CHECK(cudaMemcpy(standalone_forces_.data(),
                                  d.force.data().get(), d.count * sizeof(Bond),
                                  cudaMemcpyDeviceToHost));
    }
    energy_ = e;
}

void DFTB0::evaluate(cpu::Frame& frame, bool forces) {
    if (units::has_frame_units(frame)
        && units::frame_profile(frame) != "metal") {
        units::evaluate_in(frame, "metal", [&](cpu::Frame& native) {
            evaluate(native, forces);
        });
        return;
    }
    Evaluate eval(forces, false);
    eval.set_units("metal");
    eval.on(ATV::evaluate::Phase::evaluate).add_ref(*this);
    eval.build();
    // Evaluate retrieves before on_retrieve can throw. Commit only validated
    // results, leaving the caller's geometry and other energy terms intact.
    auto staged = frame;
    if constexpr (sizeof(mixed_t) == sizeof(float))
        if (forces)
            standalone_forces_.resize(3 * frame.nlocal());
    try {
        eval.run(staged);
    } catch (...) {
        standalone_forces_.clear();
        throw;
    }
    frame.meta.get(kEnergy) = staged.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = energy_;
    std::copy(charges_.begin(), charges_.end(),
              frame.span(kAtom_charge).data());
    if (!standalone_forces_.empty()) {
        for (int i = 0; i < frame.nlocal(); ++i) {
            frame.span(kAtom_fx)[i] = standalone_forces_[3 * i];
            frame.span(kAtom_fy)[i] = standalone_forces_[3 * i + 1];
            frame.span(kAtom_fz)[i] = standalone_forces_[3 * i + 2];
        }
        standalone_forces_.clear();
    } else if (forces)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::copy_n(staged.span(key).data(), frame.nlocal(),
                        frame.span(key).data());
}
void DFTB0::run(cpu::Frame& frame) { evaluate(frame, false); }
void DFTB0::run(const cpu::Frame& frame) {
    auto copy = frame;
    evaluate(copy, false);
}
void DFTB0::forces(cpu::Frame& frame) { evaluate(frame, true); }
} // namespace ATV::cuda::semiempirical
