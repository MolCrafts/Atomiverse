/// @file cuda/scf/hermite_integrals.cu
/// @brief McMurchie–Davidson shell tiles, including direct RHF derivatives.
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include "cublas_dispatch.cuh"
#include <algorithm>
#include <limits>

namespace ATV::cuda::scf::internal {
namespace {
constexpr int threads = 128;
constexpr int order = 4 * cpu::scf::kMaxLOrbital + 1;
static_assert(order == 17);
struct Shell {
    int l, atom, count, offset, cart, ao, nc, ns, shape;
};
struct Power {
    int v[3];
};
struct Tile {
    int shell[4], slot[4], multiplicity;
};
struct Basis {
    Shell* shells;
    Power *powers, *simplex;
    const double *alpha, *coeff, *pos;
    const int* z;
    double *transform, *p, *w;
    int nc, n, atoms;
};

__host__ __device__ constexpr int size_through(int l) {
    return (l + 1) * (l + 2) * (l + 3) / 6;
}
__device__ int index3(int x, int y, int z) {
    return size_through(x + y + z - 1) + (y + z) * (y + z + 1) / 2 + z;
}

// Decode the two nested lower triangles without enumerating shell lists.
__device__ void triangular(int index, int& row, int& col) {
    row = int((sqrt(8.0 * index + 1) - 1) * 0.5);
    col = index - row * (row + 1) / 2;
}

__device__ Tile quartet(int index) {
    int ab, cd;
    triangular(index, ab, cd);
    Tile t{};
    auto* h = t.shell;
    triangular(ab, h[0], h[1]);
    triangular(cd, h[2], h[3]);
    t.multiplicity =
        (h[0] == h[1] ? 1 : 2) * (h[2] == h[3] ? 1 : 2) * (ab == cd ? 1 : 2);
    return t;
}

using SortKey = unsigned long long;
__global__ void group_quartets(const Shell* shells, int count, SortKey* keys) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    Tile t = quartet(index);
    // Each shape has a representative shell number below 215.
    SortKey key = 0;
    for (int id : t.shell)
        key = (key << 8) | shells[id].shape;
    keys[index] = (key << 32) | unsigned(index);
}

constexpr int primitive_batch = 16;
template <bool assign>
__global__ void descriptors(Basis b, int np, int nq, const SortKey* keys,
                            Tile* pairs, Tile* quartets, int* offsets,
                            SortKey* ends) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= np + nq)
        return;
    bool pair = index < np;
    Tile& t = pair ? pairs[index] : quartets[index - np];
    if constexpr (!assign) {
        if (pair) {
            t = Tile{};
            triangular(index / b.atoms, t.shell[0], t.shell[1]);
            t.shell[2] = index % b.atoms;
        } else {
            t = quartet(int(unsigned(keys[index - np])));
            int size = 1;
            SortKey primitives = 1;
            for (int id : t.shell) {
                size *= b.shells[id].nc;
                primitives *= b.shells[id].count;
            }
            ends[index - np] =
                ((size + threads - 1) / threads)
                * ((primitives + primitive_batch - 1) / primitive_batch);
        }
    }
    for (int i = 0; i < (pair ? 3 : 4); ++i) {
        int atom = pair && i == 2 ? t.shell[i] : b.shells[t.shell[i]].atom;
        if constexpr (assign)
            t.slot[i] = atomicAdd(offsets + atom, 1);
        else
            atomicAdd(offsets + atom + 1, 1);
    }
}

// E excludes the common Gaussian product exponential. The two extra
// ket powers serve the kinetic operator, the bra raise its derivative.
using Axis = double[6][7][12];
struct Recurrence {
    Axis e[2][3];
    double layer[2][size_through(order)], boys[order + 1];
};

struct Product {
    double p, center[3], factor;
    __device__ Product(const Basis& b, Shell a, Shell c, int i, int j, Axis* e,
                       bool kinetic) {
        double x = b.alpha[i], y = b.alpha[j];
        p = x + y;
        double r2 = 0;
        for (int d = 0; d < 3; d++) {
            double A = b.pos[3 * a.atom + d], B = b.pos[3 * c.atom + d];
            center[d] = (x * A + y * B) / p;
            r2 += (A - B) * (A - B);
        }
        factor = b.coeff[i] * b.coeff[j] * exp(-x * y * r2 / p);
        int ni = a.l + 2, nj = c.l + (kinetic ? 3 : 2);
        for (int t = threadIdx.x; t < 3 * ni * nj; t += blockDim.x) {
            int d = t / (ni * nj), u = t / nj % ni, v = t % nj;
            double* row = e[d][u][v];
            row[0] = 1;
            for (int l = 0; l < u + v; l++) {
                double shift =
                    center[d] - b.pos[3 * (l < u ? a.atom : c.atom) + d];
                double prev = 0;
                row[l + 1] = 0;
                for (int k = 0; k <= l + 1; k++) {
                    double cur = row[k];
                    row[k] = shift * cur + prev / (2 * p)
                             + (k <= l ? (k + 1) * row[k + 1] : 0);
                    prev = cur;
                }
            }
        }
    }
};

// Roll the Boys order down. Within one layer all Cartesian triples
// depend exclusively on the preceding layer.
__device__ const double* coulomb(Recurrence& r, const Power* triples, int l,
                                 double rho, const double* p, const double* q) {
    double delta[3], rr = 0;
    for (int d = 0; d < 3; d++) {
        delta[d] = p[d] - q[d];
        rr += delta[d] * delta[d];
    }
    if (threadIdx.x == 0) {
        boys_sequence(l, rho * rr, r.boys);
        double scale = 1;
        for (int m = 0; m <= l; m++) {
            r.boys[m] *= scale;
            scale *= -2 * rho;
        }
    }
    __syncthreads();
    for (int m = l; m >= 0; m--) {
        double* dst = r.layer[m & 1];
        const double* src = r.layer[1 - (m & 1)];
        if (threadIdx.x == 0)
            dst[0] = r.boys[m];
        for (int k = threadIdx.x + 1; k < size_through(l - m);
             k += blockDim.x) {
            Power a = triples[k];
            int d = a.v[0] ? 0 : (a.v[1] ? 1 : 2);
            int t = --a.v[d];
            double value = delta[d] * src[index3(a.v[0], a.v[1], a.v[2])];
            if (t) {
                --a.v[d];
                value += t * src[index3(a.v[0], a.v[1], a.v[2])];
            }
            dst[k] = value;
        }
        __syncthreads();
    }
    return r.layer[0];
}

struct HermitePair {
    const double* e[3];
    int end[3];
    __device__ HermitePair(const Axis* axes, Power a, Power b) {
        for (int d = 0; d < 3; d++) {
            e[d] = axes[d][a.v[d]][b.v[d]];
            end[d] = a.v[d] + b.v[d];
        }
    }
    __device__ double sum(const double* r, int x = 0, int y = 0,
                          int z = 0) const {
        double value = 0;
        for (int i = 0; i <= end[0]; i++)
            for (int j = 0; j <= end[1]; j++) {
                double xy = e[0][i] * e[1][j];
                if (xy == 0)
                    continue;
                double line = 0;
                for (int k = 0; k <= end[2]; k++)
                    line += e[2][k] * r[index3(i + x, j + y, k + z)];
                value += xy * line;
            }
        return value;
    }
};

__device__ double eri(const Recurrence& rec, const Power* a) {
    HermitePair ab(rec.e[0], a[0], a[1]), cd(rec.e[1], a[2], a[3]);
    double value = 0;
    for (int x = 0; x <= cd.end[0]; x++)
        for (int y = 0; y <= cd.end[1]; y++)
            for (int z = 0; z <= cd.end[2]; z++) {
                double c = cd.e[0][x] * cd.e[1][y] * cd.e[2][z];
                if (c != 0)
                    value += ((x + y + z) & 1 ? -c : c)
                             * ab.sum(rec.layer[0], x, y, z);
            }
    return value;
}

struct FreeElectron {
    double s, t;
};
__device__ FreeElectron free_electron(const Axis* e, Power a, Power b,
                                      double beta) {
    double s = 1, t = 0;
    for (int d = 0; d < 3; d++) {
        int j = b.v[d];
        const auto& row = e[d][a.v[d]];
        double ov = row[j][0];
        double ke = beta * (2 * j + 1) * ov - 2 * beta * beta * row[j + 2][0];
        if (j >= 2)
            ke -= 0.5 * j * (j - 1) * row[j - 2][0];
        t = t * ov + s * ke;
        s *= ov;
    }
    return {s, t};
}

using Reduce = cub::BlockReduce<double, threads>;
// Slots for a tile are unique, sorted by original center at build.
// The operator (or fourth ERI center) moves with its nucleus.
template <int N>
__device__ void publish(const Tile& tile, double (&g)[N][3], double* partial,
                        int stride, Reduce::TempStorage& tmp) {
    for (int d = 0; d < 3; d++) {
        double last = 0;
        for (int i = 0; i < N; i++) {
            double sum = Reduce(tmp).Sum(g[i][d]);
            if (threadIdx.x == 0) {
                double* dst = partial
                              + HermiteIntegrals::derivative_index(
                                  d, stride, tile.slot[i]);
                if constexpr (N == 3)
                    atomicAdd(dst, sum);
                else
                    *dst = sum;
                last -= sum;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            double* dst =
                partial
                + HermiteIntegrals::derivative_index(d, stride, tile.slot[N]);
            if constexpr (N == 3)
                atomicAdd(dst, last);
            else
                *dst = last;
        }
    }
}

template <bool derivative>
__global__ void pairs(Basis b, const Tile* tiles, double* s, double* t,
                      double* v, double* partial, int stride) {
    __shared__ Recurrence rec;
    __shared__ Reduce::TempStorage tmp;
    Tile tile = tiles[derivative ? blockIdx.x : blockIdx.x * b.atoms];
    Shell a = b.shells[tile.shell[0]], c = b.shells[tile.shell[1]];
    int first = derivative ? tile.shell[2] : 0;
    double g[2][3] = {};
    for (int i = a.offset; i < a.offset + a.count; i++)
        for (int j = c.offset; j < c.offset + c.count; j++) {
            Product ab(b, a, c, i, j, rec.e[0], true);
            double pref = ab.factor * pow(M_PI / ab.p, 1.5);
            for (int atom = first; atom < (derivative ? first + 1 : b.atoms);
                 atom++) {
                auto r = coulomb(rec, b.simplex, a.l + c.l + derivative, ab.p,
                                 ab.center, b.pos + 3 * atom);
                double nuc = -2 * M_PI * b.z[atom] * ab.factor / ab.p;
                for (int k = threadIdx.x; k < a.nc * c.nc; k += blockDim.x) {
                    int u = a.cart + k % a.nc, w = c.cart + k / a.nc;
                    if (tile.shell[0] == tile.shell[1] && u < w)
                        continue;
                    int ix = u + b.nc * w, iy = w + b.nc * u;
                    Power aa = b.powers[u], cc = b.powers[w];
                    if constexpr (!derivative) {
                        if (atom == 0) {
                            auto st =
                                free_electron(rec.e[0], aa, cc, b.alpha[j]);
                            s[iy] = s[ix] += pref * st.s;
                            t[iy] = t[ix] += pref * st.t;
                        }
                        v[iy] = v[ix] +=
                            nuc * HermitePair(rec.e[0], aa, cc).sum(r);
                    } else {
                        double weight = u == w ? 1 : 2;
                        for (int d = 0; d < 3; d++) {
                            for (int center = 0; center < 2; center++) {
                                int& l = center ? cc.v[d] : aa.v[d];
                                int original = l;
                                for (int sign = 1; sign >= -1; sign -= 2) {
                                    if (sign < 0 && !original)
                                        continue;
                                    l = original + sign;
                                    double factor =
                                        weight
                                        * (sign > 0
                                               ? 2 * b.alpha[center ? j : i]
                                               : -original);
                                    g[center][d] +=
                                        factor * b.p[ix] * nuc
                                        * HermitePair(rec.e[0], aa, cc).sum(r);
                                    if (atom == 0 && center == 0) {
                                        auto st = free_electron(rec.e[0], aa,
                                                                cc, b.alpha[j]);
                                        double free_grad =
                                            factor * pref
                                            * (b.p[ix] * st.t - b.w[ix] * st.s);
                                        g[0][d] += free_grad;
                                        g[1][d] -= free_grad;
                                    }
                                }
                                l = original;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    if constexpr (derivative)
        publish(tile, g, partial, stride, tmp);
}

// Normalize each column in its shell metric, including contraction norms.
__global__ void normalize(Basis b, const double* s) {
    Shell a = b.shells[blockIdx.x];
    int j = threadIdx.x;
    if (j >= a.ns)
        return;
    double* col = b.transform + a.cart + (a.ao + j) * b.nc;
    const double* block = s + a.cart * (b.nc + 1);
    for (int i = 0; i < a.nc; i++)
        col[i] /= sqrt(block[i * (b.nc + 1)]);
    double norm = 0;
    for (int i = 0; i < a.nc; i++)
        for (int k = 0; k < a.nc; k++)
            norm += col[i] * block[i + b.nc * k] * col[k];
    for (int i = 0; i < a.nc; i++)
        col[i] /= sqrt(norm);
}

// Compress one shell index at a time, then scatter only distinct shell
// permutations. Equal shell indices already span both AO orders.
__device__ void scatter(Basis b, const Tile& tile, const Shell* sh, int size,
                        double* src, double* dst, double* out) {
    int stride = 1;
    for (int d = 0; d < 4; d++) {
        Shell h = sh[d];
        if (b.transform) {
            size = size / h.nc * h.ns;
            for (int k = threadIdx.x; k < size; k += blockDim.x) {
                int j = k / stride % h.ns;
                int start = k % stride + stride * h.nc * (k / (stride * h.ns));
                const double* col = b.transform + h.cart + b.nc * (h.ao + j);
                double value = 0;
                for (int i = 0; i < h.nc; i++)
                    value += src[start + i * stride] * col[i];
                dst[k] = value;
            }
            __syncthreads();
            double* old = src;
            src = dst;
            dst = old;
        }
        stride *= h.ns;
    }
    for (int k = threadIdx.x; k < size; k += blockDim.x) {
        int idx[4], rem = k;
        for (int d = 0; d < 4; d++) {
            idx[d] = sh[d].ao + rem % sh[d].ns;
            rem /= sh[d].ns;
        }
        const int* id = tile.shell;
        for (int x = 0; x <= int(id[0] != id[1]); x++)
            for (int y = 0; y <= int(id[2] != id[3]); y++) {
                int ab = idx[x] + b.n * idx[1 - x],
                    cd = idx[2 + y] + b.n * idx[3 - y];
                out[ab + b.n * b.n * cd] = src[k];
                if (id[0] != id[2] || id[1] != id[3])
                    out[cd + b.n * b.n * ab] = src[k];
            }
    }
}

template <bool derivative>
__global__ void quartets(Basis b, const Tile* tiles, int count, double* eri_out,
                         double* scratch, int capacity, double* partial,
                         int stride, const SortKey* ends = nullptr) {
    __shared__ Recurrence rec;
    __shared__ Reduce::TempStorage tmp;
    const SortKey tasks = derivative ? ends[count - 1] : SortKey(count);
    for (SortKey batch = blockIdx.x; batch < tasks; batch += gridDim.x) {
        int task = 0;
        SortKey local = 0;
        if constexpr (derivative) {
            int end = count;
            while (task < end) {
                int mid = task + (end - task) / 2;
                if (ends[mid] <= batch)
                    task = mid + 1;
                else
                    end = mid;
            }
            local = batch - (task ? ends[task - 1] : 0);
        } else
            task = int(batch);
        Tile tile = tiles[task];
        Shell sh[4];
        int l = derivative, size = 1;
        for (int h = 0; h < 4; h++) {
            sh[h] = b.shells[tile.shell[h]];
            l += sh[h].l;
            size *= sh[h].nc;
        }
        // Moving all four centers together leaves the integral invariant.
        if constexpr (derivative) {
            if (sh[0].atom == sh[1].atom && sh[0].atom == sh[2].atom
                && sh[0].atom == sh[3].atom) {
                continue;
            }
        }
        double* buf =
            derivative ? nullptr : scratch + 2 * capacity * blockIdx.x;
        if constexpr (!derivative)
            for (int k = threadIdx.x; k < size; k += blockDim.x)
                buf[k] = 0;
        double g[3][3] = {};
        const int chunks = (size + threads - 1) / threads;
        const int start = derivative ? int(local % chunks) * threads : 0;
        const int stop = derivative ? min(size, start + threads) : size;
        const SortKey first =
            derivative ? (local / chunks) * primitive_batch : 0;
        SortKey limit =
            SortKey(sh[0].count) * sh[1].count * sh[2].count * sh[3].count;
        if (derivative && limit > first + primitive_batch)
            limit = first + primitive_batch;
        for (SortKey p = first; p < limit; ++p) {
            SortKey q = p;
            int n = sh[3].offset + q % sh[3].count;
            q /= sh[3].count;
            int m = sh[2].offset + q % sh[2].count;
            q /= sh[2].count;
            int j = sh[1].offset + q % sh[1].count;
            int i = sh[0].offset + q / sh[1].count;
            Product ab(b, sh[0], sh[1], i, j, rec.e[0], false);
            Product cd(b, sh[2], sh[3], m, n, rec.e[1], false);
            double pq = ab.p * cd.p, sum = ab.p + cd.p;
            coulomb(rec, b.simplex, l, pq / sum, ab.center, cd.center);
            double pref =
                2 * M_PI * M_PI * sqrt(M_PI / sum) * ab.factor * cd.factor / pq;
            for (int k = start + threadIdx.x; k < stop; k += blockDim.x) {
                Power a[4];
                int ix[4], rem = k;
                for (int h = 0; h < 4; h++) {
                    ix[h] = sh[h].cart + rem % sh[h].nc;
                    a[h] = b.powers[ix[h]];
                    rem /= sh[h].nc;
                }
                if constexpr (!derivative) {
                    buf[k] += pref * eri(rec, a);
                } else {
                    // Average exchange over both ket orders before
                    // multiplying by the shell orbit size.
                    auto P = [&](int u, int v) {
                        return b.p[ix[u] + ix[v] * b.nc];
                    };
                    double weight =
                        0.5 * tile.multiplicity * pref
                        * (P(0, 1) * P(2, 3)
                           - 0.25 * (P(0, 2) * P(1, 3) + P(0, 3) * P(1, 2)));
                    if (weight == 0)
                        continue;
                    int prim[3] = {i, j, m};
                    for (int h = 0; h < 3; h++)
                        // Its opposite contribution goes to the same atom.
                        if (sh[h].atom != sh[3].atom)
                            for (int d = 0; d < 3; d++) {
                                int& power = a[h].v[d];
                                int old = power++;
                                double grad =
                                    2 * b.alpha[prim[h]] * eri(rec, a);
                                if (old) {
                                    power = old - 1;
                                    grad -= old * eri(rec, a);
                                }
                                power = old;
                                g[h][d] += weight * grad;
                            }
                }
            }
            __syncthreads();
        }
        if constexpr (derivative)
            publish(tile, g, partial, stride, tmp);
        else
            scatter(b, tile, sh, size, buf, buf + capacity, eri_out);
        __syncthreads();
    }
}

__global__ void finish(Basis b, double* force) {
    int a = blockIdx.x, d = threadIdx.x;
    int ix = d * b.atoms + a;
    double grad = force[ix];
    for (int j = 0; j < b.atoms; j++) {
        if (a == j)
            continue;
        double rr = 0;
        for (int k = 0; k < 3; k++) {
            double r = b.pos[3 * a + k] - b.pos[3 * j + k];
            rr += r * r;
        }
        grad -= b.z[a] * b.z[j] * (b.pos[3 * a + d] - b.pos[3 * j + d])
                / (rr * sqrt(rr));
    }
    force[ix] = -grad * units::kHartreePerBohrInEvPerAngstrom;
}

void transform(cublasHandle_t handle, Basis b, double* temp, const double* src,
               double* dst, bool density) {
    int m = density ? b.nc : b.n, k = density ? b.n : b.nc;
    double one = 1, zero = 0;
    auto left = density ? CUBLAS_OP_N : CUBLAS_OP_T,
         right = density ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (detail::gemm(handle, left, CUBLAS_OP_N, m, k, k, &one, b.transform,
                     b.nc, src, k, &zero, temp, m)
            != CUBLAS_STATUS_SUCCESS
        || detail::gemm(handle, CUBLAS_OP_N, right, m, m, k, &one, temp, m,
                        b.transform, b.nc, &zero, dst, m)
               != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RHF shell transform failed");
}
} // namespace

struct HermiteIntegrals::Storage {
    Basis b{};
    cublasHandle_t handle{};
    Tile *pair, *quartet;
    SortKey* ends;
    int np, nq, capacity, blocks, stride, *offsets;
    double *scratch, *temp, *partial;
    void* reduction = nullptr;
    size_t bytes = 0;
    std::vector<void*> allocations;
    ~Storage() {
        for (auto ptr : allocations)
            cudaFree(ptr);
    }
    template <class T>
    void allocate(T*& ptr, size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("RHF tile allocation too large");
        ATV_CUDA_CHECK(device_malloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
    }
    template <class T>
    void upload(T*& ptr, const std::vector<T>& v, cudaStream_t stream) {
        allocate(ptr, v.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
    }
};

HermiteIntegrals::HermiteIntegrals() : data_(std::make_unique<Storage>()) {}
HermiteIntegrals::~HermiteIntegrals() = default;

void HermiteIntegrals::build(SCFWorkspace& ws, const std::vector<int>& angular,
                             const std::vector<int>& atoms,
                             const std::vector<int>& count,
                             const std::vector<int>& offset, bool spherical,
                             void* handle, double* kinetic, double* attraction,
                             cudaStream_t stream) {
    auto& s = *data_;
    s.handle = static_cast<cublasHandle_t>(handle);
    auto& b = s.b;
    b.n = ws.n;
    b.atoms = ws.natm;
    b.pos = ws.d_atom_pos;
    b.z = ws.d_atom_Z;
    b.alpha = ws.d_shell_alpha;
    b.coeff = ws.d_shell_coeff;
    std::vector<Shell> shells;
    std::vector<Power> powers, triples;
    for (int l = 0; l <= order; l++) {
        int components[(order + 1) * (order + 2) / 2][3];
        cpu::scf::fill_cart_comps(l, components);
        for (int j = 0; j < cpu::scf::n_cart_of(l); j++)
            triples.push_back(
                {components[j][0], components[j][1], components[j][2]});
    }
    int ao = 0, max_nc = 0;
    for (int i = 0; i < ws.n_shells; i++) {
        int l = angular[i], nc = cpu::scf::n_cart_of(l),
            ns = spherical ? 2 * l + 1 : nc;
        int shape = i;
        for (const auto& h : shells)
            if (h.l == l && h.count == count[i]) {
                shape = h.shape;
                break;
            }
        shells.push_back(
            {l, atoms[i], count[i], offset[i], b.nc, ao, nc, ns, shape});
        // Each degree in the simplex already follows the AO ordering.
        const auto first = triples.begin() + size_through(l - 1);
        powers.insert(powers.end(), first, first + nc);
        b.nc += nc;
        ao += ns;
        max_nc = std::max(max_nc, nc);
    }
    s.upload(ws.d_nprim, count, stream);
    s.upload(ws.d_prim_off, offset, stream);
    s.upload(b.shells, shells, stream);
    s.upload(b.powers, powers, stream);
    s.upload(b.simplex, triples, stream);
    size_t pairs_count = size_t(ws.n_shells) * (ws.n_shells + 1) / 2;
    size_t total = pairs_count * (pairs_count + 1) / 2;
    size_t slots = 3 * pairs_count * b.atoms + 4 * total;
    if (slots > std::numeric_limits<int>::max())
        throw std::overflow_error(
            "RHF derivative offsets for one axis exceed signed int");
    s.stride = slots;
    s.np = pairs_count * b.atoms;
    s.nq = total;
    s.allocate(s.pair, s.np);
    s.allocate(s.quartet, s.nq);
    s.allocate(s.offsets, b.atoms + 1);
    s.allocate(s.ends, s.nq);
    int* next;
    s.allocate(next, b.atoms + 1);
    SortKey *keys, *sorted;
    s.allocate(keys, total);
    s.allocate(sorted, total);
    size_t sort_bytes = 0, atom_bytes = 0, batch_bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, sort_bytes, keys, sorted, s.nq, 32, 64, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, atom_bytes, s.offsets, s.offsets, b.atoms + 1, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, batch_bytes, s.ends,
                                                 s.ends, s.nq, stream));
    unsigned char* workspace;
    s.allocate(workspace, std::max({sort_bytes, atom_bytes, batch_bytes}));
    group_quartets<<<grid_size(s.nq, threads), threads, 0, stream>>>(
        b.shells, s.nq, keys);
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        workspace, sort_bytes, keys, sorted, s.nq, 32, 64, stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.offsets, 0, (b.atoms + 1) * sizeof(int), stream));
    int blocks = grid_size(s.np + s.nq, threads);
    descriptors<false><<<blocks, threads, 0, stream>>>(
        b, s.np, s.nq, sorted, s.pair, s.quartet, s.offsets, s.ends);
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        workspace, atom_bytes, s.offsets, s.offsets, b.atoms + 1, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace, batch_bytes, s.ends,
                                                 s.ends, s.nq, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(next, s.offsets, b.atoms * sizeof(int),
                                   cudaMemcpyDeviceToDevice, stream));
    descriptors<true><<<blocks, threads, 0, stream>>>(
        b, s.np, s.nq, sorted, s.pair, s.quartet, next, s.ends);
    s.capacity = max_nc * max_nc * max_nc * max_nc;
    s.blocks = std::min(512, s.nq);
    s.allocate(s.scratch, size_t(2) * s.capacity * s.blocks);
    s.allocate(s.partial, 3 * slots);
    ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(
        nullptr, s.bytes, s.partial, ws.d_gradient, b.atoms, s.offsets,
        s.offsets + 1, stream));
    unsigned char* tmp;
    s.allocate(tmp, std::max(size_t(1), s.bytes));
    s.reduction = tmp;

    size_t nn = size_t(b.nc) * b.nc;
    double* matrices;
    s.allocate(matrices, 3 * nn);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(matrices, 0, 3 * nn * sizeof(double), stream));
    pairs<false><<<pairs_count, threads, 0, stream>>>(
        b, s.pair, matrices, matrices + nn, matrices + 2 * nn, nullptr, 0);
    ATV_CUDA_CHECK(cudaGetLastError());
    double* output[] = {ws.S, kinetic, attraction};
    if (spherical) {
        cpu::scf::internal::CartToSph tables;
        std::vector<double> transform_data(b.nc * b.n);
        for (auto h : shells) {
            const auto& block = tables.block(h.l);
            for (int j = 0; j < h.ns; j++)
                for (int i = 0; i < h.nc; i++)
                    transform_data[h.cart + i + (h.ao + j) * b.nc] =
                        block(i, j);
        }
        s.upload(b.transform, transform_data, stream);
        ws.d_c2s = b.transform;
        normalize<<<ws.n_shells, 16, 0, stream>>>(b, matrices);
        s.allocate(s.temp, nn);
        s.allocate(b.p, nn);
        s.allocate(b.w, nn);
        for (int i = 0; i < 3; i++)
            transform(s.handle, b, s.temp, matrices + i * nn, output[i], false);
    } else {
        b.p = ws.P;
        b.w = ws.d_W;
        for (int i = 0; i < 3; i++)
            ATV_CUDA_CHECK(cudaMemcpyAsync(output[i], matrices + i * nn,
                                           nn * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream));
    }
    quartets<false><<<s.blocks, threads, 0, stream>>>(
        b, s.quartet, s.nq, ws.ERI, s.scratch, s.capacity, nullptr, 0);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HermiteIntegrals::forces(const SCFWorkspace& ws,
                              cudaStream_t stream) const {
    auto& s = *data_;
    auto b = s.b;
    if (b.transform) {
        transform(s.handle, b, s.temp, ws.P, b.p, true);
        transform(s.handle, b, s.temp, ws.d_W, b.w, true);
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(s.partial, 0,
                                   3ull * s.stride * sizeof(double), stream));
    pairs<true><<<s.np, threads, 0, stream>>>(b, s.pair, nullptr, nullptr,
                                              nullptr, s.partial, s.stride);
    quartets<true><<<4096, threads, 0, stream>>>(b, s.quartet, s.nq, ws.ERI,
                                                 s.scratch, s.capacity,
                                                 s.partial, s.stride, s.ends);
    ATV_CUDA_CHECK(cudaGetLastError());
    for (int d = 0; d < 3; d++)
        ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(
            s.reduction, s.bytes, s.partial + derivative_index(d, s.stride, 0),
            ws.d_gradient + d * b.atoms, b.atoms, s.offsets, s.offsets + 1,
            stream));
    finish<<<b.atoms, 3, 0, stream>>>(b, ws.d_gradient);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::scf::internal
