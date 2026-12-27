/// @file cuda/scf/hermite_integrals.cu
/// @brief McMurchie–Davidson shell tiles, including direct RHF derivatives.
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include "cublas_dispatch.cuh"
#include "internal/esp_fit.cuh"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace ATV::cuda::scf::internal {
namespace {
constexpr int threads = 128;
constexpr int order = 4 * cpu::scf::kMaxLOrbital + 1;
static_assert(order == 17);
struct Shell {
    int l, atom, count, offset, cart, ao, nc, ns;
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
                partial[HermiteIntegrals::derivative_index(d, stride,
                                                           tile.slot[i])] = sum;
                last -= sum;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0)
            partial[HermiteIntegrals::derivative_index(d, stride,
                                                       tile.slot[N])] = last;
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
                         int stride) {
    __shared__ Recurrence rec;
    __shared__ Reduce::TempStorage tmp;
    for (int task = blockIdx.x; task < count; task += gridDim.x) {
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
                if (threadIdx.x < 12)
                    partial[HermiteIntegrals::derivative_index(
                        threadIdx.x / 4, stride, tile.slot[threadIdx.x % 4])] =
                        0;
                continue;
            }
        }
        double* buf =
            derivative ? nullptr : scratch + 2 * capacity * blockIdx.x;
        if constexpr (!derivative)
            for (int k = threadIdx.x; k < size; k += blockDim.x)
                buf[k] = 0;
        double g[3][3] = {};
        for (int i = sh[0].offset; i < sh[0].offset + sh[0].count; i++)
            for (int j = sh[1].offset; j < sh[1].offset + sh[1].count; j++) {
                Product ab(b, sh[0], sh[1], i, j, rec.e[0], false);
                for (int m = sh[2].offset; m < sh[2].offset + sh[2].count; m++)
                    for (int n = sh[3].offset; n < sh[3].offset + sh[3].count;
                         n++) {
                        Product cd(b, sh[2], sh[3], m, n, rec.e[1], false);
                        double pq = ab.p * cd.p, sum = ab.p + cd.p;
                        coulomb(rec, b.simplex, l, pq / sum, ab.center,
                                cd.center);
                        double pref = 2 * M_PI * M_PI * sqrt(M_PI / sum)
                                      * ab.factor * cd.factor / pq;
                        for (int k = threadIdx.x; k < size; k += blockDim.x) {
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
                                       - 0.25
                                             * (P(0, 2) * P(1, 3)
                                                + P(0, 3) * P(1, 2)));
                                if (weight == 0)
                                    continue;
                                int prim[3] = {i, j, m};
                                for (int h = 0; h < 3; h++)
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

namespace {
struct TileStorage {
    std::vector<void*> allocations;
    ~TileStorage() {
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

} // namespace
struct HermiteIntegrals::Storage : TileStorage {
    Basis b{};
    cublasHandle_t handle{};
    Tile *pair, *quartet;
    int np, nq, capacity, blocks, stride, *offsets;
    double *scratch, *temp, *partial;
    void* reduction = nullptr;
    size_t bytes = 0;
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
        shells.push_back({l, atoms[i], count[i], offset[i], b.nc, ao, nc, ns});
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
    std::vector<Tile> pair, quartet;
    size_t pairs_count = size_t(ws.n_shells) * (ws.n_shells + 1) / 2;
    size_t total = pairs_count * (pairs_count + 1) / 2;
    size_t slots = 3 * pairs_count * b.atoms + 4 * total;
    if (slots > std::numeric_limits<int>::max())
        throw std::overflow_error(
            "RHF derivative offsets for one axis exceed signed int");
    quartet.reserve(total);
    for (int i = 0; i < ws.n_shells; i++)
        for (int j = 0; j <= i; j++) {
            for (int atom = 0; atom < b.atoms; atom++)
                pair.push_back({{i, j, atom}});
            for (int k = 0; k <= i; k++)
                for (int l = 0; l <= (i == k ? j : k); l++) {
                    int mult = (i == j ? 1 : 2) * (k == l ? 1 : 2)
                               * (i == k && j == l ? 1 : 2);
                    quartet.push_back({{i, j, k, l}, {}, mult});
                }
        }
    auto shape = [&](const Tile& t) {
        std::array<int, 8> key{};
        for (int i = 0; i < 4; i++) {
            auto& h = shells[t.shell[i]];
            key[i] = h.l;
            key[i + 4] = h.count;
        }
        return key;
    };
    std::stable_sort(
        quartet.begin(), quartet.end(),
        [&](const Tile& a, const Tile& c) { return shape(a) < shape(c); });
    std::vector<int> offsets(b.atoms + 1);
    for (auto& t : pair)
        for (int i = 0; i < 3; i++)
            ++offsets[1 + (i == 2 ? t.shell[i] : atoms[t.shell[i]])];
    for (auto& t : quartet)
        for (int id : t.shell)
            ++offsets[1 + atoms[id]];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    for (auto& t : pair)
        for (int i = 0; i < 3; i++)
            t.slot[i] = next[i == 2 ? t.shell[i] : atoms[t.shell[i]]]++;
    for (auto& t : quartet)
        for (int i = 0; i < 4; i++)
            t.slot[i] = next[atoms[t.shell[i]]]++;
    s.stride = offsets.back();
    s.np = pair.size();
    s.nq = quartet.size();
    s.upload(s.pair, pair, stream);
    s.upload(s.quartet, quartet, stream);
    s.upload(s.offsets, offsets, stream);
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
    pairs<true><<<s.np, threads, 0, stream>>>(b, s.pair, nullptr, nullptr,
                                              nullptr, s.partial, s.stride);
    quartets<true><<<std::min(4096, s.nq), threads, 0, stream>>>(
        b, s.quartet, s.nq, ws.ERI, s.scratch, s.capacity, s.partial, s.stride);
    ATV_CUDA_CHECK(cudaGetLastError());
    for (int d = 0; d < 3; d++)
        ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(
            s.reduction, s.bytes, s.partial + derivative_index(d, s.stride, 0),
            ws.d_gradient + d * b.atoms, b.atoms, s.offsets, s.offsets + 1,
            stream));
    finish<<<b.atoms, 3, 0, stream>>>(b, ws.d_gradient);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// One Cartesian shell product, independent of the sampling grid.
struct EspPrimitive {
    Shell a, b;
    int i, j;
};

namespace {
constexpr int pair_tile = 16;

__global__ void esp_shells(SCFWorkspace w, Shell* shells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n_cart || w.d_ao_cart[i])
        return;
    int s = w.d_ao_shell[i], l = w.d_shell_L[s];
    shells[s] = {l,
                 w.d_shell_atom[s],
                 w.d_nprim ? w.d_nprim[s] : w.n_prim,
                 w.d_prim_off ? w.d_prim_off[s] : s * w.n_prim,
                 i,
                 0,
                 (l + 1) * (l + 2) / 2,
                 0};
}

// Count first, then scatter directly into angular groups. No host pair list.
__global__ void esp_groups(const Shell* shells, int n, int* counters,
                           EspPrimitive* pairs) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    int i = int((sqrt(8. * k + 1) - 1) * .5);
    Shell a = shells[i], b = shells[k - i * (i + 1) / 2];
    int first = atomicAdd(counters + a.l + b.l, a.count * b.count);
    if (pairs)
        for (int p = 0; p < a.count; ++p)
            for (int q = 0; q < b.count; ++q)
                pairs[first + p * b.count + q] = {a, b, a.offset + p,
                                                  b.offset + q};
}

__device__ Power esp_power(int l, int component) {
    int yz = int((sqrt(8. * component + 1) - 1) * .5);
    int z = component - yz * (yz + 1) / 2;
    return {l - yz, yz - z, z};
}

__global__ void contract_esp(Basis basis, const EspPrimitive* pairs,
                             double* data, int width) {
    __shared__ Axis axes[3];
    auto pair = pairs[blockIdx.x];
    Shell a = pair.a, b = pair.b;
    Product product(basis, a, b, pair.i, pair.j, axes, false);
    double* row = data + size_t(blockIdx.x) * width;
    if (threadIdx.x == 0) {
        row[0] = product.p;
        for (int d = 0; d < 3; ++d)
            row[d + 1] = product.center[d];
    }
    for (int i = threadIdx.x + 4; i < width; i += blockDim.x)
        row[i] = 0;
    __syncthreads();
    for (int k = threadIdx.x; k < a.nc * b.nc; k += blockDim.x) {
        int i = k / b.nc, j = k % b.nc;
        int r = a.cart + i, c = b.cart + j;
        if (r < c)
            continue;
        double w = (basis.p[r + c * basis.nc]
                    + (r == c ? 0 : basis.p[c + r * basis.nc]))
                   * product.factor * (2 * units::pi / product.p);
        HermitePair h(axes, esp_power(a.l, i), esp_power(b.l, j));
        for (int x = 0; x <= h.end[0]; ++x)
            for (int y = 0; y <= h.end[1]; ++y)
                for (int z = 0; z <= h.end[2]; ++z)
                    atomicAdd(row + 4 + index3(x, y, z),
                              w * h.e[0][x] * h.e[1][y] * h.e[2][z]);
    }
}

// Descending total degree permits an in-place Boys layer. Each source
// has lower degree and therefore still belongs to the previous layer.
template <int L>
__device__ double evaluate_esp(const double* row, const double* point) {
    double p = row[0], x = row[1] - point[0], y = row[2] - point[1],
           z = row[3] - point[2];
    double f[L + 1], r[size_through(L)];
    boys_sequence(L, p * (x * x + y * y + z * z), f);
    double scale = 1;
    for (int m = 0; m <= L; m++) {
        f[m] *= scale;
        scale *= -2 * p;
    }
    r[0] = f[L];
    for (int m = L - 1; m >= 0; --m) {
        for (int l = L - m; l > 0; --l)
            for (int i = l; i >= 0; --i)
                for (int j = l - i; j >= 0; --j) {
                    int k = l - i - j;
                    int t = i ? i : j ? j : k;
                    double d = i ? x : j ? y : z;
                    int a = i > 0, b = !i && j, c = !i && !j;
                    double v = d * r[index3(i - a, j - b, k - c)];
                    if (t > 1)
                        v += (t - 1)
                             * r[index3(i - 2 * a, j - 2 * b, k - 2 * c)];
                    r[index3(i, j, k)] = v;
                }
        r[0] = f[m];
    }
    double val = 0;
    for (int i = 0; i < size_through(L); ++i)
        val += row[4 + i] * r[i];
    return val;
}

template <int L>
__global__ void esp_tiles(const double* data, int count, const double* probes,
                          int n, double* partial, int stride) {
    constexpr int width = 4 + size_through(L);
    __shared__ double tile[pair_tile * width];
    int first = blockIdx.y * pair_tile, live = min(pair_tile, count - first);
    for (int i = threadIdx.x; i < live * width; i += blockDim.x)
        tile[i] = data[size_t(first) * width + i];
    __syncthreads();
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    double v = 0;
    for (int i = 0; i < live; ++i)
        v += evaluate_esp<L>(tile + i * width, probes + 3ull * k);
    partial[size_t(k) * stride + blockIdx.y] = v;
}
__global__ void esp_segments(int* offsets, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n)
        offsets[i] = i * stride;
}
} // namespace

void EspFit::prepare_pairs(const SCFWorkspace& w) {
    int n = w.n_shells * (w.n_shells + 1) / 2;
    // Scratch lives only until the grouped primitive list is complete.
    TileStorage scratch;
    Shell* shells;
    int* counters;
    scratch.allocate(shells, w.n_shells);
    scratch.allocate(counters, 9);
    ATV_CUDA_CHECK(cudaMemsetAsync(counters, 0, sizeof(counts_), stream_));
    esp_shells<<<(w.n_cart + threads - 1) / threads, threads, 0, stream_>>>(
        w, shells);
    esp_groups<<<(n + threads - 1) / threads, threads, 0, stream_>>>(
        shells, n, counters, nullptr);
    ATV_CUDA_CHECK(cudaMemcpyAsync(counts_, counters, sizeof(counts_),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    int starts[9], total = 0;
    size_t words = 0;
    for (int l = 0; l < 9; ++l) {
        starts[l] = total;
        total += counts_[l];
        words += size_t(counts_[l]) * (4 + size_through(l));
        stride_ += (counts_[l] + pair_tile - 1) / pair_tile;
    }
    ATV_CUDA_CHECK(device_malloc(&pairs_, sizeof(EspPrimitive) * total));
    ATV_CUDA_CHECK(device_malloc(&descriptors_, sizeof(double) * words));
    ATV_CUDA_CHECK(cudaMemcpyAsync(counters, starts, sizeof(starts),
                                   cudaMemcpyHostToDevice, stream_));
    esp_groups<<<(n + threads - 1) / threads, threads, 0, stream_>>>(
        shells, n, counters, pairs_);
    batch_ = std::min(points_, std::max(1, (1 << 23) / stride_));
    ATV_CUDA_CHECK(device_malloc(&partial_, sizeof(double) * batch_ * stride_));
    ATV_CUDA_CHECK(device_malloc(&offsets_, sizeof(int) * (batch_ + 1)));
    esp_segments<<<batch_ / threads + 1, threads, 0, stream_>>>(
        offsets_, batch_, stride_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(nullptr, bytes_, partial_,
                                                   potential_, batch_, offsets_,
                                                   offsets_ + 1, stream_));
    ATV_CUDA_CHECK(device_malloc(&reduction_, bytes_));
}

const double* EspFit::electronic_potential(const SCFWorkspace& w,
                                           double* density) {
    Basis b{};
    b.alpha = w.d_shell_alpha;
    b.coeff = w.d_shell_coeff;
    b.pos = w.d_atom_pos;
    b.nc = w.n_cart;
    b.p = density;
    auto pairs = pairs_;
    auto data = descriptors_;
    for (int l = 0; l < 9; ++l) {
        int count = counts_[l], width = 4 + size_through(l);
        if (!count)
            continue;
        contract_esp<<<count, threads, 0, stream_>>>(b, pairs, data, width);
        pairs += count;
        data += size_t(width) * count;
    }
    for (int start = 0; start < points_;) {
        int n = std::min(batch_, points_ - start);
        data = descriptors_;
        auto partial = partial_;
        auto group = [&]<int L>() {
            int count = counts_[L];
            for (int first = 0; first < count;) {
                int live = std::min(count - first, 65535 * pair_tile);
                int tiles = (live + pair_tile - 1) / pair_tile;
                esp_tiles<L><<<dim3((n + threads - 1) / threads, tiles),
                               threads, 0, stream_>>>(
                    data, live, grid_d_ + 3ull * start, n, partial, stride_);
                data += size_t(live) * (4 + size_through(L));
                partial += tiles;
                first += live;
            }
        };
        [&]<size_t... L>(std::index_sequence<L...>) {
            (group.template operator()<L>(), ...);
        }(std::make_index_sequence<9>{});
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(
            reduction_, bytes_, partial_, potential_ + start, n, offsets_,
            offsets_ + 1, stream_));
        start += n;
    }
    return potential_;
}
} // namespace ATV::cuda::scf::internal
