/// @file cuda/scf/hermite_integrals.cu
/// @brief McMurchie–Davidson shell tiles, including direct RHF derivatives.
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include "cublas_dispatch.cuh"
#include "internal/esp_fit.cuh"
#include <algorithm>
#include <limits>
#include <type_traits>

namespace ATV::cuda::scf::internal
{
namespace
{
constexpr int threads = 128;
constexpr int order = 4 * cpu::scf::internal::kCudaCartesianLgt1Max + 1;
static_assert(order == 17);
struct Shell
{
    int l, atom, count, offset, cart, ao, nc, ns, shape;
};
struct Power
{
    int v[3];
};
struct Tile
{
    int shell[4], slot[4], multiplicity;
};
struct Basis
{
    Shell* shells;
    Power *powers, *simplex;
    const double *alpha, *coeff, *pos;
    const int* z;
    double *transform, *p, *w;
    int nc, n, atoms;
};

__host__ __device__ constexpr int size_through(int l) { return (l + 1) * (l + 2) * (l + 3) / 6; }
__device__ int index3(int x, int y, int z) { return size_through(x + y + z - 1) + (y + z) * (y + z + 1) / 2 + z; }

// Decode the two nested lower triangles without enumerating shell lists.
__device__ void triangular(int index, int& row, int& col)
{
    row = static_cast<int>((sqrt(8.0 * index + 1) - 1) * 0.5);
    col = index - row * (row + 1) / 2;
}

__device__ Tile quartet(int index)
{
    int ab = 0;
    int cd = 0;
    triangular(index, ab, cd);
    Tile t{};
    auto* h = t.shell;
    triangular(ab, h[0], h[1]);
    triangular(cd, h[2], h[3]);
    t.multiplicity = (h[0] == h[1] ? 1 : 2) * (h[2] == h[3] ? 1 : 2) * (ab == cd ? 1 : 2);
    return t;
}

using SortKey = unsigned long long;
__global__ void group_quartets(const Shell* shells, int count, SortKey* keys)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    Tile t = quartet(index);
    // Each shape has a representative shell number below 215.
    SortKey key = 0;
    int degree = 0;
    for (int id : t.shell)
    {
        key = (key << 8) | shells[id].shape;
        degree += shells[id].l;
    }
    // At degree <= 3 the Cartesian product fits in a warp (at most 3^3).
    // A signed n^4 index bounds the triangular quartet index to 29 bits.
    keys[index] = (static_cast<SortKey>(degree > 3) << 63) | (key << 30) | static_cast<unsigned>(index);
}

constexpr int primitive_batch = 16;
template <bool assign>
__global__ void descriptors(Basis b, int np, int nq, const SortKey* keys, Tile* pairs, Tile* quartets, int* offsets,
                            SortKey* ends, SortKey* packed, int* split)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= np + nq)
        return;
    bool pair = index < np;
    Tile& t = pair ? pairs[index] : quartets[index - np];
    if constexpr (!assign)
    {
        if (pair)
        {
            t = Tile{};
            triangular(index / b.atoms, t.shell[0], t.shell[1]);
            t.shell[2] = index % b.atoms;
        }
        else
        {
            int q = index - np;
            if (q == 0 && (keys[q] >> 63))
                *split = 0;
            if (!(keys[q] >> 63) && (q + 1 == nq || (keys[q + 1] >> 63)))
                *split = q + 1;
            t = quartet(static_cast<int>(keys[q] & ((1u << 30) - 1)));
            int size = 1;
            SortKey primitives = 1;
            for (int id : t.shell)
            {
                size *= b.shells[id].nc;
                primitives *= b.shells[id].count;
            }
            packed[q] = size;
            ends[q] = ((size + threads - 1) / threads) * ((primitives + primitive_batch - 1) / primitive_batch);
        }
    }
    for (int i = 0; i < (pair ? 3 : 4); ++i)
    {
        int atom = pair && i == 2 ? t.shell[i] : b.shells[t.shell[i]].atom;
        if constexpr (assign)
        {
            t.slot[i] = atomicAdd(offsets + atom, 1);
        }
        else
        {
            atomicAdd(offsets + atom + 1, 1);
        }
    }
}

// E excludes the common Gaussian product exponential. The two extra
// ket powers serve the kinetic operator, the bra raise its derivative.
using Axis = double[6][7][12];
template <bool small = false>
struct Recurrence
{
    using Row = std::conditional_t<small, double[5][5][6], Axis>;
    static constexpr int degree = small ? 4 : order;
    Row e[2][3];
    double layer[2][size_through(degree)], boys[degree + 1];
};

struct Product
{
    double p, center[3], factor;
    __device__ Product() = default;
    template <class Row>
    __device__ Product(const Basis& b, Shell a, Shell c, int i, int j, Row* e, int raise_a, int raise_c)
    {
        double x = b.alpha[i];
        double y = b.alpha[j];
        p = x + y;
        double r2 = 0;
        for (int d = 0; d < 3; d++)
        {
            double A = b.pos[3 * a.atom + d];
            double B = b.pos[3 * c.atom + d];
            center[d] = (x * A + y * B) / p;
            r2 += (A - B) * (A - B);
        }
        factor = b.coeff[i] * b.coeff[j] * exp(-x * y * r2 / p);
        int ni = a.l + 1 + raise_a;
        int nj = c.l + 1 + raise_c;
        for (int t = threadIdx.x; t < 3 * ni * nj; t += blockDim.x)
        {
            int d = t / (ni * nj);
            int u = t / nj % ni;
            int v = t % nj;
            double* row = e[d][u][v];
            row[0] = 1;
            for (int l = 0; l < u + v; l++)
            {
                double shift = center[d] - b.pos[3 * (l < u ? a.atom : c.atom) + d];
                double prev = 0;
                row[l + 1] = 0;
                for (int k = 0; k <= l + 1; k++)
                {
                    double cur = row[k];
                    row[k] = shift * cur + prev / (2 * p) + (k <= l ? (k + 1) * row[k + 1] : 0);
                    prev = cur;
                }
            }
        }
    }
};

// Roll the Boys order down. Within one layer all Cartesian triples
// depend exclusively on the preceding layer.
template <bool small>
__device__ const double* coulomb(Recurrence<small>& r, const Power* triples, int l, double rho, const double* p,
                                 const double* q)
{
    double delta[3];
    double rr = 0;
    for (int d = 0; d < 3; d++)
    {
        delta[d] = p[d] - q[d];
        rr += delta[d] * delta[d];
    }
    if (threadIdx.x == 0)
    {
        boys_sequence(l, rho * rr, r.boys);
        double scale = 1;
        for (int m = 0; m <= l; m++)
        {
            r.boys[m] *= scale;
            scale *= -2 * rho;
        }
    }
    __syncthreads();
    for (int m = l; m >= 0; m--)
    {
        double* dst = r.layer[m & 1];
        const double* src = r.layer[1 - (m & 1)];
        if (threadIdx.x == 0)
            dst[0] = r.boys[m];
        for (int k = threadIdx.x + 1; k < size_through(l - m); k += blockDim.x)
        {
            Power a = triples[k];
            int d = a.v[0] ? 0 : (a.v[1] ? 1 : 2);
            int t = --a.v[d];
            double value = delta[d] * src[index3(a.v[0], a.v[1], a.v[2])];
            if (t)
            {
                --a.v[d];
                value += t * src[index3(a.v[0], a.v[1], a.v[2])];
            }
            dst[k] = value;
        }
        __syncthreads();
    }
    return r.layer[0];
}

struct HermitePair
{
    const double* e[3];
    int end[3];
    template <class Row>
    __device__ HermitePair(const Row* axes, Power a, Power b)
    {
        for (int d = 0; d < 3; d++)
        {
            e[d] = axes[d][a.v[d]][b.v[d]];
            end[d] = a.v[d] + b.v[d];
        }
    }
    __device__ double sum(const double* r, int x = 0, int y = 0, int z = 0) const
    {
        double value = 0;
        for (int i = 0; i <= end[0]; i++)
        {
            for (int j = 0; j <= end[1]; j++)
            {
                double xy = e[0][i] * e[1][j];
                if (xy == 0)
                    continue;
                double line = 0;
                for (int k = 0; k <= end[2]; k++)
                    line += e[2][k] * r[index3(i + x, j + y, k + z)];
                value += xy * line;
            }
        }
        return value;
    }
};

template <bool small>
__device__ double eri(const Recurrence<small>& rec, const Power* a)
{
    HermitePair ab(rec.e[0], a[0], a[1]);
    HermitePair cd(rec.e[1], a[2], a[3]);
    double value = 0;
    for (int x = 0; x <= cd.end[0]; x++)
    {
        for (int y = 0; y <= cd.end[1]; y++)
        {
            for (int z = 0; z <= cd.end[2]; z++)
            {
                double c = cd.e[0][x] * cd.e[1][y] * cd.e[2][z];
                if (c != 0)
                    value += ((x + y + z) & 1 ? -c : c) * ab.sum(rec.layer[0], x, y, z);
            }
        }
    }
    return value;
}

// Fold the ket sign into the ordinary coefficients. A center derivative
// changes just one axis, so its other two contractions serve every center.
template <bool small>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel step, its loops are the contractions
__device__ void eri_gradient(const Recurrence<small>& rec, const Power* a, const Shell* sh, const double* alpha,
                             double weight, double g[3][3])
{
    HermitePair ab(rec.e[0], a[0], a[1]);
    HermitePair cd(rec.e[1], a[2], a[3]);
    double coeff[3][Recurrence<small>::degree];
    int end[3];
#pragma unroll
    for (int d = 0; d < 3; ++d)
    {
        end[d] = ab.end[d] + cd.end[d];
        for (int t = 0; t <= end[d]; ++t)
        {
            double c = 0;
            for (int j = max(0, t - ab.end[d]); j <= min(t, cd.end[d]); ++j)
                c += ab.e[d][t - j] * (j & 1 ? -cd.e[d][j] : cd.e[d][j]);
            coeff[d][t] = c;
        }
    }
#pragma unroll
    for (int d = 0; d < 3; ++d)
    {
        int u = (d + 1) % 3;
        int v = (d + 2) % 3;
        double projected[Recurrence<small>::degree + 1];
        for (int t = 0; t <= end[d] + 1; ++t)
        {
            double sum = 0;
            for (int i = 0; i <= end[u]; ++i)
            {
                double line = 0;
                for (int j = 0; j <= end[v]; ++j)
                {
                    int k = d == 0 ? index3(t, i, j) : d == 1 ? index3(j, t, i) : index3(i, j, t);
                    line += coeff[v][j] * rec.layer[0][k];
                }
                sum += coeff[u][i] * line;
            }
            projected[t] = sum;
        }
#pragma unroll
        for (int h = 0; h < 3; ++h)
        {
            if (sh[h].atom == sh[3].atom)
                continue;
            const auto& axes_pair = rec.e[h / 2][d];
            int power = a[h].v[d];
            int other = a[h ^ 1].v[d];
            auto row = [&](int l) { return h & 1 ? axes_pair[other][l] : axes_pair[l][other]; };
            const auto& opposite = h == 2 ? ab : cd;
            double grad = 0;
            for (int i = 0; i <= power + other + 1; ++i)
            {
                double c = 2 * alpha[h] * row(power + 1)[i];
                if (power && i < power + other)
                    c -= power * row(power - 1)[i];
                double line = 0;
                for (int j = 0; j <= opposite.end[d]; ++j)
                {
                    // NOLINTNEXTLINE(clang-analyzer-core.UndefinedBinaryOperatorResult): i + j ends where projected does
                    double term = opposite.e[d][j] * projected[i + j];
                    line += ((h == 2 ? i : j) & 1) ? -term : term;
                }
                grad += c * line;
            }
            g[h][d] += weight * grad;
        }
    }
}

struct FreeElectron
{
    double s, t;
};
__device__ FreeElectron free_electron(const Axis* e, Power a, Power b, double beta)
{
    double s = 1;
    double t = 0;
    for (int d = 0; d < 3; d++)
    {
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
template <int width = threads, int N>
__device__ void publish(const Tile& tile, double (&g)[N][3], double* partial, int stride,
                        typename cub::BlockReduce<double, width>::TempStorage& tmp)
{
    for (int d = 0; d < 3; d++)
    {
        double last = 0;
        for (int i = 0; i < N; i++)
        {
            double sum = cub::BlockReduce<double, width>(tmp).Sum(g[i][d]);
            if (threadIdx.x == 0)
            {
                double* dst = partial + HermiteIntegrals::derivative_index(d, stride, tile.slot[i]);
                if constexpr (N == 3)
                {
                    atomicAdd(dst, sum);
                }
                else
                {
                    *dst = sum;
                }
                last -= sum;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0)
        {
            double* dst = partial + HermiteIntegrals::derivative_index(d, stride, tile.slot[N]);
            if constexpr (N == 3)
            {
                atomicAdd(dst, last);
            }
            else
            {
                *dst = last;
            }
        }
    }
}

template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a pair of shells
__global__ void pairs(Basis b, const Tile* tiles, double* s, double* t, double* v, double* partial, int stride)
{
    __shared__ Recurrence<> rec;
    __shared__ Reduce::TempStorage tmp;
    Tile tile = tiles[derivative ? blockIdx.x : blockIdx.x * b.atoms];
    Shell a = b.shells[tile.shell[0]];
    Shell c = b.shells[tile.shell[1]];
    int first = derivative ? tile.shell[2] : 0;
    double g[2][3] = {};
    for (int i = a.offset; i < a.offset + a.count; i++)
    {
        for (int j = c.offset; j < c.offset + c.count; j++)
        {
            Product ab(b, a, c, i, j, rec.e[0], derivative, 2);
            double pref = ab.factor * pow(M_PI / ab.p, 1.5);
            for (int atom = first; atom < (derivative ? first + 1 : b.atoms); atom++)
            {
                const auto* r = coulomb(rec, b.simplex, a.l + c.l + derivative, ab.p, ab.center, b.pos + 3 * atom);
                double nuc = -2 * M_PI * b.z[atom] * ab.factor / ab.p;
                for (int k = threadIdx.x; k < a.nc * c.nc; k += blockDim.x)
                {
                    int u = a.cart + k % a.nc;
                    int w = c.cart + k / a.nc;
                    if (tile.shell[0] == tile.shell[1] && u < w)
                        continue;
                    int ix = u + b.nc * w;
                    int iy = w + b.nc * u;
                    Power aa = b.powers[u];
                    Power cc = b.powers[w];
                    if constexpr (!derivative)
                    {
                        if (atom == 0)
                        {
                            auto st = free_electron(rec.e[0], aa, cc, b.alpha[j]);
                            s[iy] = s[ix] += pref * st.s;
                            t[iy] = t[ix] += pref * st.t;
                        }
                        v[iy] = v[ix] += nuc * HermitePair(rec.e[0], aa, cc).sum(r);
                    }
                    else
                    {
                        double weight = u == w ? 1 : 2;
                        for (int d = 0; d < 3; d++)
                        {
                            for (int center = 0; center < 2; center++)
                            {
                                int& l = center ? cc.v[d] : aa.v[d];
                                int original = l;
                                for (int sign = 1; sign >= -1; sign -= 2)
                                {
                                    if (sign < 0 && !original)
                                        continue;
                                    l = original + sign;
                                    double factor = weight * (sign > 0 ? 2 * b.alpha[center ? j : i] : -original);
                                    g[center][d] += factor * b.p[ix] * nuc * HermitePair(rec.e[0], aa, cc).sum(r);
                                    if (atom == 0 && center == 0)
                                    {
                                        auto st = free_electron(rec.e[0], aa, cc, b.alpha[j]);
                                        double free_grad = factor * pref * (b.p[ix] * st.t - b.w[ix] * st.s);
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
    }
    if constexpr (derivative)
        publish(tile, g, partial, stride, tmp);
}

// Normalize each column in its shell metric, including contraction norms.
__global__ void normalize(Basis b, const double* s)
{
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
    {
        for (int k = 0; k < a.nc; k++)
            norm += col[i] * block[i + b.nc * k] * col[k];
    }
    for (int i = 0; i < a.nc; i++)
        col[i] /= sqrt(norm);
}

// Compress one shell index at a time, then scatter only distinct shell
// permutations. Equal shell indices already span both AO orders.
__device__ void scatter(Basis b, const Tile& tile, const Shell* sh, int size, double* src, double* dst, double* out)
{
    int stride = 1;
    for (int d = 0; d < 4; d++)
    {
        Shell h = sh[d];
        if (b.transform)
        {
            size = size / h.nc * h.ns;
            for (int k = threadIdx.x; k < size; k += blockDim.x)
            {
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
    for (int k = threadIdx.x; k < size; k += blockDim.x)
    {
        int idx[4];
        int rem = k;
        for (int d = 0; d < 4; d++)
        {
            idx[d] = sh[d].ao + rem % sh[d].ns;
            rem /= sh[d].ns;
        }
        const int* id = tile.shell;
        for (int x = 0; x <= static_cast<int>(id[0] != id[1]); x++)
        {
            for (int y = 0; y <= static_cast<int>(id[2] != id[3]); y++)
            {
                int ab = idx[x] + b.n * idx[1 - x];
                int cd = idx[2 + y] + b.n * idx[3 - y];
                out[ab + b.n * b.n * cd] = src[k];
                if (id[0] != id[2] || id[1] != id[3])
                    out[cd + b.n * b.n * ab] = src[k];
            }
        }
    }
}

template <bool derivative, bool small>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a batch of primitive quartets
__global__ void quartets(Basis b, const Tile* tiles, int count, const SortKey* ends, const SortKey* packed,
                         const int* split, double* partial, int stride)
{
    constexpr int width = small ? 32 : threads;
    __shared__ Recurrence<small> rec;
    __shared__ typename cub::BlockReduce<double, width>::TempStorage tmp;
    int begin = small ? 0 : *split;
    int limit_task = small ? *split : count;
    if (begin == limit_task)
        return;
    SortKey tasks = ends[limit_task - 1];
    SortKey offset = begin ? ends[begin - 1] : 0;
    for (SortKey batch = offset + blockIdx.x; batch < tasks; batch += gridDim.x)
    {
        int task = begin;
        int end = limit_task;
        while (task < end)
        {
            int mid = task + (end - task) / 2;
            if (ends[mid] <= batch)
            {
                task = mid + 1;
            }
            else
            {
                end = mid;
            }
        }
        SortKey local = batch - (task ? ends[task - 1] : 0);
        Tile tile = tiles[task];
        Shell sh[4];
        int l = derivative;
        int size = 1;
        for (int h = 0; h < 4; h++)
        {
            sh[h] = b.shells[tile.shell[h]];
            l += sh[h].l;
            size *= sh[h].nc;
        }
        // Moving all four centers together leaves the integral invariant.
        if constexpr (derivative)
        {
            if (sh[0].atom == sh[1].atom && sh[0].atom == sh[2].atom && sh[0].atom == sh[3].atom)
            {
                continue;
            }
        }
        double value = 0;
        double g[3][3] = {};
        const int chunks = (size + width - 1) / width;
        const int start = static_cast<int>(local % chunks) * width;
        const int stop = min(size, start + width);
        const SortKey first = (local / chunks) * primitive_batch;
        const SortKey primitives = static_cast<SortKey>(sh[0].count) * sh[1].count * sh[2].count * sh[3].count;
        const SortKey limit = primitives < first + primitive_batch ? primitives : first + primitive_batch;
        // Decode the start once, then advance the four primitive indices
        // together instead of dividing for every primitive.
        SortKey q = first;
        int n = static_cast<int>(sh[3].offset + q % sh[3].count);
        q /= sh[3].count;
        int m = static_cast<int>(sh[2].offset + q % sh[2].count);
        q /= sh[2].count;
        int j = static_cast<int>(sh[1].offset + q % sh[1].count);
        int i = static_cast<int>(sh[0].offset + q / sh[1].count);
        // The ket varies fastest. Keep the bra expansion in shared memory
        // until the ket wraps, including batches starting inside a ket.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): the first primitive sets it
        Product ab;
        for (SortKey p = first; p < limit; ++p)
        {
            if (p == first || (m == sh[2].offset && n == sh[3].offset))
                ab = Product(b, sh[0], sh[1], i, j, rec.e[0], derivative, derivative);
            Product cd(b, sh[2], sh[3], m, n, rec.e[1], derivative, 0);
            double pq = ab.p * cd.p;
            double sum = ab.p + cd.p;
            coulomb(rec, b.simplex, l, pq / sum, ab.center, cd.center);
            double pref = 2 * M_PI * M_PI * sqrt(M_PI / sum) * ab.factor * cd.factor / pq;
            for (int k = start + threadIdx.x; k < stop; k += blockDim.x)
            {
                Power a[4];
                int ix[4];
                int rem = k;
                for (int h = 0; h < 4; h++)
                {
                    ix[h] = sh[h].cart + rem % sh[h].nc;
                    a[h] = b.powers[ix[h]];
                    rem /= sh[h].nc;
                }
                if constexpr (!derivative)
                {
                    value += pref * eri(rec, a);
                }
                else
                {
                    // Average exchange over both ket orders before
                    // multiplying by the shell orbit size.
                    auto P = [&](int u, int v) { return b.p[ix[u] + ix[v] * b.nc]; };
                    double weight = 0.5 * tile.multiplicity * pref *
                                    (P(0, 1) * P(2, 3) - 0.25 * (P(0, 2) * P(1, 3) + P(0, 3) * P(1, 2)));
                    if (weight == 0)
                        continue;
                    double alpha[] = {b.alpha[i], b.alpha[j], b.alpha[m]};
                    eri_gradient(rec, a, sh, alpha, weight, g);
                }
            }
            __syncthreads();
            if (++n == sh[3].offset + sh[3].count)
            {
                n = sh[3].offset;
                if (++m == sh[2].offset + sh[2].count)
                {
                    m = sh[2].offset;
                    if (++j == sh[1].offset + sh[1].count)
                    {
                        j = sh[1].offset;
                        ++i;
                    }
                }
            }
        }
        if constexpr (derivative)
        {
            publish<width>(tile, g, partial, stride, tmp);
        }
        else if (start + threadIdx.x < stop)
        {
            auto* dst = partial + (task ? packed[task - 1] : 0) + start + threadIdx.x;
            if (primitives <= primitive_batch)
            {
                *dst = value;
            }
            else
            {
                atomicAdd(dst, value);
            }
        }
        __syncthreads();
    }
}

// A shell transform needs every Cartesian tuple in the contracted tile.
__global__ void unpack(Basis b, const Tile* tiles, int count, const SortKey* packed, double* values, double* scratch,
                       int capacity, double* output)
{
    for (int task = blockIdx.x; task < count; task += gridDim.x)
    {
        Tile tile = tiles[task];
        Shell sh[4];
        for (int h = 0; h < 4; h++)
            sh[h] = b.shells[tile.shell[h]];
        SortKey offset = task ? packed[task - 1] : 0;
        scatter(b, tile, sh, static_cast<int>(packed[task] - offset), values + offset, scratch + capacity * blockIdx.x,
                output);
        __syncthreads();
    }
}

__global__ void finish(Basis b, double* force)
{
    int a = blockIdx.x;
    int d = threadIdx.x;
    int ix = d * b.atoms + a;
    double grad = force[ix];
    for (int j = 0; j < b.atoms; j++)
    {
        if (a == j)
            continue;
        double rr = 0;
        for (int k = 0; k < 3; k++)
        {
            double r = b.pos[3 * a + k] - b.pos[3 * j + k];
            rr += r * r;
        }
        grad -= b.z[a] * b.z[j] * (b.pos[3 * a + d] - b.pos[3 * j + d]) / (rr * sqrt(rr));
    }
    force[ix] = -grad * units::kHartreePerBohrInEvPerAngstrom;
}

void transform(cublasHandle_t handle, Basis b, double* temp, const double* src, double* dst, bool density)
{
    int m = density ? b.nc : b.n;
    int k = density ? b.n : b.nc;
    double one = 1;
    double zero = 0;
    auto left = density ? CUBLAS_OP_N : CUBLAS_OP_T;
    auto right = density ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (detail::gemm(handle, left, CUBLAS_OP_N, m, k, k, &one, b.transform, b.nc, src, k, &zero, temp, m) !=
            CUBLAS_STATUS_SUCCESS ||
        detail::gemm(handle, CUBLAS_OP_N, right, m, m, k, &one, temp, m, b.transform, b.nc, &zero, dst, m) !=
            CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RHF shell transform failed");
}
} // namespace

namespace
{
struct TileStorage
{
    std::vector<void*> allocations;
    TileStorage() = default;
    TileStorage(const TileStorage&) = delete;
    TileStorage& operator=(const TileStorage&) = delete;
    ~TileStorage()
    {
        for (auto* ptr : allocations)
            cudaFree(ptr);
    }
    template <class T>
    void allocate(T*& ptr, size_t n)
    {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("RHF tile allocation too large");
        ATV_CUDA_CHECK(device_malloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
    }
    template <class T>
    void upload(T*& ptr, const std::vector<T>& v, cudaStream_t stream)
    {
        allocate(ptr, v.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
};

} // namespace
struct HermiteIntegrals::Storage : TileStorage
{
    Basis b{};
    cublasHandle_t handle{};
    Tile *pair = nullptr, *quartet = nullptr;
    SortKey *ends = nullptr, *packed = nullptr;
    int *split = nullptr, *offsets = nullptr;
    int np = 0, nq = 0, capacity = 0, blocks = 0, stride = 0;
    double *scratch = nullptr, *temp = nullptr, *partial = nullptr, *matrices = nullptr, *transform_source = nullptr;
    size_t pair_count = 0, packed_entries = 0;
    void* reduction = nullptr;
    size_t bytes = 0;
    template <bool derivative>
    void evaluate_quartets(cudaStream_t stream) const
    {
        quartets<derivative, true><<<4096, 32, 0, stream>>>(b, quartet, nq, ends, packed, split, partial, stride);
        quartets<derivative, false><<<4096, threads, 0, stream>>>(b, quartet, nq, ends, packed, split, partial, stride);
    }
};

HermiteIntegrals::HermiteIntegrals() : data_(std::make_unique<Storage>()) {}
HermiteIntegrals::~HermiteIntegrals() = default;

void HermiteIntegrals::build(SCFWorkspace& ws, const std::vector<int>& angular, const std::vector<int>& atoms,
                             const std::vector<int>& count, const std::vector<int>& offset, bool spherical,
                             void* handle, cudaStream_t stream)
{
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
    std::vector<Power> powers;
    std::vector<Power> triples;
    for (int l = 0; l <= order; l++)
    {
        int components[(order + 1) * (order + 2) / 2][3];
        cpu::scf::fill_cart_comps(l, components);
        for (int j = 0; j < cpu::scf::n_cart_of(l); j++)
            triples.push_back({components[j][0], components[j][1], components[j][2]});
    }
    int ao = 0;
    int max_nc = 0;
    for (int i = 0; i < ws.n_shells; i++)
    {
        int l = angular[i];
        int nc = cpu::scf::n_cart_of(l);
        int ns = spherical ? 2 * l + 1 : nc;
        int shape = i;
        for (const auto& h : shells)
        {
            if (h.l == l && h.count == count[i])
            {
                shape = h.shape;
                break;
            }
        }
        shells.push_back({l, atoms[i], count[i], offset[i], b.nc, ao, nc, ns, shape});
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
    size_t pairs_count = static_cast<size_t>(ws.n_shells) * (ws.n_shells + 1) / 2;
    size_t total = pairs_count * (pairs_count + 1) / 2;
    size_t slots = 3 * pairs_count * b.atoms + 4 * total;
    if (slots > std::numeric_limits<int>::max())
        throw std::overflow_error("RHF derivative offsets for one axis exceed signed int");
    s.stride = static_cast<int>(slots);
    s.np = static_cast<int>(pairs_count * b.atoms);
    s.nq = static_cast<int>(total);
    s.allocate(s.pair, s.np);
    s.allocate(s.quartet, s.nq);
    s.allocate(s.offsets, b.atoms + 1);
    s.allocate(s.ends, s.nq);
    int* next = nullptr;
    s.allocate(next, b.atoms + 1);
    SortKey* keys = nullptr;
    SortKey* sorted = nullptr;
    s.allocate(keys, total);
    s.packed = keys;
    s.allocate(s.split, 1);
    s.allocate(sorted, total);
    size_t sort_bytes = 0;
    size_t atom_bytes = 0;
    size_t batch_bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys, sorted, s.nq, 30, 64, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, atom_bytes, s.offsets, s.offsets, b.atoms + 1, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, batch_bytes, s.ends, s.ends, s.nq, stream));
    unsigned char* workspace = nullptr;
    s.allocate(workspace, std::max({sort_bytes, atom_bytes, batch_bytes}));
    group_quartets<<<grid_size(s.nq, threads), threads, 0, stream>>>(b.shells, s.nq, keys);
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(workspace, sort_bytes, keys, sorted, s.nq, 30, 64, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.offsets, 0, (b.atoms + 1) * sizeof(int), stream));
    int blocks = grid_size(s.np + s.nq, threads);
    descriptors<false><<<blocks, threads, 0, stream>>>(b, s.np, s.nq, sorted, s.pair, s.quartet, s.offsets, s.ends,
                                                       s.packed, s.split);
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace, atom_bytes, s.offsets, s.offsets, b.atoms + 1, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace, batch_bytes, s.ends, s.ends, s.nq, stream));
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace, batch_bytes, s.packed, s.packed, s.nq, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(next, s.offsets, b.atoms * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    descriptors<true>
        <<<blocks, threads, 0, stream>>>(b, s.np, s.nq, sorted, s.pair, s.quartet, next, s.ends, s.packed, s.split);
    s.capacity = max_nc * max_nc * max_nc * max_nc;
    s.blocks = std::min(512, s.nq);
    s.allocate(s.scratch, spherical ? static_cast<size_t>(s.capacity) * s.blocks : 1);
    // Sum shell-pair products, then their lower triangle including diagonal.
    size_t squares = 0;
    size_t fourths = 0;
    for (const auto& h : shells)
    {
        size_t square = h.nc * h.nc;
        squares += square;
        fourths += square * square;
    }
    size_t pair_entries = (static_cast<size_t>(b.nc) * b.nc + squares) / 2;
    s.packed_entries = (pair_entries * pair_entries + (squares * squares + fourths) / 2) / 2;
    s.allocate(s.partial, std::max(3 * slots, s.packed_entries));
    ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(nullptr, s.bytes, s.partial, ws.d_gradient, b.atoms, s.offsets,
                                                   s.offsets + 1, stream));
    unsigned char* tmp = nullptr;
    s.allocate(tmp, std::max(static_cast<size_t>(1), s.bytes));
    s.reduction = tmp;

    size_t nn = static_cast<size_t>(b.nc) * b.nc;
    s.allocate(s.matrices, 3 * nn);
    s.pair_count = pairs_count;
    if (spherical)
    {
        cpu::scf::internal::CartToSph tables;
        std::vector<double> transform_data(b.nc * b.n);
        for (auto h : shells)
        {
            const auto& block = tables.block(h.l);
            for (int j = 0; j < h.ns; j++)
            {
                for (int i = 0; i < h.nc; i++)
                    transform_data[h.cart + i + (h.ao + j) * b.nc] = block(i, j);
            }
        }
        // `normalize` works in place, so each geometry starts from this copy.
        s.upload(s.transform_source, transform_data, stream);
        s.allocate(b.transform, transform_data.size());
        ws.d_c2s = b.transform;
        s.allocate(s.temp, nn);
        s.allocate(b.p, nn);
        s.allocate(b.w, nn);
    }
    else
    {
        b.p = ws.P;
        b.w = ws.d_W;
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HermiteIntegrals::evaluate(const SCFWorkspace& ws, double* kinetic, double* attraction, cudaStream_t stream) const
{
    const auto& s = *data_;
    const auto& b = s.b;
    const size_t nn = static_cast<size_t>(b.nc) * b.nc;
    double* matrices = s.matrices;
    ATV_CUDA_CHECK(cudaMemsetAsync(matrices, 0, 3 * nn * sizeof(double), stream));
    pairs<false>
        <<<s.pair_count, threads, 0, stream>>>(b, s.pair, matrices, matrices + nn, matrices + 2 * nn, nullptr, 0);
    ATV_CUDA_CHECK(cudaGetLastError());
    double* output[] = {ws.S, kinetic, attraction};
    if (b.transform)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(b.transform, s.transform_source, size_t(b.nc) * b.n * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream));
        normalize<<<ws.n_shells, 16, 0, stream>>>(b, matrices);
        for (int i = 0; i < 3; i++)
            transform(s.handle, b, s.temp, matrices + i * nn, output[i], false);
    }
    else
    {
        for (int i = 0; i < 3; i++)
        {
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(output[i], matrices + i * nn, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        }
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(s.partial, 0, s.packed_entries * sizeof(double), stream));
    s.evaluate_quartets<false>(stream);
    unpack<<<s.blocks, threads, 0, stream>>>(b, s.quartet, s.nq, s.packed, s.partial, s.scratch,
                                             b.transform ? s.capacity : 0, ws.ERI);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HermiteIntegrals::forces(const SCFWorkspace& ws, cudaStream_t stream) const
{
    auto& s = *data_;
    auto b = s.b;
    if (b.transform)
    {
        transform(s.handle, b, s.temp, ws.P, b.p, true);
        transform(s.handle, b, s.temp, ws.d_W, b.w, true);
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(s.partial, 0, 3ull * s.stride * sizeof(double), stream));
    pairs<true><<<s.np, threads, 0, stream>>>(b, s.pair, nullptr, nullptr, nullptr, s.partial, s.stride);
    s.evaluate_quartets<true>(stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    for (int d = 0; d < 3; d++)
    {
        ATV_CUDA_CHECK(
            cub::DeviceSegmentedReduce::Sum(s.reduction, s.bytes, s.partial + derivative_index(d, s.stride, 0),
                                            ws.d_gradient + d * b.atoms, b.atoms, s.offsets, s.offsets + 1, stream));
    }
    finish<<<b.atoms, 3, 0, stream>>>(b, ws.d_gradient);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// One Cartesian shell product, independent of the sampling grid.
struct EspPrimitive
{
    Shell a, b;
    int i, j;
};

namespace
{
constexpr int pair_tile = 16;

__global__ void esp_shells(SCFWorkspace w, Shell* shells)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n_cart || w.d_ao_cart[i])
        return;
    int s = w.d_ao_shell[i];
    int l = w.d_shell_L[s];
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
__global__ void esp_groups(const Shell* shells, int n, int* counters, EspPrimitive* pairs)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    int i = static_cast<int>((sqrt(8. * k + 1) - 1) * .5);
    Shell a = shells[i];
    Shell b = shells[k - i * (i + 1) / 2];
    int first = atomicAdd(counters + a.l + b.l, a.count * b.count);
    if (pairs)
    {
        for (int p = 0; p < a.count; ++p)
        {
            for (int q = 0; q < b.count; ++q)
                pairs[first + p * b.count + q] = {a, b, a.offset + p, b.offset + q};
        }
    }
}

__device__ Power esp_power(int l, int component)
{
    int yz = static_cast<int>((sqrt(8. * component + 1) - 1) * .5);
    int z = component - yz * (yz + 1) / 2;
    return {l - yz, yz - z, z};
}

__global__ void contract_esp(Basis basis, const EspPrimitive* pairs, double* data, int width)
{
    __shared__ Axis axes[3];
    auto pair = pairs[blockIdx.x];
    Shell a = pair.a;
    Shell b = pair.b;
    Product product(basis, a, b, pair.i, pair.j, axes, 0, 0);
    double* row = data + static_cast<size_t>(blockIdx.x) * width;
    if (threadIdx.x == 0)
    {
        row[0] = product.p;
        for (int d = 0; d < 3; ++d)
            row[d + 1] = product.center[d];
    }
    for (int i = threadIdx.x + 4; i < width; i += blockDim.x)
        row[i] = 0;
    __syncthreads();
    for (int k = threadIdx.x; k < a.nc * b.nc; k += blockDim.x)
    {
        int i = k / b.nc;
        int j = k % b.nc;
        int r = a.cart + i;
        int c = b.cart + j;
        if (r < c)
            continue;
        double w = (basis.p[r + c * basis.nc] + (r == c ? 0 : basis.p[c + r * basis.nc])) * product.factor *
                   (2 * units::pi / product.p);
        HermitePair h(axes, esp_power(a.l, i), esp_power(b.l, j));
        for (int x = 0; x <= h.end[0]; ++x)
        {
            for (int y = 0; y <= h.end[1]; ++y)
            {
                for (int z = 0; z <= h.end[2]; ++z)
                    atomicAdd(row + 4 + index3(x, y, z), w * h.e[0][x] * h.e[1][y] * h.e[2][z]);
            }
        }
    }
}

// Descending total degree permits an in-place Boys layer. Each source
// has lower degree and therefore still belongs to the previous layer.
template <int L>
__device__ double evaluate_esp(const double* row, const double* point)
{
    double p = row[0];
    double x = row[1] - point[0];
    double y = row[2] - point[1];
    double z = row[3] - point[2];
    double f[L + 1];
    double r[size_through(L)];
    boys_sequence(L, p * (x * x + y * y + z * z), f);
    double scale = 1;
    for (int m = 0; m <= L; m++)
    {
        f[m] *= scale;
        scale *= -2 * p;
    }
    r[0] = f[L];
    for (int m = L - 1; m >= 0; --m)
    {
        for (int l = L - m; l > 0; --l)
        {
            for (int i = l; i >= 0; --i)
            {
                for (int j = l - i; j >= 0; --j)
                {
                    int k = l - i - j;
                    int t = i ? i : j ? j : k;
                    double d = i ? x : j ? y : z;
                    int a = i > 0;
                    int b = !i && j;
                    int c = !i && !j;
                    double v = d * r[index3(i - a, j - b, k - c)];
                    if (t > 1)
                        v += (t - 1) * r[index3(i - 2 * a, j - 2 * b, k - 2 * c)];
                    r[index3(i, j, k)] = v;
                }
            }
        }
        r[0] = f[m];
    }
    double val = 0;
    for (int i = 0; i < size_through(L); ++i)
        val += row[4 + i] * r[i];
    return val;
}

template <int L>
__global__ void esp_tiles(const double* data, int count, const double* probes, int n, double* partial, int stride)
{
    constexpr int width = 4 + size_through(L);
    __shared__ double tile[pair_tile * width];
    int first = blockIdx.y * pair_tile;
    int live = min(pair_tile, count - first);
    for (int i = threadIdx.x; i < live * width; i += blockDim.x)
        tile[i] = data[static_cast<size_t>(first) * width + i];
    __syncthreads();
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    double v = 0;
    for (int i = 0; i < live; ++i)
        v += evaluate_esp<L>(tile + i * width, probes + 3ull * k);
    partial[static_cast<size_t>(k) * stride + blockIdx.y] = v;
}
__global__ void esp_segments(int* offsets, int n, int stride)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n)
        offsets[i] = i * stride;
}
} // namespace

void EspFit::prepare_pairs(const SCFWorkspace& w)
{
    int n = w.n_shells * (w.n_shells + 1) / 2;
    // Scratch lives only until the grouped primitive list is complete.
    TileStorage scratch;
    Shell* shells = nullptr;
    int* counters = nullptr;
    scratch.allocate(shells, w.n_shells);
    scratch.allocate(counters, 9);
    ATV_CUDA_CHECK(cudaMemsetAsync(counters, 0, sizeof(counts_), stream_));
    esp_shells<<<(w.n_cart + threads - 1) / threads, threads, 0, stream_>>>(w, shells);
    esp_groups<<<(n + threads - 1) / threads, threads, 0, stream_>>>(shells, n, counters, nullptr);
    ATV_CUDA_CHECK(cudaMemcpyAsync(counts_, counters, sizeof(counts_), cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    int starts[9];
    int total = 0;
    size_t words = 0;
    for (int l = 0; l < 9; ++l)
    {
        starts[l] = total;
        total += counts_[l];
        words += static_cast<size_t>(counts_[l]) * (4 + size_through(l));
        stride_ += (counts_[l] + pair_tile - 1) / pair_tile;
    }
    ATV_CUDA_CHECK(device_malloc(&pairs_, sizeof(EspPrimitive) * total));
    ATV_CUDA_CHECK(device_malloc(&descriptors_, sizeof(double) * words));
    ATV_CUDA_CHECK(cudaMemcpyAsync(counters, starts, sizeof(starts), cudaMemcpyHostToDevice, stream_));
    esp_groups<<<(n + threads - 1) / threads, threads, 0, stream_>>>(shells, n, counters, pairs_);
    batch_ = std::min(points_, std::max(1, (1 << 23) / stride_));
    ATV_CUDA_CHECK(device_malloc(&partial_, sizeof(double) * batch_ * stride_));
    ATV_CUDA_CHECK(device_malloc(&offsets_, sizeof(int) * (batch_ + 1)));
    esp_segments<<<batch_ / threads + 1, threads, 0, stream_>>>(offsets_, batch_, stride_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(nullptr, bytes_, partial_, potential_, batch_, offsets_,
                                                   offsets_ + 1, stream_));
    ATV_CUDA_CHECK(device_malloc(&reduction_, bytes_));
}

const double* EspFit::electronic_potential(const SCFWorkspace& w, double* density)
{
    Basis b{};
    b.alpha = w.d_shell_alpha;
    b.coeff = w.d_shell_coeff;
    b.pos = w.d_atom_pos;
    b.nc = w.n_cart;
    b.p = density;
    auto* pairs = pairs_;
    auto* data = descriptors_;
    for (int l = 0; l < 9; ++l)
    {
        int count = counts_[l];
        int width = 4 + size_through(l);
        if (!count)
            continue;
        contract_esp<<<count, threads, 0, stream_>>>(b, pairs, data, width);
        pairs += count;
        data += static_cast<size_t>(width) * count;
    }
    for (int start = 0; start < points_;)
    {
        int n = std::min(batch_, points_ - start);
        data = descriptors_;
        auto* partial = partial_;
        auto group = [&]<int L> {
            int count = counts_[L];
            for (int first = 0; first < count;)
            {
                int live = std::min(count - first, 65535 * pair_tile);
                int tiles = (live + pair_tile - 1) / pair_tile;
                esp_tiles<L><<<dim3((n + threads - 1) / threads, tiles), threads, 0, stream_>>>(
                    data, live, grid_d_ + 3ull * start, n, partial, stride_);
                data += static_cast<size_t>(live) * (4 + size_through(L));
                partial += tiles;
                first += live;
            }
        };
        [&]<size_t... L>(std::index_sequence<L...>) {
            (group.template operator()<L>(), ...);
        }(std::make_index_sequence<9>{});
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(reduction_, bytes_, partial_, potential_ + start, n, offsets_,
                                                       offsets_ + 1, stream_));
        start += n;
    }
    return potential_;
}
} // namespace ATV::cuda::scf::internal
