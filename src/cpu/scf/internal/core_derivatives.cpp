// Transplanted/adapted from libcint v6.2.0 src/g1e.c (CINTg1e_ovlp,
// CINTg1e_nuc, CINTnabla1{i,j}_1e), src/g2e.c CINTnabla1i_2e,
// src/cint1e.c CINT1e_loop and src/autocode/{intor1,grad1}.c kinetic,
// ipkin, ipnuc, iprinv. Copyright (C) 2013- Qiming Sun
// <osirpt.sun@gmail.com>, Apache-2.0. Signs/assembly: PySCF 2.15.1
// pyscf/grad/rhf.py get_hcore,hcore_generator,grad_nuc; Copyright PySCF
// Developers, Apache-2.0. Source fingerprints in core_derivatives.json.
// Adaptations: shared value/derivative recurrences, row-major shell blocks,
// bounded angular-class CPU batches, explicit center identities, direct P
// reduction. No atom scatter and no runtime dependency on either oracle.
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/rys_roots.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <type_traits>

namespace ATV::cpu::scf::internal {
namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
// ipkin raises one leg by one and the Laplacian leg by two.
constexpr int levels = 2 * kMaxLOrbital + 4;
constexpr int pairCells = kMaxNCartOrbital * kMaxNCartOrbital;
constexpr int shellKinds = kMaxLOrbital + 1;
constexpr int pairKinds = shellKinds * shellKinds;
struct Recurrence {
    double g[3][levels][levels];
    void build(int lj, int order, const double* p, const double* a,
               const double* b, double variance, double factor) {
        for (int x = 0; x < 3; ++x) {
            auto& v = g[x];
            v[0][0] = x == 2 ? factor : 1.;
            if (order)
                v[1][0] = (p[x] - a[x]) * v[0][0];
            for (int i = 1; i < order; ++i)
                v[i + 1][0] =
                    i * variance * v[i - 1][0] + (p[x] - a[x]) * v[i][0];
            for (int j = 1; j <= lj; ++j)
                for (int i = 0; i <= order - j; ++i)
                    v[i][j] = v[i + 1][j - 1] + (a[x] - b[x]) * v[i][j - 1];
        }
    }
};
// libcint nabla operators (electronic derivatives, before the nuclear sign).
inline double di(const double v[levels][levels], int i, int j, double a) {
    return (i ? i * v[i - 1][j] : 0.) - 2 * a * v[i + 1][j];
}
inline double dj(const double v[levels][levels], int i, int j, double b) {
    return (j ? j * v[i][j - 1] : 0.) - 2 * b * v[i][j + 1];
}
inline double lapj(const double v[levels][levels], int i, int j, double b) {
    // grad1.c g2=D_J(g0), g3=D_J(g2), evaluated lazily from the
    // shared g0 table, with exactly the source derivative operator twice.
    return (j ? j * dj(v, i, j - 1, b) : 0.) - 2 * b * dj(v, i, j + 1, b);
}
inline double lapi(const double v[levels][levels], int i, int j, double a) {
    return (i ? i * di(v, i - 1, j, a) : 0.) - 2 * a * di(v, i + 1, j, a);
}
inline double di_lapj(const double v[levels][levels], int i, int j, double a,
                      double b) {
    return (i ? i * lapj(v, i - 1, j, b) : 0.) - 2 * a * lapj(v, i + 1, j, b);
}
inline double dj_lapi(const double v[levels][levels], int i, int j, double a,
                      double b) {
    return (j ? j * lapi(v, i, j - 1, a) : 0.) - 2 * b * lapi(v, i, j + 1, a);
}
} // namespace

void CoreDerivatives::cartesian_pair(const native::ShellBlock& A,
                                     const native::ShellBlock& B,
                                     const std::vector<native::Atom>& nuclei,
                                     double* out, double* overlap) {
    const int n = A.n_cart * B.n_cart, components = 14 + 3 * nuclei.size();
    std::fill_n(out, n * components, 0.);
    if (overlap)
        std::fill_n(overlap, 3 * n, 0.);
    int ac[kMaxNCartOrbital][3], bc[kMaxNCartOrbital][3];
    fill_cart_comps(A.l, ac);
    fill_cart_comps(B.l, bc);
    double rr = 0;
    for (int x = 0; x < 3; ++x)
        rr += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
    Recurrence g;
    // CINT1e_loop: ket primitives outside, bra primitives inside.
    for (int jp = 0; jp < B.n_prim; ++jp)
        for (int ip = 0; ip < A.n_prim; ++ip) {
            const double a = A.alpha[ip], b = B.alpha[jp], z = a + b;
            const double fac =
                A.coeff[ip] * B.coeff[jp] * std::exp(-a * b / z * rr);
            double p[3];
            for (int x = 0; x < 3; ++x)
                p[x] = (a * A.center[x] + b * B.center[x]) / z;
            g.build(B.l + 2, A.l + B.l + 3, p, A.center, B.center, .5 / z,
                    fac * pi * std::sqrt(pi) / (z * std::sqrt(z)));
            for (int ia = 0; ia < A.n_cart; ++ia)
                for (int ib = 0; ib < B.n_cart; ++ib) {
                    const int k = ia * B.n_cart + ib;
                    const int* i = ac[ia];
                    const int* j = bc[ib];
                    double v[3], la[3], lb[3], da[3], db[3];
                    for (int x = 0; x < 3; ++x) {
                        const auto& h = g.g[x];
                        v[x] = h[i[x]][j[x]];
                        la[x] = lapi(h, i[x], j[x], a);
                        lb[x] = lapj(h, i[x], j[x], b);
                        da[x] = di(h, i[x], j[x], a);
                        db[x] = dj(h, i[x], j[x], b);
                    }
                    for (int x = 0; x < 3; ++x) {
                        const int y = (x + 1) % 3, w = (x + 2) % 3;
                        if (overlap)
                            overlap[x * n + k] -= da[x] * v[y] * v[w];
                        out[k] += -.5 * lb[x] * v[y]
                                  * v[w]; // kinetic 1/2 exactly once
                        out[(2 + x) * n + k] +=
                            .5
                            * (di_lapj(g.g[x], i[x], j[x], a, b) * v[y] * v[w]
                               + da[x] * (lb[y] * v[w] + v[y] * lb[w]));
                        out[(5 + x) * n + k] +=
                            .5
                            * (dj_lapi(g.g[x], i[x], j[x], a, b) * v[y] * v[w]
                               + db[x] * (la[y] * v[w] + v[y] * la[w]));
                    }
                }
            const int order = A.l + B.l + 1, nr = order / 2 + 1;
            for (std::size_t c = 0; c < nuclei.size(); ++c) {
                const auto& C = nuclei[c];
                if (C.Z == 0)
                    continue;
                double x = 0;
                for (int t = 0; t < 3; ++t)
                    x += (C.pos[t] - p[t]) * (C.pos[t] - p[t]);
                double u[kMaxLOrbital + 1], w[kMaxLOrbital + 1];
                native::rys_roots(nr, z * x, u, w);
                for (int r = 0; r < nr; ++r) {
                    const double ru = u[r] / (1 + u[r]);
                    double q[3];
                    for (int t = 0; t < 3; ++t)
                        q[t] = p[t] + ru * (C.pos[t] - p[t]);
                    // CINTg1e_nuc: roots are u=t²/(1-t²), not t².
                    g.build(B.l + 1, order, q, A.center, B.center,
                            .5 / z * (1 - ru), -C.Z * 2 * pi / z * fac * w[r]);
                    for (int ia = 0; ia < A.n_cart; ++ia)
                        for (int ib = 0; ib < B.n_cart; ++ib) {
                            const int k = ia * B.n_cart + ib;
                            const int* i = ac[ia];
                            const int* j = bc[ib];
                            double v[3];
                            for (int t = 0; t < 3; ++t)
                                v[t] = g.g[t][i[t]][j[t]];
                            out[n + k] += v[0] * v[1] * v[2];
                            for (int t = 0; t < 3; ++t) {
                                const int y = (t + 1) % 3, s = (t + 2) % 3;
                                const double da =
                                    di(g.g[t], i[t], j[t], a) * v[y] * v[s];
                                const double db =
                                    dj(g.g[t], i[t], j[t], b) * v[y] * v[s];
                                out[(8 + t) * n + k] -= da;
                                out[(11 + t) * n + k] -= db;
                                // rhf.hcore_generator: -Z*(iprinv+iprinv.T).
                                // This is the operator derivative, evaluated per root,
                                // not a translation projection of contracted results.
                                out[(14 + 3 * c + t) * n + k] += da + db;
                            }
                        }
                }
            }
        }
}

namespace {
std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("CoreDerivatives: size overflow");
    return a * b;
}
} // namespace
struct CoreDerivatives::Impl {
    std::vector<native::ShellBlock> shells;
    std::vector<std::vector<double>> storage, local;
    std::vector<native::Atom> nuclei;
    std::vector<int> loc;
    std::vector<Pair> pairs;
    std::vector<std::vector<int>> batches;
    std::vector<double> transform;
    Response result;
    bool spherical;
    int nao = 0, ncart = 0, workers = 1, components = 0;
    std::size_t limit, batch, total = 0, bytes = 0;
    struct Scratch {
        std::vector<double> cart, block;
        Response response;
    };
    std::vector<Scratch> scratch;
    Impl(const std::vector<native::ShellBlock>& sh,
         const std::vector<native::Atom>& nu, bool sph, std::size_t lim,
         std::size_t bat, const double* c2s)
        : shells(sh), nuclei(nu), spherical(sph), limit(lim), batch(bat) {
        if (c2s && !sph)
            throw std::invalid_argument(
                "CoreDerivatives: stored c2s requires spherical AO order");
        if (sh.empty() || nu.empty() || !batch || !limit)
            throw std::invalid_argument("CoreDerivatives: need shells, nuclei "
                                        "and positive workspace/batch budgets");
        if (nu.size() > 10000 || sh.size() > 100000)
            throw std::length_error(
                "CoreDerivatives: center count exceeds admission limit");
        for (const auto& c : nu) {
            if (c.Z < 0)
                throw std::invalid_argument("CoreDerivatives: negative charge");
            for (double x : c.pos)
                if (!std::isfinite(x))
                    throw std::invalid_argument(
                        "CoreDerivatives: nonfinite nucleus");
        }
        for (std::size_t a = 0; a < nu.size(); ++a)
            for (std::size_t b = 0; b < a; ++b)
                if (nu[a].Z && nu[b].Z && nu[a].pos[0] == nu[b].pos[0]
                    && nu[a].pos[1] == nu[b].pos[1]
                    && nu[a].pos[2] == nu[b].pos[2])
                    throw std::invalid_argument(
                        "CoreDerivatives: coincident charged nuclei");
        int max_cart = 0;
        loc.push_back(0);
        storage.resize(sh.size());
        local.resize(sh.size());
        for (std::size_t s = 0; s < sh.size(); ++s) {
            auto& v = shells[s];
            if (v.l < 0 || v.l > kMaxLOrbital || v.n_cart != n_cart_of(v.l)
                || v.n_prim <= 0 || !v.alpha || !v.coeff || v.ao_start != ncart)
                throw std::invalid_argument("CoreDerivatives: invalid shell or "
                                            "noncontiguous Cartesian AO order");
            for (double x : v.center)
                if (!std::isfinite(x))
                    throw std::invalid_argument(
                        "CoreDerivatives: nonfinite shell center");
            for (int p = 0; p < v.n_prim; ++p)
                if (!std::isfinite(v.alpha[p]) || v.alpha[p] <= 0
                    || !std::isfinite(v.coeff[p]))
                    throw std::invalid_argument(
                        "CoreDerivatives: invalid primitive");
            storage[s].assign(v.alpha, v.alpha + v.n_prim);
            storage[s].insert(storage[s].end(), v.coeff, v.coeff + v.n_prim);
            v.alpha = storage[s].data();
            v.coeff = v.alpha + v.n_prim;
            max_cart = std::max(max_cart, v.n_cart);
            ncart += v.n_cart;
            loc.push_back(loc.back() + (sph ? 2 * v.l + 1 : v.n_cart));
        }
        nao = loc.back();
        components = 14 + 3 * nu.size();
        const std::size_t cells =
            checked_product(components, max_cart * max_cart);
        const std::size_t per_worker =
            checked_product(2 * cells + 9 * sh.size() + 9 * nu.size(),
                            sizeof(double))
            + sizeof(Recurrence);
        const std::size_t transform_bytes =
            sph ? checked_product(checked_product(ncart, nao), sizeof(double))
                : 0;
        const std::size_t pair_count = sh.size() * (sh.size() + 1) / 2;
        const std::size_t descriptors =
            checked_product(pair_count, sizeof(Pair) + 2 * sizeof(int))
            + (pair_count / batch + pairKinds) * sizeof(std::vector<int>);
        std::size_t fixed = sizeof(Impl)
                            + sh.size()
                                  * (sizeof(native::ShellBlock)
                                     + 2 * sizeof(std::vector<double>))
                            + nu.size() * sizeof(native::Atom)
                            + (sh.size() + 1) * sizeof(int)
                            + (9 * sh.size() + 9 * nu.size()) * sizeof(double);
        for (const auto& x : storage)
            fixed += x.size() * sizeof(double);
        if (sph)
            for (const auto& x : shells)
                fixed += x.n_cart * (2 * x.l + 1) * sizeof(double);
        bytes = transform_bytes + descriptors + fixed;
        if (bytes > limit || per_worker > limit - bytes)
            throw std::length_error("CoreDerivatives: workspace budget cannot "
                                    "admit one bounded worker");
        workers = std::min<std::size_t>(omp_get_max_threads(),
                                        (limit - bytes) / per_worker);
        bytes += workers * per_worker;
        const CartToSph tables;
        if (sph)
            transform.assign(std::size_t(ncart) * nao, 0.);
        for (std::size_t s = 0; s < sh.size() && sph; ++s) {
            const auto& v = shells[s];
            const int ns = 2 * v.l + 1;
            auto& c = local[s];
            c.resize(v.n_cart * ns);
            if (c2s) {
                for (int i = 0; i < v.n_cart; ++i)
                    for (int j = 0; j < ns; ++j) {
                        const double t =
                            c2s[std::size_t(v.ao_start + i) * nao + loc[s] + j];
                        if (!std::isfinite(t))
                            throw std::invalid_argument(
                                "CoreDerivatives: nonfinite stored c2s");
                        c[i * ns + j] = t;
                    }
            } else {
                double ov[pairCells] = {};
                native::overlap_block(v, v, ov);
                const auto& m = tables.block(v.l);
                for (int j = 0; j < ns; ++j) {
                    double norm = 0;
                    for (int i = 0; i < v.n_cart; ++i)
                        c[i * ns + j] =
                            m(i, j) / std::sqrt(ov[i * v.n_cart + i]);
                    for (int i = 0; i < v.n_cart; ++i)
                        for (int k = 0; k < v.n_cart; ++k)
                            norm += c[i * ns + j] * ov[i * v.n_cart + k]
                                    * c[k * ns + j];
                    if (!(norm > 0) || !std::isfinite(norm))
                        throw std::invalid_argument(
                            "CoreDerivatives: zero/invalid contraction norm");
                    for (int i = 0; i < v.n_cart; ++i)
                        c[i * ns + j] /= std::sqrt(norm);
                }
            }
            for (int i = 0; i < v.n_cart; ++i)
                for (int j = 0; j < ns; ++j)
                    transform[std::size_t(v.ao_start + i) * nao + loc[s] + j] =
                        c[i * ns + j];
        }
        if (sph && c2s)
            for (std::size_t i = 0; i < transform.size(); ++i)
                if (c2s[i] != transform[i])
                    throw std::invalid_argument("CoreDerivatives: stored c2s "
                                                "must be shell block diagonal");
        pairs.reserve(pair_count);
        batches.reserve(pair_count / batch + pairKinds);
        std::array<std::vector<int>, pairKinds> classes;
        for (int a = 0; a < int(sh.size()); ++a)
            for (int b = 0; b <= a; ++b) {
                const int nr = loc[a + 1] - loc[a], nc = loc[b + 1] - loc[b];
                classes[shells[a].l * shellKinds + shells[b].l].push_back(
                    pairs.size());
                pairs.push_back({a, b, nr, nc, total});
                total += checked_product(components, nr * nc);
            }
        for (auto& cls : classes)
            for (std::size_t i = 0; i < cls.size(); i += batch)
                batches.emplace_back(cls.begin() + i,
                                     cls.begin()
                                         + std::min(cls.size(), i + batch));
        auto prepare = [&](Response& r) {
            r.kinetic_basis.resize(3 * sh.size());
            r.attraction_basis.resize(3 * sh.size());
            r.attraction_operator.resize(3 * nu.size());
            r.nuclear.resize(3 * nu.size());
            r.combined.resize(3 * (sh.size() + nu.size()));
        };
        prepare(result);
        scratch.resize(workers);
        for (auto& s : scratch) {
            s.cart.resize(cells);
            s.block.resize(cells);
            prepare(s.response);
        }
        // Reconcile actual retained capacities, including descriptors and deep
        // input snapshots, rather than reporting just a matrix-size estimate.
        bytes = sizeof(Impl) + workers * sizeof(Recurrence);
        const auto vector_bytes = [](const auto& x) {
            return x.capacity()
                   * sizeof(typename std::decay_t<decltype(x)>::value_type);
        };
        bytes += vector_bytes(transform) + vector_bytes(shells)
                 + vector_bytes(nuclei) + vector_bytes(loc)
                 + vector_bytes(pairs) + vector_bytes(storage)
                 + vector_bytes(local) + vector_bytes(batches)
                 + vector_bytes(scratch);
        for (const auto* rows : {&storage, &local})
            for (const auto& x : *rows)
                bytes += vector_bytes(x);
        for (const auto& x : batches)
            bytes += vector_bytes(x);
        auto response_bytes = [&](const Response& r) {
            for (const auto* x :
                 {&r.kinetic_basis, &r.attraction_basis, &r.attraction_operator,
                  &r.nuclear, &r.combined})
                bytes += vector_bytes(*x);
        };
        response_bytes(result);
        for (const auto& s : scratch) {
            bytes += vector_bytes(s.cart) + vector_bytes(s.block);
            response_bytes(s.response);
        }
        if (bytes > limit)
            throw std::length_error(
                "CoreDerivatives: retained capacities exceed workspace budget");
    }
    void block(int a, int b, double* cart, double* out) const {
        const auto& A = shells[a];
        const auto& B = shells[b];
        cartesian_pair(A, B, nuclei, cart);
        const int nr = loc[a + 1] - loc[a], nc = loc[b + 1] - loc[b],
                  n = nr * nc;
        if (!spherical) {
            std::copy_n(cart, components * n, out);
            return;
        }
        // libcint c2s_sph_1e: ket then bra; the stored C is also the dual
        // of the density transformation C P C^T used by direct integrals.
        double ket[pairCells];
        const auto& ca = local[a];
        const auto& cb = local[b];
        for (int c = 0; c < components; ++c) {
            const double* v = cart + c * A.n_cart * B.n_cart;
            for (int i = 0; i < A.n_cart; ++i)
                for (int j = 0; j < nc; ++j) {
                    double x = 0;
                    for (int k = 0; k < B.n_cart; ++k)
                        x += v[i * B.n_cart + k] * cb[k * nc + j];
                    ket[i * nc + j] = x;
                }
            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < nc; ++j) {
                    double x = 0;
                    for (int k = 0; k < A.n_cart; ++k)
                        x += ca[k * nr + i] * ket[k * nc + j];
                    out[c * n + i * nc + j] = x;
                }
        }
    }
    static void clear(Response& r) {
        r.kinetic_energy = r.attraction_energy = r.nuclear_energy = 0;
        for (auto* v : {&r.kinetic_basis, &r.attraction_basis,
                        &r.attraction_operator, &r.nuclear, &r.combined})
            std::fill(v->begin(), v->end(), 0.);
    }
};
CoreDerivatives::CoreDerivatives(const std::vector<native::ShellBlock>& s,
                                 const std::vector<native::Atom>& n, bool sph,
                                 std::size_t lim, std::size_t bat,
                                 const double* c)
    : impl_(std::make_unique<Impl>(s, n, sph, lim, bat, c)) {}
CoreDerivatives::~CoreDerivatives() = default;
void CoreDerivatives::reset_geometry(const std::vector<native::ShellBlock>& s,
                                     const std::vector<native::Atom>& n,
                                     bool sph, const double* c) {
    auto next =
        std::make_unique<Impl>(s, n, sph, impl_->limit, impl_->batch, c);
    impl_.swap(next);
}
const CoreDerivatives::Response& CoreDerivatives::evaluate(const double* p,
                                                           double* out) {
    auto& v = *impl_;
    if (!p)
        throw std::invalid_argument(
            "CoreDerivatives: missing spin-summed density");
    if (out) {
        const auto a = reinterpret_cast<std::uintptr_t>(p),
                   b = reinterpret_cast<std::uintptr_t>(out);
        if (a < b + v.total * sizeof(double)
            && b < a + std::size_t(v.nao) * v.nao * sizeof(double))
            throw std::invalid_argument("CoreDerivatives: aliased publication");
    }
    for (int i = 0; i < v.nao; ++i)
        for (int j = 0; j <= i; ++j)
            if (!std::isfinite(p[std::size_t(i) * v.nao + j])
                || !std::isfinite(p[std::size_t(j) * v.nao + i])
                || std::abs(p[std::size_t(i) * v.nao + j]
                            - p[std::size_t(j) * v.nao + i])
                       > 1e-12)
                throw std::invalid_argument(
                    "CoreDerivatives: density must be finite and symmetric");
    Impl::clear(v.result);
    for (auto& s : v.scratch)
        Impl::clear(s.response);
#pragma omp parallel num_threads(v.workers)
    {
        auto& s = v.scratch[omp_get_thread_num()];
        auto& r = s.response;
#pragma omp for schedule(dynamic, 1)
        for (std::size_t batch = 0; batch < v.batches.size(); ++batch)
            for (int index : v.batches[batch]) {
                const auto& q = v.pairs[index];
                v.block(q.bra, q.ket, s.cart.data(), s.block.data());
                const int n = q.rows * q.cols;
                const double factor = q.bra == q.ket ? 1. : 2.;
                if (out)
                    std::copy_n(s.block.data(), v.components * n,
                                out + q.offset);
                for (int i = 0; i < q.rows; ++i)
                    for (int j = 0; j < q.cols; ++j) {
                        const int k = i * q.cols + j;
                        const double d =
                            factor
                            * p[std::size_t(v.loc[q.bra] + i) * v.nao
                                + v.loc[q.ket] + j];
                        r.kinetic_energy += d * s.block[k];
                        r.attraction_energy += d * s.block[n + k];
                        for (int x = 0; x < 3; ++x) {
                            r.kinetic_basis[3 * q.bra + x] +=
                                d * s.block[(2 + x) * n + k];
                            r.kinetic_basis[3 * q.ket + x] +=
                                d * s.block[(5 + x) * n + k];
                            r.attraction_basis[3 * q.bra + x] +=
                                d * s.block[(8 + x) * n + k];
                            r.attraction_basis[3 * q.ket + x] +=
                                d * s.block[(11 + x) * n + k];
                        }
                        for (std::size_t c = 0; c < v.nuclei.size() * 3; ++c)
                            r.attraction_operator[c] +=
                                d * s.block[(14 + c) * n + k];
                    }
            }
    }
    for (const auto& s : v.scratch) {
        v.result.kinetic_energy += s.response.kinetic_energy;
        v.result.attraction_energy += s.response.attraction_energy;
        for (std::size_t i = 0; i < v.result.kinetic_basis.size(); ++i) {
            v.result.kinetic_basis[i] += s.response.kinetic_basis[i];
            v.result.attraction_basis[i] += s.response.attraction_basis[i];
        }
        for (std::size_t i = 0; i < v.result.attraction_operator.size(); ++i)
            v.result.attraction_operator[i] +=
                s.response.attraction_operator[i];
    }
    // PySCF grad_nuc: -Za Zb (Ra-Rb)/r³; no force/gradient sign mixing.
    for (std::size_t a = 0; a < v.nuclei.size(); ++a)
        for (std::size_t b = 0; b < a; ++b) {
            const auto& A = v.nuclei[a];
            const auto& B = v.nuclei[b];
            if (!A.Z || !B.Z)
                continue;
            double rr = 0;
            for (int x = 0; x < 3; ++x)
                rr += (A.pos[x] - B.pos[x]) * (A.pos[x] - B.pos[x]);
            const double e = double(A.Z) * B.Z / std::sqrt(rr);
            v.result.nuclear_energy += e;
            for (int x = 0; x < 3; ++x) {
                const double g = -e / rr * (A.pos[x] - B.pos[x]);
                v.result.nuclear[3 * a + x] += g;
                v.result.nuclear[3 * b + x] -= g;
            }
        }
    for (std::size_t i = 0; i < v.result.kinetic_basis.size(); ++i)
        v.result.combined[i] =
            v.result.kinetic_basis[i] + v.result.attraction_basis[i];
    for (std::size_t i = 0; i < v.result.nuclear.size(); ++i)
        v.result.combined[v.result.kinetic_basis.size() + i] =
            v.result.nuclear[i] + v.result.attraction_operator[i];
    return v.result;
}
std::vector<double> CoreDerivatives::inspect(int a, int b) const {
    auto& v = *impl_;
    if (a < 0 || b < 0 || a >= int(v.shells.size())
        || b >= int(v.shells.size()))
        throw std::out_of_range("CoreDerivatives: shell index");
    std::vector<double> out(v.components * (v.loc[a + 1] - v.loc[a])
                            * (v.loc[b + 1] - v.loc[b]));
    v.block(a, b, v.scratch[0].cart.data(), out.data());
    return out;
}
const std::vector<CoreDerivatives::Pair>& CoreDerivatives::pairs() const {
    return impl_->pairs;
}
const CoreDerivatives::Response& CoreDerivatives::response() const {
    return impl_->result;
}
int CoreDerivatives::n_ao() const { return impl_->nao; }
std::size_t CoreDerivatives::output_size() const { return impl_->total; }
std::size_t CoreDerivatives::workspace_bytes() const { return impl_->bytes; }
std::size_t CoreDerivatives::batch_pairs() const { return impl_->batch; }
const std::vector<double>& CoreDerivatives::cart_to_spherical() const {
    return impl_->transform;
}
} // namespace ATV::cpu::scf::internal
