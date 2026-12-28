#include "atomiverse/cpu/scf/internal/vv10.h"
#include "atomiverse/cpu/scf/internal/xc_density.h"
#include <numbers>
#include <omp.h>

namespace ATV::cpu::scf::internal {
using Batch = xsimd::batch<double>;
void VV10::prepare(size_t points, int nao) {
    for (auto* a : {&x, &y, &z, &q, &omega, &kappa, &n, &s, &density, &vn, &vs})
        a->resize(points + Batch::size);
    grad.resize(3 * points);
    index.resize(points);
    scratch.resize(omp_get_max_threads());
    for (auto& w : scratch) {
        for (auto* a : {&w.f, &w.u, &w.w})
            a->resize(points + Batch::size);
        w.p.resize(size_t(nao) * nao);
        w.t.resize(size_t(nao) * XCGridBasis::kBlockSize);
        w.block.resize(w.p.size());
        w.local.resize(w.p.size());
    }
}

double VV10::add(const XCGridBasis& basis, const MolecularGrid& grid,
                 const RealMatrix& alpha, const RealMatrix& beta,
                 RealMatrix& potential) {
    const int N = alpha.shape()[0];
    std::fill(density.begin(), density.end(), 0.);
#pragma omp parallel for num_threads(scratch.size())
    for (const auto& b : basis.blocks) {
        const int m = b.ao.size();
        if (!m)
            continue;
        auto& w = scratch[omp_get_thread_num()];
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < m; ++i)
                w.p[j * m + i] =
                    alpha(b.ao[i], b.ao[j]) + beta(b.ao[i], b.ao[j]);
        const double* d[] = {b.dx.data(), b.dy.data(), b.dz.data()};
        contract_xc_density(b.ng, m, b.phi.data(), d, w.p.data(), w.t.data(),
                            density.data() + b.g0, grad.data() + 3 * b.g0,
                            nullptr);
    }
    // LibXC HYB_MGGA_XC_WB97M_V has one term with unit multiplier.
    constexpr double pi = std::numbers::pi, bpar = 6., C = .01;
    const double shift = std::pow(3 / (bpar * bpar), .75) / 32;
    const double scale = 1.5 * pi * bpar * std::pow(9 * pi, -1. / 6);
    size_t count = 0;
    std::fill(vn.begin(), vn.end(), 0.);
    std::fill(vs.begin(), vs.end(), 0.);
    for (const auto& b : basis.blocks)
        for (int g = 0; g < b.ng; ++g) {
            const int k = b.g0 + g;
            if (density[k] < 1e-8)
                continue;
            const auto& p = grid.points[k];
            const auto i = count++;
            index[i] = k;
            x[i] = p.x;
            y[i] = p.y;
            z[i] = p.z;
            n[i] = density[k];
            q[i] = n[i] * p.weight;
            s[i] = 0;
            for (int a = 0; a < 3; ++a) {
                const double u = grad[3 * b.g0 + a * b.ng + g];
                s[i] += u * u;
            }
            const double t = s[i] / (n[i] * n[i]);
            omega[i] = std::sqrt(C * t * t + 4 * pi * n[i] / 3);
            kappa[i] = scale * std::pow(n[i], 1. / 6);
        }
    // Zero-weight padding keeps the last SIMD batch finite even on reuse.
    for (size_t j = count; j % Batch::size; ++j) {
        x[j] = y[j] = z[j] = q[j] = omega[j] = 0;
        kappa[j] = 1;
    }
    double energy = 0;
    // The VXC_vv10nlc denominator is symmetric. Visit off-diagonal
    // tiles once, accumulating both derivatives in thread-private arrays.
    // Full diagonal tiles include self interactions exactly once.
    constexpr size_t tile = 128;
    static_assert(tile % Batch::size == 0);
    for (auto& work : scratch)
        for (auto* a : {&work.f, &work.u, &work.w})
            std::fill(a->begin(), a->end(), 0.);
#pragma omp parallel for num_threads(scratch.size()) schedule(dynamic, 1)
    for (size_t ii = 0; ii < count; ii += tile) {
        auto& work = scratch[omp_get_thread_num()];
        auto accumulate = [&]<bool reverse>(size_t jj) {
            for (size_t i = ii; i < std::min(ii + tile, count); ++i) {
                Batch f(0.), u(0.), w(0.);
                for (size_t j = jj; j < std::min(jj + tile, count);
                     j += Batch::size) {
                    auto load = [j](const Buffer& a) {
                        return Batch::load_aligned(a.data() + j);
                    };
                    auto dx = Batch(x[i]) - load(x), dy = Batch(y[i]) - load(y),
                         dz = Batch(z[i]) - load(z);
                    auto d = dx * dx + dy * dy + dz * dz;
                    auto g = Batch(kappa[i]) + Batch(omega[i]) * d,
                         h = load(kappa) + load(omega) * d;
                    // Each Newton step squares the relative error. Three
                    // steps take the xsimd 1.5 * 2^-12 bound below FP64 epsilon.
                    const auto denominator = g * h * (g + h);
                    auto r = xsimd::reciprocal(denominator);
                    for (int step = 0; step < 3; ++step)
                        r = xsimd::fma(
                            r, xsimd::fnma(denominator, r, Batch(1.)), r);
                    auto t = load(q) * r;
                    auto a = t * h * (g + g + h) * r;
                    f += t;
                    u += a;
                    w += d * a;
                    if constexpr (reverse) {
                        auto v = Batch(q[i]) * r;
                        auto b = v * g * (h + h + g) * r;
                        (load(work.f) + v).store_aligned(work.f.data() + j);
                        (load(work.u) + b).store_aligned(work.u.data() + j);
                        (load(work.w) + d * b).store_aligned(work.w.data() + j);
                    }
                }
                work.f[i] += xsimd::reduce_add(f);
                work.u[i] += xsimd::reduce_add(u);
                work.w[i] += xsimd::reduce_add(w);
            }
        };
        accumulate.operator()<false>(ii);
        for (size_t jj = ii + tile; jj < count; jj += tile)
            accumulate.operator()<true>(jj);
    }
#pragma omp parallel for reduction(+ : energy)
    for (size_t i = 0; i < count; ++i) {
        double F = 0., U = 0., W = 0.;
        for (const auto& work : scratch) {
            F += work.f[i];
            U += work.u[i];
            W += work.w[i];
        }
        F *= -1.5;
        const double t = s[i] / (n[i] * n[i]);
        energy += q[i] * (shift + .5 * F);
        vn[index[i]] =
            shift + F
            + 1.5
                  * (U * kappa[i] / 6
                     + W * (2 * pi * n[i] / 3 - 2 * C * t * t) / omega[i]);
        vs[index[i]] = 1.5 * W * C * t / (n[i] * omega[i]);
    }
    for (auto& w : scratch)
        std::fill(w.local.begin(), w.local.end(), 0.);
#pragma omp parallel for num_threads(scratch.size())
    for (const auto& b : basis.blocks) {
        const int m = b.ao.size(), ng = b.ng;
        if (!m)
            continue;
        auto& w = scratch[omp_get_thread_num()];
        const double* d[] = {b.dx.data(), b.dy.data(), b.dz.data()};
        for (int j = 0; j < m; ++j)
            for (int g = 0; g < ng; ++g) {
                const int k = b.g0 + g, l = j * ng + g;
                double dot = 0;
                for (int a = 0; a < 3; ++a)
                    dot += grad[3 * b.g0 + a * ng + g] * d[a][l];
                w.t[l] = grid.points[k].weight
                         * (.5 * vn[k] * b.phi.data()[l] + 2 * vs[k] * dot);
            }
        linalg::internal::gemm('T', 'N', m, m, ng, 1., b.phi.data(), ng,
                               w.t.data(), ng, 0., w.block.data(), m);
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < m; ++i)
                w.local[b.ao[j] * N + b.ao[i]] +=
                    w.block[j * m + i] + w.block[i * m + j];
    }
    for (const auto& w : scratch)
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                potential(i, j) += w.local[j * N + i];
    return energy;
}
} // namespace ATV::cpu::scf::internal
