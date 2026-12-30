#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include <algorithm>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf
{

// Canonical RHF form of the (T) triples. F_vo vanishes. The energy path uses O(o^3)
// private storage per worker after packing the integrals and doubles.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
double CcsdSpatialCycle::triples(internal::TriplesResponse* response) const
{
    if (response)
    {
        const int n = no + nv;
        response->singles = xt::zeros<double>({no, nv});
        response->doubles = xt::zeros<double>({no, no, nv, nv});
        response->fock = xt::zeros<double>({n, n});
        response->integral = xt::zeros<double>({n, n, n, n});
    }
    if (no < 2 || nv < 2)
        return 0.;
    using linalg::internal::gemm;
    const int oo = no * no;
    const auto cube = No * No * No;
    std::vector<double> doubles(Nv * Nv * oo);
    std::vector<double> ovvv(Nv * Nv * No * Nv);
    std::vector<double> ovoo(Nv * cube);
    for (int a = 0; a < nv; ++a)
    {
        for (int i = 0; i < no; ++i)
        {
            for (int j = 0; j < no; ++j)
            {
                for (int m = 0; m < no; ++m)
                    ovoo[a * cube + (static_cast<std::size_t>(i) * no + j) * no + m] = eri(i, no + a, j, m);
            }
            for (int b = 0; b < nv; ++b)
            {
                for (int f = 0; f < nv; ++f)
                    ovvv[((a * Nv + b) * No + i) * Nv + f] = eri(i, no + a, no + f, no + b);
                for (int j = 0; j < no; ++j)
                    doubles[(a * Nv + b) * oo + static_cast<std::size_t>(i) * no + j] = t2(j, i, a, b);
            }
        }
    }
    constexpr int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    // For a repeated virtual, group permutations with identical (x,y,u).
    // Each pair shares both contractions but contributes twice, with
    // different occupied strides. The all-equal case is excluded below.
    constexpr int equal_ab[] = {0, 2, 1, 3, 4, 5};
    // The response sweeps all c, including a == c with b distinct.
    constexpr int equal_ac[] = {0, 5, 1, 4, 2, 3};
    constexpr int equal_bc[] = {0, 1, 2, 4, 3, 5};
    // Three strides per permutation replace six lookups per occupied
    // triple. For zero singles (in particular MP4) both projected
    // moments are identical, so accumulate just W with contiguous stores.
    const bool singles = std::ranges::any_of(t1, [](double value) { return value != 0.; });
    const std::size_t stride[] = {No * No, No, 1};
    // The fixed-amplitude derivatives are independent of Lambda. With
    // U=W+V the ordered sum is D W·P(U)/3. Each of the six simultaneous
    // permutations gives the same contraction, so reversing the connected
    // numerator uses 2 P(W+U), the disconnected one P(W) (including 1/2).
    // J. Chem. Phys. 147, 044104 (2017). Retain only a sweep of c for
    // the off-diagonal virtual Fock adjoint, O(v o^3) per worker.
    double energy_t = 0.;
#pragma omp parallel reduction(+ : energy_t)
    {
        std::vector<double> w(cube);
        // The response reuses z for the cyclic adjoint even when U = W.
        std::vector<double> z(singles || response ? cube : 0);
        const auto& moment = singles ? z : w;
        std::vector<double> tmp(cube);
        std::vector<double> ustack(response ? Nv * cube : 0);
        std::vector<double> pw(ustack.size());
        std::vector<double> goo(response ? oo : 0);
        std::vector<double> gvv(response ? Nv * Nv : 0);
        std::vector<double> exchanged(response ? cube : 0);
        std::vector<double> particle(response ? 2 * No * Nv : 0);
        std::vector<double> hole(response ? 2 * cube : 0);
        std::vector<double> source(response ? 2 * Nv * oo : 0);
        // W_abc(i,j,k) = W_bac(j,i,k), likewise U and their spin projections.
        // Form v(v+1)/2 panels for the response and differentiate both orders.
        // Pairs of fixed (a+b) mod v are disjoint, so each worker owns both
        // output slices until the barrier. Energy alone still sorts a >= b >= c.
        for (int round = 0; round < (response ? nv : 1); ++round)
        {
#pragma omp for schedule(dynamic)
            for (int group = 0; group < (response ? nv : nv * nv); ++group)
            {
                const int a = response ? group : group / nv;
                const int b = response ? (round + nv - a) % nv : group % nv;
                if (b > a)
                    continue;
                const int orders = a == b ? 1 : 2;
                std::ranges::fill(hole, 0.);
                std::ranges::fill(source, 0.);
                std::ranges::fill(particle, 0.);
                for (int c = 0; c < (response ? nv : b + 1); ++c)
                {
                    if (a == c && b == c)
                    {
                        if (response)
                        {
                            std::fill_n(ustack.data() + c * cube, cube, 0.);
                            std::fill_n(pw.data() + c * cube, cube, 0.);
                        }
                        continue; // Pauli exclusion
                    }
                    const int abc[] = {a, b, c};
                    std::ranges::fill(w, 0.);
                    std::ranges::fill(z, 0.);
                    const int* pairs = a == b ? equal_ab : (b == c ? equal_bc : (a == c ? equal_ac : nullptr));
                    for (int p = 0; p < 6; ++p)
                    {
                        const auto& axes = perm[pairs ? pairs[p] : p];
                        const int x = abc[axes[0]];
                        const int y = abc[axes[1]];
                        const int u = abc[axes[2]];
                        if (!pairs || p % 2 == 0)
                        {
                            gemm('N', 'N', oo, no, nv, 1., &doubles[u * Nv * oo], oo, &ovvv[(x * Nv + y) * No * Nv], nv,
                                 0., tmp.data(), oo);
                            gemm('T', 'N', no, oo, no, -1., &doubles[(y * Nv + u) * oo], no, &ovoo[x * cube], no, 1.,
                                 tmp.data(), no);
                        }
                        if (!singles)
                        {
                            // Gather the permuted source into consecutive W elements.
                            std::size_t step[3]{};
                            step[axes[0]] = oo;
                            step[axes[1]] = no;
                            step[axes[2]] = 1;
                            for (int i = 0; i < no; ++i)
                            {
                                for (int j = 0; j < no; ++j)
                                {
                                    const auto src = i * step[0] + j * step[1];
                                    const auto dst = (i * No + j) * No;
                                    for (int k = 0; k < no; ++k)
                                        w[dst + k] += tmp[src + k * step[2]];
                                }
                            }
                            continue;
                        }
                        // Scatter by the inverse permutation. Each source axis advances
                        // the stride of its destination axis, constant across the cube.
                        const auto di = stride[axes[0]];
                        const auto dj = stride[axes[1]];
                        const auto dk = stride[axes[2]];
                        for (int i = 0; i < no; ++i)
                        {
                            for (int j = 0; j < no; ++j)
                            {
                                const double v = .5 * eri(i, no + x, j, no + y);
                                for (int k = 0; k < no; ++k)
                                {
                                    const auto r = (i * No + j) * No + k;
                                    const auto dst = i * di + j * dj + k * dk;
                                    w[dst] += tmp[r];
                                    z[dst] += tmp[r] + v * t1(k, u);
                                }
                            }
                        }
                    }
                    double sum = 0.;
                    for (int i = 0; i < no; ++i)
                    {
                        for (int j = 0; j < no; ++j)
                        {
                            for (int k = 0; k < no; ++k)
                            {
                                const auto ijk = (i * No + j) * No + k;
                                const auto ikj = (i * No + k) * No + j;
                                const auto jik = (j * No + i) * No + k;
                                const auto jki = (j * No + k) * No + i;
                                const auto kij = (k * No + i) * No + j;
                                const auto kji = (k * No + j) * No + i;
                                const double r = 4 * moment[ijk] + moment[jki] + moment[kij] -
                                                 2 * (moment[ikj] + moment[jik] + moment[kji]);
                                const double inv = 1. / (eia(i, a) + eia(j, b) + eia(k, c));
                                sum += w[ijk] * r * inv;
                                if (response)
                                {
                                    const double spin =
                                        (4 * w[ijk] + w[jki] + w[kij] - 2 * (w[ikj] + w[jik] + w[kji])) * inv;
                                    tmp[ijk] = 2 * (spin + r * inv);
                                    if (a != b)
                                    {
                                        exchanged[jik] = tmp[ijk];
                                        response->singles(j, b) += spin * eri(i, no + a, k, no + c);
                                        response->fock(no + b, j) += spin * t2(i, k, a, c);
                                        response->integral(j, no + b, i, no + a) += spin * t1(k, c);
                                    }
                                    pw[c * cube + ijk] = spin;
                                    ustack[c * cube + ijk] = moment[ijk] * inv;
                                    response->singles(i, a) += spin * eri(j, no + b, k, no + c);
                                    response->fock(no + a, i) += spin * t2(j, k, b, c);
                                    response->integral(i, no + a, j, no + b) += spin * t1(k, c);
                                }
                            }
                        }
                    }
                    energy_t += (response ? orders / 3. : a == b || b == c ? 1. : 2.) * sum;
                    if (!response)
                        continue;
                    // Contract the occupied Fock derivative on k instead of i.
                    // Both Fock products now leave the third pair free, so the
                    // exchanged panel contributes the identical matrix.
                    gemm('N', 'T', no, no, oo, -orders, pw.data() + c * cube, no, ustack.data() + c * cube, no, 1.,
                         goo.data(), no);
                    for (int order = 0; order < orders; ++order)
                    {
                        const int y = order == 0 ? b : a;
                        const auto* adj = order == 0 ? tmp.data() : exchanged.data();
                        auto* amplitudes = source.data() + order * Nv * oo;
                        gemm('T', 'N', nv, no, oo, 1., &doubles[c * Nv * oo], oo, adj, oo, 1.,
                             particle.data() + order * No * Nv, nv);
                        gemm('N', 'N', no, oo, no, -1., &doubles[(y * Nv + c) * oo], no, adj, no, 1.,
                             hole.data() + order * cube, no);
                        // Cycle the three pairs on the amplitude side.
                        for (std::size_t i = 0; i < No; ++i)
                        {
                            for (std::size_t j = 0; j < No; ++j)
                            {
                                for (std::size_t k = 0; k < No; ++k)
                                {
                                    w[(i * No + j) * No + k] = adj[(k * No + i) * No + j];
                                    z[(i * No + j) * No + k] = adj[(j * No + k) * No + i];
                                }
                            }
                        }
                        gemm('N', 'T', oo, nv, no, 1., w.data(), oo, &ovvv[(y * Nv + c) * No * Nv], nv, 1., amplitudes,
                             oo);
                        gemm('N', 'T', no, no, oo, -1., &ovoo[c * cube], no, z.data(), no, 1., amplitudes + y * No * No,
                             no);
                    }
                }
                if (!response)
                    continue;
                gemm('T', 'N', nv, nv, static_cast<int>(cube), orders, pw.data(), static_cast<int>(cube), ustack.data(),
                     static_cast<int>(cube), 1., gvv.data(), nv);
                for (int order = 0; order < orders; ++order)
                {
                    const int x = order == 0 ? a : b;
                    const int y = order == 0 ? b : a;
                    for (int i = 0; i < no; ++i)
                    {
                        for (int f = 0; f < nv; ++f)
                            response->integral(i, no + x, no + f, no + y) = particle[(order * No + i) * Nv + f];
                        for (int j = 0; j < no; ++j)
                        {
                            for (int m = 0; m < no; ++m)
                                response->integral(i, no + x, j, m) += hole[((order * No + i) * No + j) * No + m];
                            for (int f = 0; f < nv; ++f)
                                response->doubles(i, j, x, f) += source[((order * Nv + f) * No + j) * No + i];
                        }
                    }
                }
            }
        }
        if (response)
        {
#pragma omp critical(ccsd_triples_fock)
            {
                for (int i = 0; i < no; ++i)
                {
                    for (int j = 0; j < no; ++j)
                        response->fock(i, j) += goo[i * no + j];
                }
                for (int a = 0; a < nv; ++a)
                {
                    for (int b = 0; b < nv; ++b)
                        response->fock(no + a, no + b) += gvv[a * nv + b];
                }
            }
        }
    }
    return energy_t;
}
} // namespace ATV::cpu::scf
