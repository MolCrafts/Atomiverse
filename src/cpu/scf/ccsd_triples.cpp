#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include <algorithm>
#include <array>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf
{

// Canonical RHF form of the (T) triples. F_vo vanishes. Pack once so each
// virtual triple needs only O(o^3) private storage, irrespective of the number
// of virtuals.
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
    std::vector<std::array<int, 6>> offsets(cube);
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int k = 0; k < no; ++k)
            {
                const int idx[] = {i, j, k};
                for (int p = 0; p < 6; ++p)
                {
                    const auto& q = perm[p];
                    offsets[(i * no + j) * no + k][p] = (idx[q[0]] * no + idx[q[1]]) * no + idx[q[2]];
                }
            }
        }
    }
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
        std::vector<double> z(cube);
        std::vector<double> tmp(cube);
        std::vector<double> ustack(response ? Nv * cube : 0);
        std::vector<double> pw(ustack.size());
        std::vector<double> goo(response ? oo : 0);
        std::vector<double> gvv(response ? Nv * Nv : 0);
        std::vector<double> particle(response ? No * Nv : 0);
        std::vector<double> hole(response ? cube : 0);
        std::vector<double> source(response ? Nv * oo : 0);
#pragma omp for schedule(dynamic)
        for (int group = 0; group < (response ? nv : nv * nv); ++group)
        {
            // Energy-only tasks own one sorted pair. A response task owns
            // the entire a panel to avoid reducing quartic arrays.
            const int a = response ? group : group / nv;
            const int first = response ? 0 : group % nv;
            if (!response && first > a)
                continue;
            std::ranges::fill(hole, 0.);
            std::ranges::fill(source, 0.);
            for (int b = first; b < (response ? nv : first + 1); ++b)
            {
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
                    for (int p = 0; p < 6; ++p)
                    {
                        const int x = abc[perm[p][0]];
                        const int y = abc[perm[p][1]];
                        const int u = abc[perm[p][2]];
                        gemm('N', 'N', oo, no, nv, 1., &doubles[u * Nv * oo], oo, &ovvv[(x * Nv + y) * No * Nv], nv, 0.,
                             tmp.data(), oo);
                        gemm('T', 'N', no, oo, no, -1., &doubles[(y * Nv + u) * oo], no, &ovoo[x * cube], no, 1.,
                             tmp.data(), no);
                        for (int i = 0; i < no; ++i)
                        {
                            for (int j = 0; j < no; ++j)
                            {
                                const double v = .5 * eri(i, no + x, j, no + y);
                                for (int k = 0; k < no; ++k)
                                {
                                    const int r = (i * no + j) * no + k;
                                    // Scatter to the inverse simultaneous permutation.
                                    const int dst = offsets[r][p == 3 ? 4 : p == 4 ? 3 : p];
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
                                const auto& q = offsets[(i * no + j) * no + k];
                                const double r = 4 * z[q[0]] + z[q[3]] + z[q[4]] - 2 * (z[q[1]] + z[q[2]] + z[q[5]]);
                                const double inv = 1. / (eia(i, a) + eia(j, b) + eia(k, c));
                                sum += w[q[0]] * r * inv;
                                if (response)
                                {
                                    const double spin =
                                        (4 * w[q[0]] + w[q[3]] + w[q[4]] - 2 * (w[q[1]] + w[q[2]] + w[q[5]])) * inv;
                                    tmp[q[0]] = 2 * (spin + r * inv);
                                    pw[c * cube + q[0]] = spin;
                                    ustack[c * cube + q[0]] = z[q[0]] * inv;
                                    response->singles(i, a) += spin * eri(j, no + b, k, no + c);
                                    response->fock(no + a, i) += spin * t2(j, k, b, c);
                                    response->integral(i, no + a, j, no + b) += spin * t1(k, c);
                                }
                            }
                        }
                    }
                    energy_t += (response ? 1. / 3. : a == b || b == c ? 1. : 2.) * sum;
                    if (!response)
                        continue;
                    // Reverse the two products. Cycle the three pairs on the
                    // amplitude side so each worker writes only its a slice.
                    gemm('T', 'N', nv, no, oo, 1., &doubles[c * Nv * oo], oo, tmp.data(), oo, 1., particle.data(), nv);
                    gemm('N', 'N', no, oo, no, -1., &doubles[(b * Nv + c) * oo], no, tmp.data(), no, 1., hole.data(),
                         no);
                    for (std::size_t l = 0; l < cube; ++l)
                        w[l] = tmp[offsets[l][4]];
                    // w[j,k,i] = tmp[i,j,k] for the particle term.
                    gemm('N', 'T', oo, nv, no, 1., w.data(), oo, &ovvv[(b * Nv + c) * No * Nv], nv, 1., source.data(),
                         oo);
                    // w[k,i,j] = tmp[i,j,k] for the hole term.
                    for (std::size_t l = 0; l < cube; ++l)
                        w[l] = tmp[offsets[l][3]];
                    gemm('N', 'T', no, no, oo, -1., &ovoo[c * cube], no, w.data(), no, 1.,
                         &source[static_cast<std::size_t>(b) * oo], no);
                    gemm('T', 'N', no, no, oo, -1., pw.data() + c * cube, oo, ustack.data() + c * cube, oo, 1.,
                         goo.data(), no);
                }
                if (response)
                {
                    gemm('T', 'N', nv, nv, static_cast<int>(cube), 1., pw.data(), static_cast<int>(cube), ustack.data(),
                         static_cast<int>(cube), 1., gvv.data(), nv);
                    for (int i = 0; i < no; ++i)
                    {
                        for (int f = 0; f < nv; ++f)
                            response->integral(i, no + a, no + f, no + b) = particle[i * Nv + f];
                    }
                }
            }
            if (response)
            {
                for (int i = 0; i < no; ++i)
                {
                    for (int j = 0; j < no; ++j)
                    {
                        for (int m = 0; m < no; ++m)
                            response->integral(i, no + a, j, m) = hole[(i * no + j) * no + m];
                        for (int f = 0; f < nv; ++f)
                            response->doubles(i, j, a, f) = source[(f * no + j) * no + i];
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
