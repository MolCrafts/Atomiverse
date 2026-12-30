#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include <algorithm>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf
{

// Canonical RHF form of the (T) triples. F_vo vanishes. Pack once so each
// virtual triple needs only O(o^3) private storage, irrespective of the number
// of virtuals.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
double CcsdSpatialCycle::triples() const
{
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
    constexpr int equal_bc[] = {0, 1, 2, 4, 3, 5};
    // Three strides per permutation replace six lookups per occupied
    // triple. For zero singles (in particular MP4) both projected
    // moments are identical, so accumulate just W with contiguous stores.
    const bool singles = std::ranges::any_of(t1, [](double value) { return value != 0.; });
    const int stride[] = {oo, no, 1};
    double energy_t = 0.;
#pragma omp parallel reduction(+ : energy_t)
    {
        std::vector<double> w(cube);
        std::vector<double> z(singles ? cube : 0);
        std::vector<double> tmp(cube);
#pragma omp for schedule(dynamic)
        for (int pair = 0; pair < nv * nv; ++pair)
        {
            const int a = pair / nv;
            const int b = pair % nv;
            if (b > a)
                continue;
            for (int c = 0; c <= b; ++c)
            {
                if (a == c)
                    continue; // Pauli exclusion
                const int abc[] = {a, b, c};
                const int* order = a == b ? equal_ab : (b == c ? equal_bc : nullptr);
                std::ranges::fill(w, 0.);
                std::ranges::fill(z, 0.);
                for (int p = 0; p < 6; ++p)
                {
                    const auto& q = perm[order ? order[p] : p];
                    const int x = abc[q[0]];
                    const int y = abc[q[1]];
                    const int u = abc[q[2]];
                    if (!order || p % 2 == 0)
                    {
                        gemm('N', 'N', oo, no, nv, 1., &doubles[u * Nv * oo], oo, &ovvv[(x * Nv + y) * No * Nv], nv, 0.,
                             tmp.data(), oo);
                        gemm('T', 'N', no, oo, no, -1., &doubles[(y * Nv + u) * oo], no, &ovoo[x * cube], no, 1.,
                             tmp.data(), no);
                    }
                    if (!singles)
                    {
                        // tmp(i_q0,i_q1,i_q2) contributes to W(i,j,k).
                        int step[3]{};
                        step[q[0]] = oo;
                        step[q[1]] = no;
                        step[q[2]] = 1;
                        for (int i = 0; i < no; ++i)
                        {
                            for (int j = 0; j < no; ++j)
                            {
                                const int src = i * step[0] + j * step[1];
                                const int dst = i * oo + j * no;
                                for (int k = 0; k < no; ++k)
                                    w[dst + k] += tmp[src + k * step[2]];
                            }
                        }
                        continue;
                    }
                    for (int i = 0; i < no; ++i)
                    {
                        for (int j = 0; j < no; ++j)
                        {
                            const double v = .5 * eri(i, no + x, j, no + y);
                            const int base = i * stride[q[0]] + j * stride[q[1]];
                            for (int k = 0; k < no; ++k)
                            {
                                const int r = (i * no + j) * no + k;
                                const int dst = base + k * stride[q[2]];
                                w[dst] += tmp[r];
                                z[dst] += tmp[r] + v * t1(k, u);
                            }
                        }
                    }
                }
                const auto& moment = singles ? z : w;
                double sum = 0.;
                for (int i = 0; i < no; ++i)
                {
                    for (int j = 0; j < no; ++j)
                    {
                        for (int k = 0; k < no; ++k)
                        {
                            const int ijk = i * oo + j * no + k;
                            const double r = 4 * moment[ijk] + moment[j * oo + k * no + i] +
                                             moment[k * oo + i * no + j] -
                                             2 * (moment[i * oo + k * no + j] + moment[j * oo + i * no + k] +
                                                  moment[k * oo + j * no + i]);
                            sum += w[ijk] * r / (eia(i, a) + eia(j, b) + eia(k, c));
                        }
                    }
                }
                energy_t += (a == b || b == c ? 1. : 2.) * sum;
            }
        }
    }
    return energy_t;
}
} // namespace ATV::cpu::scf
