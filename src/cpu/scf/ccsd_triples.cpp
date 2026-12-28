#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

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
    double energy_t = 0.;
#pragma omp parallel reduction(+ : energy_t)
    {
        std::vector<double> w(cube);
        std::vector<double> z(cube);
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
                            sum += w[q[0]] * r / (eia(i, a) + eia(j, b) + eia(k, c));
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
