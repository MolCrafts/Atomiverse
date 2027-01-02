/// @file src/cpu/semiempirical/xtb_dispersion.h
/// @brief D3(BJ) on the same coordination numbers and rows as the shell Hamiltonian.
#pragma once

#include "atomiverse/core/dispersion/internal/d3_switch.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
struct Damping
{
    double s6, s8, a1, a2;
};

// Factor the CN derivative of normalized Gaussian weights into a
// logarithmic derivative minus its mean over the reference states.
inline void dispersion_weights(const gpw::D3MolecularReference& ref, gpw::D3MolecularWorkspace& d3, int a, double cn)
{
    const int z = d3.z[a];
    const int n = ref.reference_count[z];
    auto& w = d3.weight[a];
    auto& dw = d3.derivative[a];
    for (int i = 0; i < n; ++i)
    {
        const double x = ref.reference_cn[z][i] - cn;
        w[i] = -4 * x * x;
        dw[i] = 8 * x;
    }
    const double shift = *std::max_element(w.begin(), w.begin() + n);
    double sum = 0.;
    double mean = 0.;
    for (int i = 0; i < n; ++i)
    {
        w[i] = std::exp(w[i] - shift);
        sum += w[i];
        mean += w[i] * dw[i];
    }
    for (int i = 0; i < n; ++i)
    {
        w[i] /= sum;
        dw[i] = w[i] * (dw[i] - mean / sum);
    }
}

// Accumulate energy and both CN derivatives. Return (dE/dr)/r.
inline double dispersion_pair(const gpw::D3MolecularReference& ref, const gpw::D3MolecularWorkspace& d3, int a, int b,
                              double squared, double weight, Damping damping, std::span<double> dedcn, double& energy)
{
    const int za = d3.z[a];
    const int zb = d3.z[b];
    const auto& table = ref.c6[za][zb];
    double c6 = 0.;
    double da = 0.;
    double db = 0.;
    for (int i = 0; i < ref.reference_count[za]; ++i)
    {
        for (int j = 0; j < ref.reference_count[zb]; ++j)
        {
            const double c = table[7 * i + j];
            c6 += c * d3.weight[a][i] * d3.weight[b][j];
            da += c * d3.derivative[a][i] * d3.weight[b][j];
            db += c * d3.weight[a][i] * d3.derivative[b][j];
        }
    }

    const gpw::D3BJPair pair(3 * ref.r2r4[za] * ref.r2r4[zb], damping.a1, damping.a2);
    auto [e, slope] = pair.radial(squared, damping.s6, damping.s8);
    ATV::dispersion::internal::switch_d3_pair(squared, electronic::internal::kPairRangeBohr,
                                              electronic::internal::kSwitchWidthBohr, e, slope);
    energy -= weight * c6 * e;
    dedcn[a] -= weight * da * e;
    dedcn[b] -= weight * db * e;
    return -weight * c6 * slope;
}

template <class Element>
double molecular_dispersion(ShellSystem<Element>& sys, gpw::D3MolecularWorkspace& d3, Damping damping,
                            std::vector<std::array<double, 3>>& forces)
{
    const auto& ref = gpw::d3_molecular_reference();
    for (int a = 0; a < sys.n_at; ++a)
        dispersion_weights(ref, d3, a, sys.cn[a]);
    std::ranges::fill(sys.dEdcn, 0.);
    std::ranges::fill(forces, std::array<double, 3>{});
    double energy = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        for (int b : sys.rows.upper(a))
        {
            double d[3];
            const double r = distance(sys.xyz[a], sys.xyz[b], d);
            if (r > electronic::internal::kPairRangeBohr)
                continue;
            const double slope = dispersion_pair(ref, d3, a, b, r * r, 1., damping, sys.dEdcn, energy);
            for (int k = 0; k < 3; ++k)
            {
                forces[a][k] -= slope * d[k];
                forces[b][k] += slope * d[k];
            }
        }
    }
    return energy;
}
} // namespace ATV::cpu::semiempirical::internal
