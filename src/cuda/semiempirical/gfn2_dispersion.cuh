/// @file cuda/semiempirical/gfn2_dispersion.cuh
/// @brief Charge-dependent D4 with molecular GFN2 reference systems.
#pragma once
#include "atomiverse/cpu/scf/internal/dftd4_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <numbers>

namespace ATV::cuda::semiempirical::internal::gfn2
{
namespace data = ATV::cpu::scf::internal;
constexpr int refs = data::kD4MaxRef;

// Reference charges [e] of the atom and each attached hydrogen, in
// GFN2 reference order. The EEQ charges give different C6 coefficients.
struct Charge
{
    double atom, hydrogen;
};
constexpr Charge carbon[] = {{-1e-14, 0.},
                             {-0.12994792301999, 0.12994792301999},
                             {-0.0788520089433, 0.0788520089433},
                             {-0.07676292658733, 0.03838146329367},
                             {-0.09463126916388, 0.03154375638796},
                             {-0.02858894127595, 0.02858894127595},
                             {0.05061953301341, -0.05061953301341}};
constexpr Charge nitrogen[] = {{},
                               {-0.17975369721743, 0.17975369722031},
                               {-0.15258555866677, 0.15258555866677},
                               {-0.42898107659879, 0.1429936921996},
                               {}};
constexpr Charge oxygen[] = {
    {1e-14, 0.}, {-0.33069420009468, 0.33069420009468}, {-0.5637671674311, 0.28188358371555}, {-2e-14, 0.}};
static_assert(std::size(carbon) == data::kD4NRef[6] && std::size(nitrogen) == data::kD4NRef[7] &&
              std::size(oxygen) == data::kD4NRef[8]);

struct Element
{
    int start, count, multiplicity[refs];
    double rcov, en, r4r2, zeff, gamma, cn[refs], q[refs];
};

// Casimir-Polder integral of each pair of reference polarizabilities.
// Only static parameters enter this host table, never positions or density.
struct Dispersion
{
    static constexpr int states = data::kD4NRef[1] + data::kD4NRef[6] + data::kD4NRef[7] + data::kD4NRef[8];
    Element elements[9]{};
    double c6[states][states]{};

    Dispersion()
    {
        using namespace data;
        constexpr double freq[] = {0.000001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                                   1.2,      1.4,  1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0};
        static_assert(std::size(freq) == kD4NFreq);
        double alpha[states][kD4NFreq]{};
        int index = 0;
        for (int z : {1, 6, 7, 8})
        {
            auto& e = elements[z];
            e.start = index;
            e.count = kD4NRef[z];
            e.rcov = kD4Rcov[z];
            e.en = kD4En[z];
            e.r4r2 = kD4R4r2[z];
            e.zeff = kD4Zeff[z];
            e.gamma = 2 * kD4Hardness[z];
            for (int r = 0; r < e.count; ++r, ++index)
            {
                const auto key = d4_idx2(r + 1, z);
                const auto charge = z == 6 ? carbon[r] : z == 7 ? nitrogen[r] : z == 8 ? oxygen[r] : Charge{};
                e.q[r] = e.zeff + charge.atom;
                e.cn[r] = kD4RefCovCn[key];
                const auto cn = std::lround(kD4RefCn[key]);
                int count = static_cast<int>(cn == 0);
                for (int j = 1; j <= e.count; ++j)
                    count += static_cast<int>(std::lround(kD4RefCn[d4_idx2(j, z)]) == cn);
                e.multiplicity[r] = count * (count + 1) / 2;
                const int h = kD4RefSys[key];
                if (!h)
                    continue;
                const double scale =
                    std::exp(3 * (1 - std::exp(2 * kD4Hardness[h] * charge.hydrogen / (kD4Zeff[h] + charge.hydrogen))));
                for (int k = 0; k < kD4NFreq; ++k)
                {
                    const double secondary = kD4Sscale[h] * kD4SecAiw[d4_idx_sec(h, k)] * scale;
                    const double raw = kD4Alphaiw[d4_idx_aiw(k, r + 1, z)];
                    alpha[index][k] = std::max(0., kD4Ascale[key] * (raw - kD4Hcount[key] * secondary));
                }
            }
        }
        for (int i = 0; i < states; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                double sum = 0.;
                for (int k = 1; k < kD4NFreq; ++k)
                    sum += (freq[k] - freq[k - 1]) * (alpha[i][k - 1] * alpha[j][k - 1] + alpha[i][k] * alpha[j][k]);
                c6[i][j] = c6[j][i] = (1.5 / std::numbers::pi) * sum;
            }
        }
    }
};

__device__ inline double coordination(const Element& a, const Element& b, double r)
{
    if (r > 30. || r < 1.e-6)
        return 0.;
    const double rc = a.rcov + b.rcov;
    const double d = fabs(a.en - b.en) + 19.08857;
    return 4.10451 * exp(-d * d / (2 * 11.28174 * 11.28174)) * 0.5 * (1 + erf(-7.5 * (r - rc) / rc));
}

struct Weights
{
    double base[refs], w[refs], derivative[refs];
};

__device__ inline void interpolate(const Element& e, double cn, Weights& weights)
{
    double norm = 0.;
    double largest = 0.;
    for (int i = 0; i < e.count; ++i)
    {
        const double d = cn - e.cn[i];
        double w = 0.;
        for (int g = 1; g <= e.multiplicity[i]; ++g)
            w += exp(-6 * g * d * d);
        weights.base[i] = w;
        norm += w;
        largest = fmax(largest, e.cn[i]);
    }
    for (int i = 0; i < e.count; ++i)
    {
        weights.base[i] =
            norm > 1.e-150 ? weights.base[i] / norm : static_cast<double>(fabs(largest - e.cn[i]) < 1.e-12);
    }
}

// One block per atom. All partners reuse the contraction of the
// charge-dependent weights with each column of the reference C6 table.
__device__ inline void project(const Dispersion& table, const Element& e, double q, Weights& weights, double* projected,
                               int stride)
{
    __shared__ double scaled[refs];
    const int i = threadIdx.x;
    if (i < e.count)
    {
        const double x = q + e.zeff;
        const double t = x > 0. ? exp(e.gamma * (1 - e.q[i] / x)) : 0.;
        const double w = weights.base[i] * exp(3 * (1 - t));
        scaled[i] = w;
        weights.w[i] = w;
        weights.derivative[i] = t == 0. ? 0. : -3 * w * t * e.gamma * e.q[i] / (x * x);
    }
    __syncthreads();
    if (i < Dispersion::states)
    {
        double sum = 0.;
        for (int j = 0; j < e.count; ++j)
            sum += scaled[j] * table.c6[e.start + j][i];
        projected[static_cast<std::size_t>(i) * stride] = sum;
    }
}

__device__ inline double damping(const Element& a, const Element& b, double r2)
{
    using namespace ATV::cpu::semiempirical::basis_data;
    const double rr = 3 * a.r4r2 * b.r4r2;
    const double r0 = kGfn2D4A1 * sqrt(rr) + kGfn2D4A2;
    const double d2 = r0 * r0;
    const double d6 = d2 * d2 * d2;
    const double r6 = r2 * r2 * r2;
    double sw = 1.;
    if (r2 > 49.95 * 49.95)
    {
        const double x = (50. - sqrt(r2)) / 0.05;
        sw = x * x * x * (10 + x * (-15 + 6 * x));
    }
    return -sw * (kGfn2D4S6 / (r6 + d6) + kGfn2D4S8 * rr / (r6 * r2 + d6 * d2));
}

__device__ inline void dispersion(const Element& a, const Element& b, const Weights& u, const double* projected,
                                  int stride, double r2, double& energy, double& potential)
{
    if (r2 > 2500.)
        return;
    double c6 = 0.;
    double dq = 0.;
    for (int i = 0; i < a.count; ++i)
    {
        const auto index = static_cast<std::size_t>(a.start) + i;
        const double row = projected[index * stride];
        c6 += u.w[i] * row;
        dq += u.derivative[i] * row;
    }
    const double factor = damping(a, b, r2);
    energy += 0.5 * factor * c6;
    potential += factor * dq;
}
} // namespace ATV::cuda::semiempirical::internal::gfn2
