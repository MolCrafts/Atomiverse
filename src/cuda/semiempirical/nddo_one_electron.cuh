/// @file cuda/semiempirical/nddo_one_electron.cuh
/// @brief Device scalar CHNO STO and core laws, used by values and derivatives.
#pragma once
#include <numbers>

#include "nddo_pair.cuh"
namespace ATV::cuda::semiempirical::internal::detail
{
template <class Scalar>
struct OverlapSet
{
    double sa, sb;
    Scalar a[6], b[6];

    __device__ void set(double s1, double s2, int za, int zb, Scalar rab, int ii)
    {
        sa = za <= zb ? s1 : s2;
        sb = za <= zb ? s2 : s1;
        const int k = ii == 4 ? 4 : ii + 1;
        const Scalar alpha = 0.5 * rab * (sa + sb);
        const Scalar beta = 0.5 * rab * (sb - sa);
        const Scalar c = exp(-alpha);
        a[1] = c / alpha;
        for (int i = 1; i <= k; ++i)
            a[i + 1] = (a[i] * i + c) / alpha;
        if (fabs(beta) <= 1e-6)
        {
            for (int i = 0; i <= k; ++i)
                b[i + 1] = i % 2 == 0 ? 2.0 / (i + 1) : 0.0;
        }
        else if (fabs(beta) <= 0.5)
        {
            constexpr double fact[7] = {1, 1, 2, 6, 24, 120, 720};
            // All five overlap moments use the same powers and derivatives.
            Scalar powers[7];
            powers[0] = 1.;
#pragma unroll
            for (int m = 1; m <= 6; ++m)
                powers[m] = powers[m - 1] * -beta;
#pragma unroll
            for (int i = 0; i <= 4; ++i)
            {
                if (i > k)
                    break;
                Scalar sum = 0;
#pragma unroll
                for (int m = 0; m <= 6; ++m)
                {
                    if ((m + i) % 2 == 0)
                        sum += powers[m] * 2.0 / (fact[m] * (m + i + 1));
                }
                b[i + 1] = sum;
            }
        }
        else
        {
            const Scalar eb = exp(beta);
            const Scalar emb = 1.0 / eb;
            b[1] = (eb - emb) / beta;
            for (int i = 1; i <= k; ++i)
                b[i + 1] = (i * b[i] + (i % 2 == 0 ? eb : -eb) - emb) / beta;
        }
    }
};

// Integral k of ss, sp, ps, pp-sigma, pp-pi in the molecular coordinate
// system. Only CHNO's n=1/2 formulas are present; no unused general
// d-orbital machinery.
template <class Scalar>
__device__ Scalar sto_overlap(const NDDOAtom& pi, const NDDOAtom& pj, const Scalar& r, int k)
{
    constexpr double inv_sqrt3 = std::numbers::inv_sqrt3;
    const int za = pi.atomic_number;
    const int zb = pj.atomic_number;
    const bool pa = k == 2 || k >= 3;
    const bool pb = k == 1 || k >= 3;
    if (r >= 15. || r < 0.001 || (pa && za == 1) || (pb && zb == 1))
        return 0.;
    const int ii = za == 1 && zb == 1 ? 1 : (za == 1 || zb == 1 ? 2 : 4);
    const Scalar rab = r / units::kBohrInAngstrom;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): set() writes every field that is read
    OverlapSet<Scalar> st;
    st.set(pa ? pi.zp : pi.zs, pb ? pj.zp : pj.zs, za, zb, rab, ii);
    if (ii == 1)
        return 0.25 * sqrt(pow(st.sa * st.sb * rab * rab, 3)) * (st.a[3] * st.b[1] - st.b[3] * st.a[1]);
    const Scalar rab4 = rab * rab * (rab * rab);
    if (ii == 2)
    {
        const Scalar w = sqrt(pow(st.sa, 3) * pow(st.sb, 5)) * 0.125 * rab4;
        if (k == 0)
            return w * inv_sqrt3 * (st.a[4] * st.b[1] - st.b[4] * st.a[1] + st.a[3] * st.b[2] - st.b[3] * st.a[2]);
        return w * (st.a[3] * st.b[1] - st.b[3] * st.a[1] + st.a[4] * st.b[2] - st.b[4] * st.a[2]);
    }
    const Scalar w = sqrt(pow(st.sa * st.sb, 5)) * 0.0625 * (rab4 * rab);
    if (k == 0)
        return w * (st.a[5] * st.b[1] + st.b[5] * st.a[1] - 2.0 * st.a[3] * st.b[3]) / 3.0;
    if (k == 3)
        return -w * (st.b[3] * (st.a[5] + st.a[1]) - st.a[3] * (st.b[5] + st.b[1]));
    if (k == 4)
    {
        return 0.5 * w *
               (st.a[5] * (st.b[1] - st.b[3]) - st.b[5] * (st.a[1] - st.a[3]) - st.a[3] * st.b[1] + st.b[3] * st.a[1]);
    }
    const Scalar d = st.a[4] * (st.b[1] - st.b[3]) - st.a[2] * (st.b[3] - st.b[5]);
    const Scalar e = st.b[4] * (st.a[1] - st.a[3]) - st.b[2] * (st.a[3] - st.a[5]);
    // The p orbital on the heavier atom takes the sum.
    return w * inv_sqrt3 * (pb == (za <= zb) ? d + e : d - e);
}

// The core repulsion is the sum of these terms over the lanes of a warp.
template <class Scalar>
__device__ Scalar core_repulsion(const NDDOAtom& pi, const NDDOAtom& pj, const Scalar& r, const Scalar& ss, int lane)
{
    if (lane >= 10)
        return 0.;
    const auto& a = lane % 2 ? pj : pi;
    const auto& b = lane % 2 ? pi : pj;
    const double charges = a.core_charge * b.core_charge;
    const int g = lane / 2;
    if (g == 4)
    {
        // Half of the plain repulsion, and the exponential screening of one atom.
        const bool heavy = a.atomic_number == 7 || a.atomic_number == 8;
        Scalar screening = exp(-a.alp * r);
        if (heavy && b.atomic_number == 1)
            screening *= r;
        return charges * ss * (0.5 + screening);
    }
    const Scalar shifted = r - a.guess3[g];
    const Scalar exponent = a.guess2[g] * shifted * shifted;
    if (a.guess1[g] == 0 || !(exponent <= 25.0))
        return 0.;
    return charges * a.guess1[g] * exp(-exponent) / r;
}

template <class Scalar>
__device__ Scalar resonance(const NDDOAtom& ai, const NDDOAtom& aj, int a, int b, const Scalar* axes,
                            const Scalar* overlap)
{
    Scalar s = 0;
    if (a == 0 && b == 0)
    {
        s = overlap[0];
    }
    else if (a == 0)
    {
        s = -overlap[1] * axes[b - 1];
    }
    else if (b == 0)
    {
        s = overlap[2] * axes[a - 1];
    }
    else
    {
        s = -overlap[3] * axes[a - 1] * axes[b - 1] + overlap[4] * ((a == b ? 1.0 : 0.0) - axes[a - 1] * axes[b - 1]);
    }
    return 0.5 * ((a == 0 ? ai.betas : ai.betap) + (b == 0 ? aj.betas : aj.betap)) * s;
}

template <class Scalar>
__device__ Scalar attraction(int side, int mu, int nu, const Scalar* radial, const Scalar* axes)
{
    if (mu == 0 && nu == 0)
        return radial[0];
    if (mu == 0 || nu == 0)
        return radial[side == 0 ? 1 : 4] * axes[(mu == 0 ? nu : mu) - 1];
    const Scalar direction = axes[mu - 1] * axes[nu - 1];
    return radial[side == 0 ? 2 : 10] * direction + radial[side == 0 ? 3 : 11] * ((mu == nu ? 1.0 : 0.0) - direction);
}

} // namespace ATV::cuda::semiempirical::internal::detail
