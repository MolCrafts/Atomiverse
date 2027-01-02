/// @file src/cpu/semiempirical/gfn0_basis.h
/// @brief Shared GFN0 basis setup, pair parameters and Cartesian s/p integrals.
#pragma once

#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "xtb_basis.h"
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_GFN0_HD __host__ __device__
#else
#define ATV_GFN0_HD
#endif

namespace ATV::cpu::semiempirical::internal
{

using basis_data::Gfn0Element;
using basis_data::kGfn0Elements;
using basis_data::kGfn0EnScale4;
using basis_data::kGfn0EnScaleP;
using basis_data::kGfn0EnScaleS;
using basis_data::kGfn0Kdiff;
using basis_data::kGfn0Kpp;
using basis_data::kGfn0Kss;
using basis_data::kGfn0NElements;

using basis::kPi;

inline const Gfn0Element& element_row(int z)
{
    for (const auto& kGfn0Element : kGfn0Elements)
    {
        if (kGfn0Element.z == z)
            return kGfn0Element;
    }
    throw std::runtime_error("GFN0: unsupported element Z=" + std::to_string(z) +
                             " (static tables cover H/B/C/N/O/F/Si/P/S/Cl/Br/I only; add a transcribed row to "
                             "basis_data/gfn0_tables.h)");
}

inline double pauling_en(int z)
{
    switch (z)
    {
    case 1:
        return 2.20;
    case 5:
        return 2.04;
    case 6:
        return 2.55;
    case 7:
        return 3.04;
    case 8:
        return 3.44;
    case 9:
        return 3.98;
    default:
        throw std::runtime_error("GFN0: Pauling EN missing for Z=" + std::to_string(z));
    }
}

inline std::int64_t resolve_elements(std::span<const int> species, int charge,
                                     std::vector<const Gfn0Element*>& elements)
{
    elements.clear();
    elements.reserve(species.size());
    std::int64_t electrons = -static_cast<std::int64_t>(charge);
    for (int z : species)
    {
        const auto& row = element_row(z);
        elements.push_back(&row);
        // Individual shell occupations can be fractional, but their sum is integral.
        const double valence = std::accumulate(row.ref_occ, row.ref_occ + row.n_shell, 0.0);
        electrons += static_cast<std::int64_t>(valence);
    }
    return electrons;
}

ATV_GFN0_HD inline bool srb_element(int z) { return z >= 5 && z <= 9; }

ATV_GFN0_HD inline bool srb_pair(int zi, int zj) { return zi != zj && srb_element(zi) && srb_element(zj); }

ATV_GFN0_HD inline double srb_scale(double eni, double enj)
{
    // Both eligible atoms use the second-period row of the SRB fit.
    constexpr double k1 = 0.01 * (-1.70549806);
    constexpr double k2 = 0.01 * 2.10878369;
    const double den = std::fabs(eni - enj);
    return 1.0 - k1 * den - k2 * den * den;
}

ATV_GFN0_HD inline double srb_steepness(double pauling_i, double pauling_j)
{
    const double den = pauling_i - pauling_j;
    return basis_data::kGfn0SrbSteepness * (1.0 + basis_data::kGfn0SrbEnScale * den * den);
}

ATV_GFN0_HD inline double k_scale(int li, int lj)
{
    const double ki = (li == 0) ? kGfn0Kss : (li == 1 ? kGfn0Kpp : basis_data::kGfn0Kdd);
    const double kj = (lj == 0) ? kGfn0Kss : (lj == 1 ? kGfn0Kpp : basis_data::kGfn0Kdd);
    return 0.5 * (ki + kj);
}

ATV_GFN0_HD inline double en_scale(int li, int lj)
{
    const double ei = (li == 0) ? kGfn0EnScaleS : (li == 1 ? kGfn0EnScaleP : basis_data::kGfn0EnScaleD);
    const double ej = (lj == 0) ? kGfn0EnScaleS : (lj == 1 ? kGfn0EnScaleP : basis_data::kGfn0EnScaleD);
    return 0.005 * (ei + ej);
}

ATV_GFN0_HD inline double primitive_overlap(double a, const double A[3], int la, double b, const double B[3], int lb)
{
    const double gamma = a + b;
    const double mu = a * b / gamma;
    double R2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        const double d = A[k] - B[k];
        R2 += d * d;
    }
    const double S00 = std::pow(kPi / gamma, 1.5) * std::exp(-mu * R2);
    double P[3];
    for (int k = 0; k < 3; ++k)
        P[k] = (a * A[k] + b * B[k]) / gamma;
    if (la == 0 && lb == 0)
        return S00;
    if (la == 0)
    {
        const int ib = lb - 1;
        return (P[ib] - B[ib]) * S00;
    }
    if (lb == 0)
    {
        const int ia = la - 1;
        return (P[ia] - A[ia]) * S00;
    }
    const int ia = la - 1;
    const int ib = lb - 1;
    double s = (P[ia] - A[ia]) * (P[ib] - B[ib]) * S00;
    if (ia == ib)
        s += S00 / (2.0 * gamma);
    return s;
}

// dS/dA of a Cartesian s/p primitive pair. dS/dB = -dS/dA by translation.
ATV_GFN0_HD inline void primitive_overlap_grad(double a, const double A[3], int la, double b, const double B[3], int lb,
                                               double& s, double ds_dA[3])
{
    const double gamma = a + b;
    const double mu = a * b / gamma;
    double R[3];
    double R2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        R[k] = A[k] - B[k];
        R2 += R[k] * R[k];
    }
    const double S00 = std::pow(kPi / gamma, 1.5) * std::exp(-mu * R2);
    double dS00[3];
    for (int k = 0; k < 3; ++k)
        dS00[k] = -2.0 * mu * R[k] * S00;
    double P[3];
    for (int k = 0; k < 3; ++k)
        P[k] = (a * A[k] + b * B[k]) / gamma;

    if (la == 0 && lb == 0)
    {
        s = S00;
        for (int k = 0; k < 3; ++k)
            ds_dA[k] = dS00[k];
        return;
    }
    if (la == 0)
    {
        const int ib = lb - 1;
        const double dlt = P[ib] - B[ib];
        s = dlt * S00;
        for (int k = 0; k < 3; ++k)
        {
            const double ddlt = (k == ib) ? (a / gamma) : 0.0;
            ds_dA[k] = ddlt * S00 + dlt * dS00[k];
        }
        return;
    }
    if (lb == 0)
    {
        const int ia = la - 1;
        const double dlt = P[ia] - A[ia];
        s = dlt * S00;
        for (int k = 0; k < 3; ++k)
        {
            const double ddlt = (k == ia) ? (-b / gamma) : 0.0;
            ds_dA[k] = ddlt * S00 + dlt * dS00[k];
        }
        return;
    }
    const int ia = la - 1;
    const int ib = lb - 1;
    const double dA = P[ia] - A[ia];
    const double dB = P[ib] - B[ib];
    s = dA * dB * S00;
    if (ia == ib)
        s += S00 / (2.0 * gamma);
    for (int k = 0; k < 3; ++k)
    {
        const double ddA = (k == ia) ? (-b / gamma) : 0.0;
        const double ddB = (k == ib) ? (a / gamma) : 0.0;
        ds_dA[k] = (ddA * dB + dA * ddB) * S00 + dA * dB * dS00[k];
        if (ia == ib)
            ds_dA[k] += dS00[k] / (2.0 * gamma);
    }
}

inline double contracted_s_overlap(const double* aa, const double* ca, int na, const double* ab, const double* cb,
                                   int nb)
{
    double s = 0;
    const double Z[3] = {0, 0, 0};
    for (int i = 0; i < na; ++i)
    {
        for (int j = 0; j < nb; ++j)
            s += ca[i] * cb[j] * primitive_overlap(aa[i], Z, 0, ab[j], Z, 0);
    }
    return s;
}

struct AO
{
    int atom = 0;
    int shell = 0;
    int L = 0; // 0=s, 1=px, 2=py, 3=pz
    int ang = 0;
    int valence = 1;
    double zeta = 0;
    std::vector<double> alp;
    std::vector<double> cont;
};

inline void build_basis(const std::vector<const Gfn0Element*>& el, int n_at, std::vector<AO>& aos)
{
    aos.clear();
    for (int a = 0; a < n_at; ++a)
    {
        const auto& e = *el[static_cast<std::size_t>(a)];
        // The Cartesian path is restricted independently of the spherical basis.
        if (e.z != 1 && e.z != 6 && e.z != 7 && e.z != 8)
        {
            throw std::runtime_error("GFN0: unsupported element Z=" + std::to_string(e.z) +
                                     " in the Cartesian s/p basis (H/C/N/O only)");
        }
        double val_s_a[8] = {};
        double val_s_c[8] = {};
        int val_s_n = 0;
        for (int sh = 0; sh < e.n_shell; ++sh)
        {
            const int ng = e.nprim[sh];
            double al[8] = {};
            double co[8] = {};
            basis::sto_ng(ng, e.pqn[sh], e.ang[sh], e.zeta[sh], al, co);
            if (e.ang[sh] == 0 && e.valence[sh] != 0)
            {
                val_s_n = ng;
                for (int i = 0; i < ng; ++i)
                {
                    val_s_a[i] = al[i];
                    val_s_c[i] = co[i];
                }
            }
            std::vector<double> alp(al, al + ng);
            std::vector<double> cont(co, co + ng);
            if (e.ang[sh] == 0 && e.valence[sh] == 0)
            {
                // Polarisation s: orthogonalise against valence s.
                const double ss = contracted_s_overlap(al, co, ng, val_s_a, val_s_c, val_s_n);
                alp.resize(static_cast<std::size_t>(ng) + val_s_n);
                cont.resize(static_cast<std::size_t>(ng) + val_s_n);
                for (int i = 0; i < ng; ++i)
                {
                    alp[static_cast<std::size_t>(i)] = al[i];
                    cont[static_cast<std::size_t>(i)] = co[i];
                }
                for (int i = 0; i < val_s_n; ++i)
                {
                    alp[static_cast<std::size_t>(ng) + i] = val_s_a[i];
                    cont[static_cast<std::size_t>(ng) + i] = -ss * val_s_c[i];
                }
                const double nrm =
                    contracted_s_overlap(alp.data(), cont.data(), ng + val_s_n, alp.data(), cont.data(), ng + val_s_n);
                const double inv = 1.0 / std::sqrt(nrm);
                for (double& c : cont)
                    c *= inv;
            }
            const int ncart = (e.ang[sh] == 0) ? 1 : 3;
            for (int c = 0; c < ncart; ++c)
            {
                AO ao;
                ao.atom = a;
                ao.shell = sh;
                ao.ang = e.ang[sh];
                ao.L = (e.ang[sh] == 0) ? 0 : (c + 1);
                ao.valence = e.valence[sh];
                ao.zeta = e.zeta[sh];
                ao.alp = alp;
                ao.cont = cont;
                aos.push_back(std::move(ao));
            }
        }
    }
}

ATV_GFN0_HD inline void dshell_poly(double iPoly, double jPoly, double iRad, double jRad, const double ri[3],
                                    const double rj[3], double& shpoly, double dxyz[3])
{
    constexpr double aexp = 0.5;
    double rij[3];
    double rab2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        rij[k] = ri[k] - rj[k];
        rab2 += rij[k] * rij[k];
    }
    const double rab = std::sqrt(rab2);
    const double rr = iRad + jRad;
    const double t14 = std::pow(rab / rr, aexp);
    const double k1 = iPoly * 0.01;
    const double k2 = jPoly * 0.01;
    const double t15 = k1 * t14;
    const double t23 = k2 * t14;
    shpoly = (1.0 + t15) * (1.0 + t23);
    const double fac = (t15 * (1.0 + t23) + (1.0 + t15) * t23) * aexp / rab2;
    dxyz[0] = fac * rij[0];
    dxyz[1] = fac * rij[1];
    dxyz[2] = fac * rij[2];
}

template <class Orbital>
ATV_GFN0_HD inline double hamiltonian_scale(const Orbital& u, const Orbital& v, double den)
{
    const double den2 = den * den;
    const double den4 = den2 * den2;
    const double ens = en_scale(v.ang, u.ang);
    const double enpoly = 1.0 + ens * den2 + kGfn0EnScale4 * ens * den4;
    const double zetaij = 2.0 * std::sqrt(u.zeta * v.zeta) / (u.zeta + v.zeta);
    double km = k_scale(v.ang, u.ang) * zetaij * enpoly;
    const bool vali = u.valence != 0;
    const bool valj = v.valence != 0;
    if (!vali && !valj)
    {
        km = 0.0;
    }
    else if (!vali || !valj)
    {
        km *= kGfn0Kdiff;
    }
    return km;
}

} // namespace ATV::cpu::semiempirical::internal

#undef ATV_GFN0_HD
