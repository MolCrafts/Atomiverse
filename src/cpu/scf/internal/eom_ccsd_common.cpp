/// @file cpu/scf/internal/eom_ccsd_common.cpp
/// @brief Implementation of the shared spin-orbital EOM-CCSD pieces
///        (see internal/eom_ccsd_common.h): make_tau, the full Gauss–Stanton
///        intermediates (as the EomImds computing constructor), and the dense
///        dgeev glue.

#include "atomiverse/cpu/scf/internal/eom_ccsd_common.h"

#include <cblas.h>
#include <cstddef>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"

namespace ATV::cpu::scf
{

namespace
{
using T2 = xt::xtensor<double, 4>;
using T1 = xt::xtensor<double, 2>;
} // namespace

xt::xtensor<double, 4> make_tau(const xt::xtensor<double, 4>& t2, const xt::xtensor<double, 2>& t1, double fac)
{
    const std::size_t no = t1.shape(0);
    const std::size_t nv = t1.shape(1);
    xt::xtensor<double, 4> tau = t2;
    const double c = 0.5 * fac;
    for (std::size_t i = 0; i < no; ++i)
    {
        for (std::size_t j = 0; j < no; ++j)
        {
            for (std::size_t a = 0; a < nv; ++a)
            {
                for (std::size_t b = 0; b < nv; ++b)
                {
                    const double t1t1_ijab = c * t1(i, a) * t1(j, b);
                    const double t1t1_jiab = c * t1(j, a) * t1(i, b);
                    const double a_ij = t1t1_ijab - t1t1_jiab;
                    const double t1t1_ijba = c * t1(i, b) * t1(j, a);
                    const double t1t1_jiba = c * t1(j, b) * t1(i, a);
                    const double a_ij_ba = t1t1_ijba - t1t1_jiba;
                    tau(i, j, a, b) += a_ij - a_ij_ba;
                }
            }
        }
    }
    return tau;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
EomImds::EomImds(const CCSDSolution& sol, Sector sector)
    : Woovv(sol.oovv), t2(sol.t2), t1(sol.t1), no(sol.no), nv(sol.nv)
{
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    const T2& oooo = sol.oooo;
    const T2& ooov = sol.ooov;
    const T2& oovv = sol.oovv;
    const T2& ovov = sol.ovov;
    const T2& ovvv = sol.ovvv;
    const T2& vvvv = sol.vvvv;
    const T1& foo = sol.foo;
    const T1& fvv = sol.fvv;
    const T1& fov = sol.fov;

    const T2 tau = make_tau(t2, t1, 1.0);
    const T2 tau_h = make_tau(t2, t1, 0.5);

    // --- cc_F* (section a) -------------------------------------------------
    // Fae = fvv - 0.5 fov·t1 + t1·ovvv^T - 0.5 tau_h·oovv
    T1 ccFvv = fvv;
    for (int a = 0; a < nv; ++a)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = ccFvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= 0.5 * fov(m, e) * t1(m, a);
            for (int m = 0; m < no; ++m)
            {
                for (int f = 0; f < nv; ++f)
                    s += t1(m, f) * ovvv(m, a, f, e); // amef = ovvv(m,a,f,e)
            }
            for (int m = 0; m < no; ++m)
            {
                for (int n = 0; n < no; ++n)
                {
                    for (int f = 0; f < nv; ++f)
                        s -= 0.5 * tau_h(m, n, a, f) * oovv(m, n, e, f);
                }
            }
            ccFvv(a, e) = s;
        }
    }
    T1 ccFoo = foo;
    for (int m = 0; m < no; ++m)
    {
        for (int i = 0; i < no; ++i)
        {
            double s = ccFoo(m, i);
            for (int e = 0; e < nv; ++e)
                s += 0.5 * fov(m, e) * t1(i, e);
            for (int n = 0; n < no; ++n)
            {
                for (int e = 0; e < nv; ++e)
                    s += t1(n, e) * ooov(m, n, i, e);
            }
            for (int n = 0; n < no; ++n)
            {
                for (int e = 0; e < nv; ++e)
                {
                    for (int f = 0; f < nv; ++f)
                        s += 0.5 * tau_h(i, n, e, f) * oovv(m, n, e, f);
                }
            }
            ccFoo(m, i) = s;
        }
    }
    T1 ccFov = fov;
    for (int m = 0; m < no; ++m)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = ccFov(m, e);
            for (int n = 0; n < no; ++n)
            {
                for (int f = 0; f < nv; ++f)
                    s += t1(n, f) * oovv(m, n, e, f);
            }
            ccFov(m, e) = s;
        }
    }

    // EOM F = cc_F with extra ½ t1 contractions
    Fvv = ccFvv;
    for (int a = 0; a < nv; ++a)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = Fvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= 0.5 * t1(m, a) * ccFov(m, e);
            Fvv(a, e) = s;
        }
    }
    Foo = ccFoo;
    for (int m = 0; m < no; ++m)
    {
        for (int i = 0; i < no; ++i)
        {
            double s = Foo(m, i);
            for (int e = 0; e < nv; ++e)
                s += 0.5 * t1(i, e) * ccFov(m, e);
            Foo(m, i) = s;
        }
    }
    Fov = ccFov;

    // Wooov = ooov + t1·oovv
    Wooov = ooov;
    for (int m = 0; m < no; ++m)
    {
        for (int n = 0; n < no; ++n)
        {
            for (int i = 0; i < no; ++i)
            {
                for (int e = 0; e < nv; ++e)
                {
                    double s = Wooov(m, n, i, e);
                    for (int f = 0; f < nv; ++f)
                        s += t1(i, f) * oovv(m, n, f, e); // mnfe with f,e
                    Wooov(m, n, i, e) = s;
                }
            }
        }
    }

    const int oo = no * no;
    const int vv = nv * nv;
    const int ov = no * nv;
    // W_mnij = <mn||ij> + P(ij) <mn||ie> t_j^e + 1/2 <mn||ef> tau_ij^ef.
    // Batch the three spectator indices. Exchange the last pair in
    // place before adding the ladder, with no second o^4 buffer.
    Woooo.resize(oooo.shape());
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, oo * no, no, nv, 1., ooov.data(), nv, t1.data(), nv, 0.,
                Woooo.data(), no);
    for (int m = 0; m < no; ++m)
    {
        for (int n = 0; n < no; ++n)
        {
            for (int i = 0; i < no; ++i)
            {
                Woooo(m, n, i, i) = 0.;
                for (int j = 0; j < i; ++j)
                {
                    const double value = oooo(m, n, i, j) + Woooo(m, n, i, j) - Woooo(m, n, j, i);
                    Woooo(m, n, i, j) = value;
                    Woooo(m, n, j, i) = -value;
                }
            }
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, oo, oo, vv, 0.5, oovv.data(), vv, tau.data(), vv, 1.,
                Woooo.data(), oo);

    // Contract paired indices (ne) in both W_maei and W_maij. Dressing
    // <mn||ie> first absorbs the disconnected t1*t2 term of W_maij
    // into a single O(o^4 v^2) product instead of a seven-index sum.
    {
        T2 doubles = xt::empty<double>({No, Nv, No, Nv});
        T2 interaction = xt::empty<double>({No, Nv, No, Nv});
        T2 holes = xt::empty<double>({No, No, No, Nv});
        for (int i = 0; i < no; ++i)
        {
            for (int n = 0; n < no; ++n)
            {
                for (int a = 0; a < nv; ++a)
                {
                    for (int e = 0; e < nv; ++e)
                    {
                        doubles(i, a, n, e) = t2(i, n, a, e);
                        interaction(i, a, n, e) = oovv(i, n, a, e);
                    }
                }
                for (int j = 0; j < no; ++j)
                {
                    for (int e = 0; e < nv; ++e)
                    {
                        holes(i, j, n, e) = Wooov(i, n, j, e);
                    }
                }
            }
        }
        T2 pair = xt::empty<double>({No, Nv, No, Nv});
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ov, ov, ov, 1., interaction.data(), ov, doubles.data(), ov,
                    0., pair.data(), ov);
        Wovvo.resize({No, Nv, Nv, No});
        for (int m = 0; m < no; ++m)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int e = 0; e < nv; ++e)
                {
                    for (int i = 0; i < no; ++i)
                    {
                        double value = pair(m, e, i, a) - ovov(m, a, i, e);
                        for (int f = 0; f < nv; ++f)
                        {
                            value += t1(i, f) * ovvv(m, a, e, f);
                        }
                        for (int n = 0; n < no; ++n)
                        {
                            value += t1(n, a) * Wooov(m, n, i, e);
                        }
                        Wovvo(m, a, e, i) = value;
                    }
                }
            }
        }
        T2 exchange = xt::empty<double>({No, No, No, Nv});
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, oo, ov, ov, 1., holes.data(), ov, doubles.data(), ov, 0.,
                    exchange.data(), ov);
        Wovoo.resize({No, Nv, No, No});
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ov, oo, vv, 0.5, ovvv.data(), vv, tau.data(), vv, 0.,
                    Wovoo.data(), oo);
        for (int m = 0; m < no; ++m)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int i = 0; i < no; ++i)
                {
                    for (int j = 0; j < no; ++j)
                    {
                        double value = ooov(i, j, m, a) + exchange(m, i, j, a) - exchange(m, j, i, a);
                        for (int e = 0; e < nv; ++e)
                        {
                            value +=
                                t1(j, e) * ovov(m, a, i, e) - t1(i, e) * ovov(m, a, j, e) - Fov(m, e) * t2(i, j, a, e);
                        }
                        for (int n = 0; n < no; ++n)
                        {
                            value -= t1(n, a) * Woooo(m, n, i, j);
                        }
                        Wovoo(m, a, i, j) += value;
                    }
                }
            }
        }
    }
    if (sector == Sector::Ionization)
    {
        return;
    }

    // cc_Wvvvv
    T2 ccWvvvv = vvvv;
    for (int a = 0; a < nv; ++a)
    {
        for (int b = 0; b < nv; ++b)
        {
            for (int e = 0; e < nv; ++e)
            {
                for (int f = 0; f < nv; ++f)
                {
                    double s = ccWvvvv(a, b, e, f);
                    double tmp_baef = 0.0;
                    double tmp_abef = 0.0;
                    for (int m = 0; m < no; ++m)
                    {
                        tmp_baef += t1(m, b) * ovvv(m, a, f, e);
                        tmp_abef += t1(m, a) * ovvv(m, b, f, e);
                    }
                    s += -tmp_baef + tmp_abef;
                    for (int m = 0; m < no; ++m)
                    {
                        for (int n = 0; n < no; ++n)
                            s += 0.25 * tau(m, n, a, b) * oovv(m, n, e, f);
                    }
                    ccWvvvv(a, b, e, f) = s;
                }
            }
        }
    }
    // Wvvvv = cc_Wvvvv + 0.25 tau oovv
    Wvvvv = ccWvvvv;
    for (int a = 0; a < nv; ++a)
    {
        for (int b = 0; b < nv; ++b)
        {
            for (int e = 0; e < nv; ++e)
            {
                for (int f = 0; f < nv; ++f)
                {
                    double s = Wvvvv(a, b, e, f);
                    for (int m = 0; m < no; ++m)
                    {
                        for (int n = 0; n < no; ++n)
                            s += 0.25 * tau(m, n, a, b) * oovv(m, n, e, f);
                    }
                    Wvvvv(a, b, e, f) = s;
                }
            }
        }
    }

    // Wvovv: Wamef = -t1·oovv - ovvv.T(1,0,2,3)
    // Wamef[a,m,e,f] = -Σ_n t1(n,a) oovv(n,m,e,f) - ovvv(m,a,e,f)
    Wvovv = xt::zeros<double>({Nv, No, Nv, Nv});
    for (int a = 0; a < nv; ++a)
    {
        for (int m = 0; m < no; ++m)
        {
            for (int e = 0; e < nv; ++e)
            {
                for (int f = 0; f < nv; ++f)
                {
                    double s = -ovvv(m, a, e, f);
                    for (int n = 0; n < no; ++n)
                        s -= t1(n, a) * oovv(n, m, e, f);
                    Wvovv(a, m, e, f) = s;
                }
            }
        }
    }

    // Wvvvo (Wabei)
    Wvvvo = xt::zeros<double>({Nv, Nv, Nv, No});
    for (int a = 0; a < nv; ++a)
    {
        for (int b = 0; b < nv; ++b)
        {
            for (int e = 0; e < nv; ++e)
            {
                for (int i = 0; i < no; ++i)
                {
                    // eris_vvvo = -ovvv.transpose(2,3,1,0)
                    // eris_vvvo[a,b,e,i] = -ovvv(i,e,a,b)
                    double s = -ovvv(i, e, a, b);

                    // 0.5 oovo · tau : oovo(m,n,e,i) = -ooov(m,n,i,e)
                    for (int m = 0; m < no; ++m)
                    {
                        for (int n = 0; n < no; ++n)
                            s += 0.5 * (-ooov(m, n, i, e)) * tau(m, n, a, b);
                    }
                    // -Fov · t2
                    for (int m = 0; m < no; ++m)
                        s -= Fov(m, e) * t2(m, i, a, b);
                    // -P(ab) ovvv · t2 : tmp1 = Σ_mf ovvv(m,b,e,f) t2(m,i,a,f)
                    double v1 = 0.0;
                    double v2 = 0.0;
                    for (int m = 0; m < no; ++m)
                    {
                        for (int f = 0; f < nv; ++f)
                        {
                            v1 += ovvv(m, b, e, f) * t2(m, i, a, f);
                            v2 += ovvv(m, a, e, f) * t2(m, i, b, f);
                        }
                    }
                    s -= v1 - v2;
                    // -P(ab) (t1·ovvo − t1 t2 oovv)
                    // ovvo(m,b,e,i) = -ovov(m,b,i,e)
                    double w1 = 0.0;
                    double w2 = 0.0;
                    for (int m = 0; m < no; ++m)
                    {
                        w1 += t1(m, a) * (-ovov(m, b, i, e));
                        w2 += t1(m, b) * (-ovov(m, a, i, e));
                    }
                    for (int m = 0; m < no; ++m)
                    {
                        for (int n = 0; n < no; ++n)
                        {
                            for (int f = 0; f < nv; ++f)
                            {
                                w1 -= t1(m, a) * t2(n, i, b, f) * oovv(m, n, e, f);
                                w2 -= t1(m, b) * t2(n, i, a, f) * oovv(m, n, e, f);
                            }
                        }
                    }
                    s -= w1 - w2;
                    // + Wvvvv · t1
                    for (int f = 0; f < nv; ++f)
                        s += Wvvvv(a, b, e, f) * t1(i, f);
                    Wvvvo(a, b, e, i) = s;
                }
            }
        }
    }
}

std::vector<EigPair> eig_dense(const std::vector<std::vector<double>>& H, const char* label)
{
    const int n = static_cast<int>(H.size());
    if (n == 0)
        return {};
    // eig_nonsymmetric returns vr with column j = right eigenvector j.
    linalg::RealMatrix A = xt::zeros<double>({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            A(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) =
                H[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    linalg::RealVector wr;
    linalg::RealVector wi;
    linalg::RealMatrix vr;
    linalg::eig_nonsymmetric(A, wr, wi, &vr, label);
    std::vector<EigPair> out(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j)
    {
        out[static_cast<std::size_t>(j)].wr = wr(static_cast<std::size_t>(j));
        out[static_cast<std::size_t>(j)].wi = wi(static_cast<std::size_t>(j));
        out[static_cast<std::size_t>(j)].vr.resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
        {
            out[static_cast<std::size_t>(j)].vr[static_cast<std::size_t>(i)] =
                vr(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
        }
    }
    return out;
}

} // namespace ATV::cpu::scf
