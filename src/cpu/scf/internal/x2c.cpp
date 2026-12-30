/// @file cpu/scf/internal/x2c.cpp
/// @brief One-step spin-free x2c-1e decoupling (X2cWorkspace).

#include "atomiverse/cpu/scf/internal/x2c.h"

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include "x2c_matrix.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using namespace x2c;

/// @brief R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2} S^{1/2} (eigenvalue
///        threshold 1e-14).
RealMatrix get_r(const RealMatrix& S, const RealMatrix& S_tilde)
{
    constexpr double kTau = 1e-14;
    auto [s_eig, V] = xt::linalg::eigh(S);
    const int n = static_cast<int>(S.shape(0));

    int first = 0;
    while (first < n && s_eig(first) <= kTau)
        ++first;
    const int m = n - first;
    if (m == 0)
    {
        throw std::runtime_error("X2cWorkspace: every overlap eigenvalue below 1e-14 — no "
                                 "basis left for the renormalisation matrix R");
    }

    // r_mid = s^{−1/2} Vᵀ S̃ V s^{−1/2} over kept directions (m × m).
    const RealMatrix kept = xt::view(V, xt::all(), xt::range(first, n));
    RealMatrix St_proj = xt::linalg::dot(xt::transpose(kept), xt::linalg::dot(S_tilde, kept));
    for (int a = 0; a < m; ++a)
    {
        for (int b = 0; b < m; ++b)
            St_proj(a, b) /= std::sqrt(s_eig(first + a)) * std::sqrt(s_eig(first + b));
    }

    auto [w1, v1] = xt::linalg::eigh(St_proj);
    RealMatrix r_mid = xt::zeros<double>({m, m});
    for (int k = 0; k < m; ++k)
    {
        if (w1(k) <= kTau)
            continue;
        const double inv_sqrt_w = 1.0 / std::sqrt(w1(k));
        for (int i = 0; i < m; ++i)
        {
            const double vi = v1(i, k) * inv_sqrt_w;
            for (int j = 0; j < m; ++j)
                r_mid(i, j) += vi * v1(j, k);
        }
    }

    // r_small[a,b] = s_a^{−1/2} * r_mid[a,b] * s_b^{1/2}
    RealMatrix r_small = xt::zeros<double>({m, m});
    for (int a = 0; a < m; ++a)
    {
        const double inv_sa = 1.0 / std::sqrt(s_eig(first + a));
        for (int b = 0; b < m; ++b)
        {
            const double sb = std::sqrt(s_eig(first + b));
            r_small(a, b) = inv_sa * r_mid(a, b) * sb;
        }
    }

    // R = V[:,kept] r_small V[:,kept]ᵀ
    return xt::linalg::dot(kept, xt::linalg::dot(r_small, xt::transpose(kept)));
}

/// @brief X = C_S C_L⁻¹, i.e. solve C_Lᵀ Xᵀ = C_Sᵀ.
RealMatrix x_from_components(const RealMatrix& Cl, const RealMatrix& Cs)
{
    return xt::transpose(xt::linalg::solve(xt::transpose(Cl), xt::transpose(Cs)));
}

// Transform the inverse metric root back through the overlap eigenbasis.
RealMatrix renormalization(const RealVector& w_sqrt, const RealMatrix& v_s, const RealVector& wr0_sqrt,
                           const RealMatrix& vr0)
{
    const int n = static_cast<int>(w_sqrt.size());
    RealMatrix vr0_scaled = vr0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            vr0_scaled(i, j) /= wr0_sqrt(j);
    }
    RealMatrix R0b = xt::linalg::dot(vr0_scaled, xt::transpose(vr0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            R0b(i, j) *= w_sqrt(j);
            R0b(i, j) /= w_sqrt(i);
        }
    }
    return xt::linalg::dot(v_s, xt::linalg::dot(R0b, xt::transpose(v_s)));
}

/// @brief R¹ of JCP 135, 084114 (2011) Eq. (34).
///
/// `s_nesc0_vbas` is already v_sᵀ S̃ v_s (the caller’s `s_nesc0_vbas`).
/// `s1_ao` / `s_nesc1_ao` are still in the AO basis.
RealMatrix get_r1(const RealVector& w_sqrt, const RealMatrix& v_s, const RealMatrix& s_nesc0_vbas,
                  const RealMatrix& s1_ao, const RealMatrix& s_nesc1_ao, const RealVector& wr0_sqrt,
                  const RealMatrix& vr0)
{
    const int n = static_cast<int>(w_sqrt.size());
    RealVector w_invsqrt = xt::zeros<double>({n});
    RealVector wr0_invsqrt = xt::zeros<double>({n});
    for (int i = 0; i < n; ++i)
    {
        w_invsqrt(i) = 1.0 / w_sqrt(i);
        wr0_invsqrt(i) = 1.0 / wr0_sqrt(i);
    }

    const RealMatrix s1 = product(v_s, product(s1_ao, v_s), 'T');
    const RealMatrix sn1 = product(v_s, product(s_nesc1_ao, v_s), 'T');

    RealMatrix s1_sqrt = xt::zeros<double>({n, n});
    RealMatrix s1_invsqrt = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            s1_sqrt(i, j) = s1(i, j) / (w_sqrt(i) + w_sqrt(j));
            const double num = (w_invsqrt(i) * w_invsqrt(i)) * s1(i, j) * (w_invsqrt(j) * w_invsqrt(j));
            s1_invsqrt(i, j) = num / -(w_invsqrt(i) + w_invsqrt(j));
        }
    }

    RealMatrix R1_mid = product(s1_invsqrt, s_nesc0_vbas);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            R1_mid(i, j) *= w_invsqrt(j);
    }
    R1_mid = R1_mid + xt::transpose(R1_mid);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            R1_mid(i, j) += w_invsqrt(i) * sn1(i, j) * w_invsqrt(j);
    }

    R1_mid = product(vr0, product(R1_mid, vr0), 'T');
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            R1_mid(i, j) /= -(wr0_invsqrt(i) + wr0_invsqrt(j));
            R1_mid(i, j) *= (wr0_invsqrt(i) * wr0_invsqrt(i)) * (wr0_invsqrt(j) * wr0_invsqrt(j));
        }
    }

    RealMatrix vr0_wr0_sqrt = vr0;
    RealMatrix vr0_s0_sqrt = xt::transpose(vr0);
    RealMatrix vr0_s0_invsqrt = xt::transpose(vr0);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            vr0_wr0_sqrt(i, j) *= wr0_invsqrt(j);
            vr0_s0_sqrt(i, j) *= w_sqrt(j);
            vr0_s0_invsqrt(i, j) *= w_invsqrt(j);
        }
    }

    RealMatrix R1 = product(vr0_s0_invsqrt, product(R1_mid, vr0_s0_sqrt), 'T');
    R1 = R1 + product(s1_invsqrt, product(vr0_wr0_sqrt, vr0_s0_sqrt));
    R1 = R1 + product(vr0_s0_invsqrt, product(vr0_wr0_sqrt, s1_sqrt, 'T'), 'T');
    return product(v_s, product(R1, v_s, 'N', 'T'));
}

} // namespace

X2cWorkspace::X2cWorkspace(const RealMatrix& S, const RealMatrix& T, const RealMatrix& V, const RealMatrix& W, double c)
{
    const int n = static_cast<int>(S.shape(0));
    if (static_cast<int>(S.shape(1)) != n || static_cast<int>(T.shape(0)) != n || static_cast<int>(T.shape(1)) != n ||
        static_cast<int>(V.shape(0)) != n || static_cast<int>(V.shape(1)) != n || static_cast<int>(W.shape(0)) != n ||
        static_cast<int>(W.shape(1)) != n)
    {
        throw std::invalid_argument("X2cWorkspace: S/T/V/W must be square and equal-sized (got n=" + std::to_string(n) +
                                    ")");
    }
    if (!(c > 0.0) || !std::isfinite(c))
        throw std::invalid_argument("X2cWorkspace: speed of light c must be finite and positive");

    const double c2 = c * c;
    const double inv_4c2 = 0.25 / c2;
    const double inv_2c2 = 0.5 / c2;
    const int n2 = 2 * n;

    // Modified Dirac matrix h and metric M (kinetic-balance, spin-free).
    RealMatrix h = xt::zeros<double>({n2, n2});
    RealMatrix M = xt::zeros<double>({n2, n2});
    fill_modified_dirac(h, M, V, T, W, S, inv_4c2, inv_2c2);

    // Generalised eigenproblem h A = M A ε. Take the upper half a[:, n:] of the
    // ascending spectrum (positive-energy branch). Filter ε > −c² and keep the
    // n largest if the split is not exactly half-and-half.
    RealMatrix A_mat;
    RealVector eigs;
    try
    {
        auto sol = linalg::diagonalize_fock_generalized(h, M);
        eigs = std::move(sol.first);
        A_mat = std::move(sol.second);
    }
    catch (const std::runtime_error& e)
    {
        throw std::runtime_error(std::string("X2cWorkspace: Dirac generalised eigenproblem "
                                             "failed (metric not positive-definite?): ") +
                                 e.what());
    }

    // eigs ascends, so a positive-energy solution exists if the last one is.
    if (!(eigs(n2 - 1) > -c2))
        throw std::runtime_error("X2cWorkspace: no positive-energy Dirac solutions (ε > −c²)");

    // Large / small component blocks of the n highest positive states.
    // Walk descending so column 0 holds the most positive solution; the
    // ordering is immaterial for X = C_S C_L⁻¹.
    RealMatrix Cl = xt::zeros<double>({n, n});
    RealMatrix Cs = xt::zeros<double>({n, n});
    int col = 0;
    for (int k = n2 - 1; k >= 0 && col < n; --k)
    {
        if (eigs(k) <= -c2)
            continue;
        for (int i = 0; i < n; ++i)
        {
            Cl(i, col) = A_mat(i, k);
            Cs(i, col) = A_mat(n + i, k);
        }
        ++col;
    }
    if (col < n)
    {
        throw std::runtime_error("X2cWorkspace: fewer than n positive-energy Dirac solutions "
                                 "(got " +
                                 std::to_string(col) + ", need " + std::to_string(n) + ")");
    }

    // X = C_S C_L⁻¹  ⇔  solve C_Lᵀ Xᵀ = C_Sᵀ
    RealMatrix X;
    try
    {
        X = x_from_components(Cl, Cs);
    }
    catch (...)
    {
        throw std::runtime_error("X2cWorkspace: large-component block C_L is singular — cannot "
                                 "form the decoupling matrix X");
    }

    // S̃ = S + X† T X / (2c²)
    const RealMatrix TX = xt::linalg::dot(T, X);
    const RealMatrix XtTX = xt::linalg::dot(xt::transpose(X), TX);
    const RealMatrix S_tilde = S + XtTX * inv_2c2;

    // h1 = V + T X + X† T + X† (W/(4c²) − T) X
    //    = V + TX + (TX)† − X†TX + X†WX/(4c²)
    const RealMatrix XtWX = xt::linalg::dot(xt::transpose(X), xt::linalg::dot(W, X));
    RealMatrix h1 = V + TX + xt::transpose(TX) - XtTX + XtWX * inv_4c2;
    h1 = 0.5 * (h1 + xt::transpose(h1));

    const RealMatrix R = get_r(S, S_tilde);
    hcore_ = xt::linalg::dot(xt::transpose(R), xt::linalg::dot(h1, R));
    hcore_ = 0.5 * (hcore_ + xt::transpose(hcore_));
}

namespace
{
void check_gradient_input(const xt::xtensor<double, 2>& S_in, const xt::xtensor<double, 2>& T_in,
                          const xt::xtensor<double, 2>& V_in, const xt::xtensor<double, 2>& W_in,
                          const xt::xtensor<double, 4>& dS, const xt::xtensor<double, 4>& dT,
                          const xt::xtensor<double, 4>& dV, const xt::xtensor<double, 4>& dW, double c)
{
    const int n = static_cast<int>(S_in.shape(0));
    const auto square = [&](const xt::xtensor<double, 2>& M, const char* name) {
        if (static_cast<int>(M.shape(0)) != n || static_cast<int>(M.shape(1)) != n)
        {
            throw std::invalid_argument(std::string("x2c_hcore_gradient: ") + name +
                                        " must be n×n with n=" + std::to_string(n));
        }
    };
    square(S_in, "S");
    square(T_in, "T");
    square(V_in, "V");
    square(W_in, "W");
    if (!(c > 0.0) || !std::isfinite(c))
        throw std::invalid_argument("x2c_hcore_gradient: speed of light c must be finite and positive");

    int natm = -1;
    const auto check4 = [&](const xt::xtensor<double, 4>& A, const char* name) {
        if (static_cast<int>(A.shape(1)) != 3 || static_cast<int>(A.shape(2)) != n || static_cast<int>(A.shape(3)) != n)
            throw std::invalid_argument(std::string("x2c_hcore_gradient: ") + name + " must be [n_atoms, 3, n, n]");
        const int na = static_cast<int>(A.shape(0));
        if (natm < 0)
        {
            natm = na;
        }
        else if (na != natm)
        {
            throw std::invalid_argument("x2c_hcore_gradient: derivative tensors disagree on n_atoms");
        }
    };
    check4(dS, "dS");
    check4(dT, "dT");
    check4(dV, "dV");
    check4(dW, "dW");
}
} // namespace

xt::xtensor<double, 4> x2c_hcore_gradient(const xt::xtensor<double, 2>& S_in, const xt::xtensor<double, 2>& T_in,
                                          const xt::xtensor<double, 2>& V_in, const xt::xtensor<double, 2>& W_in,
                                          const xt::xtensor<double, 4>& dS, const xt::xtensor<double, 4>& dT,
                                          const xt::xtensor<double, 4>& dV, const xt::xtensor<double, 4>& dW, double c,
                                          X2cHessian* hessian)
{
    const int n = static_cast<int>(S_in.shape(0));
    check_gradient_input(S_in, T_in, V_in, W_in, dS, dT, dV, dW, c);
    const int natm = static_cast<int>(dS.shape(0));

    // RealMatrix is column-major; the integral blocks are row-major.
    const RealMatrix S = S_in;
    const RealMatrix T = T_in;
    const RealMatrix V = V_in;
    const RealMatrix Wp = W_in;

    const double c2 = c * c;
    const double inv_4c2 = 0.25 / c2;
    const double inv_2c2 = 0.5 / c2;
    const int n2 = 2 * n;

    // Modified Dirac matrix and metric.
    RealMatrix h0 = xt::zeros<double>({n2, n2});
    RealMatrix M0 = xt::zeros<double>({n2, n2});
    fill_modified_dirac(h0, M0, V, T, Wp, S, inv_4c2, inv_2c2);

    RealVector e0;
    RealMatrix c0;
    try
    {
        auto sol = linalg::diagonalize_fock_generalized(h0, M0);
        e0 = std::move(sol.first);
        c0 = std::move(sol.second);
    }
    catch (const std::runtime_error& e)
    {
        throw std::runtime_error(std::string("x2c_hcore_gradient: Dirac generalised eigenproblem "
                                             "failed: ") +
                                 e.what());
    }
    // Take the upper half of the ascending spectrum as the positive-energy
    // block (columns n:). The gap about −c² is O(c²).
    if (!(e0(n - 1) < -c2) || !(e0(n) > -c2))
    {
        throw std::runtime_error("x2c_hcore_gradient: Dirac spectrum does not split into n "
                                 "negative and n positive states (ε ≷ −c²) — refusing to build "
                                 "dh^X2C");
    }

    // Positive-energy block is columns [n, 2n).
    const RealMatrix Cl = xt::view(c0, xt::range(0, n), xt::range(n, n2));
    const RealMatrix Cs = xt::view(c0, xt::range(n, n2), xt::range(n, n2));
    RealMatrix X;
    try
    {
        X = x_from_components(Cl, Cs);
    }
    catch (...)
    {
        throw std::runtime_error("x2c_hcore_gradient: large-component block C_L is singular — "
                                 "cannot form the decoupling matrix X");
    }

    // R derivatives need a positive metric in every working direction.
    auto [w_s_raw, v_s_raw] = xt::linalg::eigh(S);
    RealVector w_s = w_s_raw;
    RealMatrix v_s = v_s_raw;
    RealVector w_sqrt = xt::zeros<double>({n});
    for (int i = 0; i < n; ++i)
    {
        if (!(w_s(i) > 1e-14))
        {
            throw std::runtime_error("x2c_hcore_gradient: overlap eigenvalue " + std::to_string(w_s(i)) +
                                     " is below 1e-14 — the x2c-1e gradient "
                                     "needs a positive-definite "
                                     "overlap; canonical projection of R is not this path");
        }
        w_sqrt(i) = std::sqrt(w_s(i));
    }

    const RealMatrix TX = xt::linalg::dot(T, X);
    const RealMatrix t0x0 = TX * inv_2c2;
    const RealMatrix S_tilde = S + xt::linalg::dot(xt::transpose(X), t0x0);
    const RealMatrix s_nesc0_vbas = xt::linalg::dot(xt::transpose(v_s), xt::linalg::dot(S_tilde, v_s));

    RealMatrix R0_mid = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            R0_mid(i, j) = s_nesc0_vbas(i, j) / (w_sqrt(i) * w_sqrt(j));
    }
    auto [wr0_raw, vr0_raw] = xt::linalg::eigh(R0_mid);
    RealVector wr0 = wr0_raw;
    RealMatrix vr0 = vr0_raw;
    RealVector wr0_sqrt = xt::zeros<double>({n});
    for (int i = 0; i < n; ++i)
    {
        if (!(wr0(i) > 1e-14))
        {
            throw std::runtime_error("x2c_hcore_gradient: NESC metric eigenvalue " + std::to_string(wr0(i)) +
                                     " is not positive — cannot form R¹");
        }
        wr0_sqrt(i) = std::sqrt(wr0(i));
    }

    const RealMatrix R0 = renormalization(w_sqrt, v_s, wr0_sqrt, vr0);

    RealMatrix c_fw0 = xt::zeros<double>({n2, n});
    write_fw(c_fw0, R0, xt::linalg::dot(X, R0));
    const RealMatrix h0_fw_half = xt::linalg::dot(h0, c_fw0);

    // (C_S^- - X C_L^-) couples the two branches. The corresponding
    // positive block vanishes by definition of X, including for rotations
    // inside a degenerate electronic subspace.
    const RealMatrix negative = xt::view(c0, xt::all(), xt::range(0, n));
    const RealMatrix positive = xt::view(c0, xt::all(), xt::range(n, n2));
    const RealMatrix cl_neg = xt::view(negative, xt::range(0, n), xt::all());
    const RealMatrix coupling = xt::view(negative, xt::range(n, n2), xt::all()) - xt::linalg::dot(X, cl_neg);
    constexpr double kDegen = 1e-7;
    RealMatrix gap = xt::zeros<double>({n, n});
    for (int p = 0; p < n; ++p)
    {
        for (int i = 0; i < n; ++i)
        {
            const double dep = e0(n + i) - e0(p);
            gap(p, i) = std::abs(dep) < kDegen ? 0.0 : 1.0 / dep;
        }
    }

    if (hessian)
    {
        auto& cache = *hessian;
        cache.first_.resize(3 * dS.shape(0));
        cache.scale_ = inv_2c2;
        cache.positive_ = positive;
        cache.negative_ = negative;
        cache.energies_ = xt::view(e0, xt::range(n, n2));
        cache.gap_ = gap;
        cache.coupling_ = coupling;
        cache.large_lu_ = xt::transpose(Cl);
        cache.pivots_.resize(n);
        if (cxxlapack::getrf(n, n, cache.large_lu_.data(), n, cache.pivots_.data()) != 0)
            throw std::runtime_error("X2cHessian: singular large component");
        cache.x_ = X;
        cache.r_ = R0;
        cache.tx_ = t0x0;
        cache.f_ = c_fw0;
        cache.hf_ = h0_fw_half;
        // Z = S⁻¹ S̃. Right and left eigenvectors differ by the overlap metric.
        cache.roots_ = wr0_sqrt;
        const RealMatrix basis = vr0 / xt::view(w_sqrt, xt::all(), xt::newaxis());
        cache.right_ = product(v_s, basis);
        cache.left_ = product(cache.right_, S, 'T');
        cache.inverse_s_ = product(cache.right_, cache.right_, 'N', 'T');
        cache.z_ = product(cache.inverse_s_, S_tilde);
    }

    xt::xtensor<double, 4> out = xt::zeros<double>({natm, 3, n, n});
    std::exception_ptr failure;
#pragma omp parallel for collapse(2) schedule(static)
    for (int a = 0; a < natm; ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            try
            {
                const RealMatrix s1 = xt::view(dS, a, d, xt::all(), xt::all());
                const RealMatrix t1 = xt::view(dT, a, d, xt::all(), xt::all());
                const RealMatrix v1 = xt::view(dV, a, d, xt::all(), xt::all());
                const RealMatrix w1 = xt::view(dW, a, d, xt::all(), xt::all());

                RealMatrix h1 = xt::zeros<double>({n2, n2});
                RealMatrix m1 = xt::zeros<double>({n2, n2});
                fill_modified_dirac(h1, m1, v1, t1, w1, s1, inv_4c2, inv_2c2);

                RealMatrix response = product(h1, positive);
                const RealMatrix metric = product(m1, positive);
                for (int i = 0; i < n; ++i)
                {
                    for (int p = 0; p < n2; ++p)
                        response(p, i) -= metric(p, i) * e0(n + i);
                }
                const RealMatrix amplitudes = product(negative, response, 'T') * gap;
                const RealMatrix tmp = product(coupling, amplitudes);
                RealMatrix x1;
                try
                {
                    x1 = hessian ? hessian->solve_large(tmp) : x_from_components(Cl, tmp);
                }
                catch (...)
                {
                    throw std::runtime_error("x2c_hcore_gradient: large-component block C_L is "
                                             "singular while solving for X¹");
                }

                RealMatrix s_nesc1 = product(x1, t0x0, 'T');
                s_nesc1 = s_nesc1 + xt::transpose(s_nesc1);
                const RealMatrix m1_ss = xt::view(m1, xt::range(n, n2), xt::range(n, n2));
                s_nesc1 = s_nesc1 + product(X, product(m1_ss, X), 'T') + s1;

                const RealMatrix R1 = get_r1(w_sqrt, v_s, s_nesc0_vbas, s1, s_nesc1, wr0_sqrt, vr0);

                RealMatrix c_fw1 = xt::zeros<double>({n2, n});
                const RealMatrix small = product(X, R1) + product(x1, R0);
                write_fw(c_fw1, R1, small);

                // hfw¹ = c_fw¹† h c_fw⁰ + h.c. + c_fw⁰† h¹ c_fw⁰.
                RealMatrix hfw = product(c_fw1, h0_fw_half, 'T');
                hfw = hfw + xt::transpose(hfw);
                const RealMatrix dh_f = product(h1, c_fw0);
                hfw = hfw + product(c_fw0, dh_f, 'T');
                if (hessian)
                {
                    // Fix the electronic projection of C. C_x=N U_x, so the
                    // entire electronic energy derivative is Cᵀ(H_x C-M_x C E).
                    auto& one = hessian->first_[3 * a + d];
                    one.amplitude = amplitudes;
                    one.energy = product(positive, response, 'T');
                    one.large = product(cl_neg, amplitudes);
                    one.projected_h = product(negative, product(h1, negative), 'T');
                    one.projected_m = product(negative, product(m1, negative), 'T');
                    one.metric = product(negative, metric, 'T') + amplitudes;
                    one.dx = x1;
                    one.ds = s1;
                    one.dz = product(hessian->inverse_s_, s_nesc1 - product(s1, hessian->z_));
                    one.dr = R1;
                    one.dt_x = product(m1_ss, X);
                    one.dtx = one.dt_x + product(T, x1) * inv_2c2;
                    one.df = c_fw1;
                    one.dh_f = dh_f;
                    one.h_df = product(h0, c_fw1);
                }
                xt::view(out, a, d, xt::all(), xt::all()) = 0.5 * (hfw + xt::transpose(hfw));
            }
            catch (...)
            {
#pragma omp critical(x2c_gradient_failure)
                if (!failure)
                    failure = std::current_exception();
            }
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    return out;
}

} // namespace ATV::cpu::scf::internal
