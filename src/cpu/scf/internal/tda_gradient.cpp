/// @file cpu/scf/internal/tda_gradient.cpp
/// @brief Total singlet CIS gradient, following PySCF grad.tdrhf.grad_elec.
#include "atomiverse/cpu/scf/internal/tda_gradient.h"

#include <cmath>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/linear_solve.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/tdhf_pack.h"

namespace ATV::cpu::scf::internal {

using xt::linalg::dot;

RealVector cis_adjoint(const OrbitalHessian& oh, const RealVector& rhs) {
    constexpr auto ch = Channel::singlet;
    const double norm = xt::linalg::norm(rhs);
    if (norm == 0)
        return rhs;
    const auto apply = [&](const RealVector& v) {
        return oh.sigma_plus(v, ch);
    };
    RealVector z;
    if (oh.n_ov() <= 256)
        z = xt::linalg::solve(oh.dense_plus(ch), rhs);
    else
        z = linalg::solve_pcg(apply, oh.diagonal_plus(ch), rhs, 1e-10, 200);
    const RealVector residual = apply(z) - rhs;
    if (!(xt::linalg::norm(residual) <= 1e-10 * std::max(1.0, norm)))
        throw std::runtime_error("CIS orbital response did not converge");
    return z;
}

RealMatrix cis_difference(const RealMatrix& u) {
    const int nv = u.shape()[0], no = u.shape()[1], n = no + nv;
    RealMatrix dm = xt::zeros<double>({n, n});
    auto o = xt::range(0, no), v = xt::range(no, n);
    xt::view(dm, o, o) = -dot(xt::transpose(u), u);
    xt::view(dm, v, v) = dot(u, xt::transpose(u));
    return dm;
}

std::vector<double> tda_analytic_forces(const Frame& frame,
                                        const IntegralView& pack,
                                        const SlaterDeterminant& det,
                                        double energy, int state) {
    const auto& eri = pack.ERI;
    const OrbitalHessian oh{det, eri};
    if (state < 0 || state >= oh.n_ov())
        throw std::invalid_argument("TDA::forces: state out of range");
    const auto roots = TDHFPack{oh, Channel::singlet}.tda(state + 1);
    const int no = oh.n_occ(), nv = oh.n_virt(), nm = no + nv;
    const auto spin = SlaterDeterminant::Spin::alpha;
    const auto& c = det.coefficients(spin);
    const auto& eps = det.orbital_energies(spin);
    const int n = c.shape()[0];
    auto o = xt::range(0, no), v = xt::range(no, nm);
    const RealMatrix co = xt::view(c, xt::all(), o);
    const RealMatrix cv = xt::view(c, xt::all(), v);
    const RealMatrix u =
        xt::reshape_view(xt::view(roots.X, state, xt::all()), {nv, no});
    RealMatrix dm = cis_difference(u);
    const RealMatrix diff = dot(c, dot(dm, xt::transpose(c)));
    const RealMatrix t = dot(cv, dot(u, xt::transpose(co)));

    // U = sqrt(2) X. Combining the two exchange channels before the
    // contraction gives 2J(T)-K(T), where T must remain nonsymmetric.
    RealMatrix gd = xt::zeros<double>({n, n}), gt = gd;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double d = 0, tr = 0;
            for (int k = 0; k < n; ++k)
                for (int l = 0; l < n; ++l) {
                    const double f = 2 * eri(i, j, k, l) - eri(i, k, j, l);
                    d += f * diff(k, l);
                    tr += f * t(k, l);
                }
            gd(i, j) = d;
            gt(i, j) = tr;
        }
    const RealMatrix g = dot(xt::transpose(c), dot(gt, c));
    const RealMatrix goo = xt::view(g, o, o), gvv = xt::view(g, v, v),
                     gvo = xt::view(g, v, o);
    const RealMatrix uoo = dot(u, xt::transpose(goo));
    const RealMatrix rhs = 4.0 * (uoo - dot(xt::transpose(gvv), u))
                           - 2.0 * dot(xt::transpose(cv), dot(gd, co));
    const RealVector solution =
        cis_adjoint(oh, xt::reshape_view(rhs, {oh.n_ov()}));
    const RealMatrix z = xt::reshape_view(solution, {nv, no});
    const RealMatrix za = dot(cv, dot(z, xt::transpose(co)));
    const RealMatrix zs = 0.5 * (za + xt::transpose(za));
    const CisDerivative cis{diff + zs, t};

    // Add the relaxed response to the occupied overlap multiplier.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double d = 0;
            for (int k = 0; k < n; ++k)
                for (int l = 0; l < n; ++l)
                    d += (2 * eri(i, j, k, l) - eri(i, k, j, l)) * zs(k, l);
            gd(i, j) += d;
        }
    RealMatrix im = xt::zeros<double>({nm, nm});
    xt::view(im, o, o) =
        dot(xt::transpose(co), dot(gd, co)) + 2.0 * dot(xt::transpose(gvo), u);
    xt::view(im, v, v) = 2.0 * dot(u, xt::transpose(gvo));
    xt::view(im, v, o) = 4.0 * uoo;
    xt::view(dm, v, o) = z;
    for (int i = 0; i < no; ++i)
        dm(i, i) += 2;
    for (int i = 0; i < nm; ++i)
        for (int j = 0; j < nm; ++j)
            im(i, j) +=
                dm(i, j)
                * (i >= no && j < no ? eps(j) : 0.5 * (eps(i) + eps(j)));
    const RealMatrix weighted = dot(c, dot(im, xt::transpose(c)));
    const RealMatrix ground = 2.0 * dot(co, xt::transpose(co));
    const RealMatrix total = ground + cis.relaxed;
    const IntegralDerivPack deriv{pack};
    xt::xtensor<double, 2> grad = deriv.dV_nuc;
    for (int a = 0; a < frame.nlocal(); ++a)
        for (int d = 0; d < 3; ++d)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    grad(a, d) +=
                        total(i, j)
                            * (deriv.dT(a, d, i, j) + deriv.dV(a, d, i, j))
                        - weighted(i, j) * deriv.dS(a, d, i, j);
    accumulate_two_electron_gradient(grad, pack, ground, {}, {},
                                     MeanFieldType::HF, SpinType::Restricted,
                                     {}, &cis);
    const GradientResult result{FromHartreeBohr{}, grad,
                                energy + roots.omega(state)};
    return {result.forces.begin(), result.forces.end()};
}
} // namespace ATV::cpu::scf::internal
