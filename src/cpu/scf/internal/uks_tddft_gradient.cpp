/// @file
/// @brief Analytic LSDA excited-state forces, Furche and Ahlrichs, JCP 117, 7433 (2002).
#include "atomiverse/cpu/scf/internal/uks_tddft_gradient.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <tuple>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/tda_gradient.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include "atomiverse/electronic/vwn5_endpoint.h"

namespace ATV::cpu::scf::internal
{
using xt::linalg::dot;

LsdaDerivatives lsda_derivatives(double alpha, double beta)
{
    using namespace ATV::electronic::internal;
    const ProjectedSpinDensity density(alpha, beta);
    if (density.vacuum())
        return {};
    const double a = std::max(density.alpha, kSpinDensityFloor);
    const double b = std::max(density.beta, kSpinDensityFloor);
    const double rho = a + b;
    const double x = std::sqrt(std::cbrt(3 / (4 * std::numbers::pi * rho)));
    const double z = (a - b) / rho;
    const double up = 2 * a / rho;
    const double down = 2 * b / rho;
    const double u = std::cbrt(up);
    const double d = std::cbrt(down);
    VwnSpin spin{z, 0, 0, kSpinInterpolationCurvature};
    spin_interpolation(up, down, u, d, spin.fz, spin.dfz);
    const double second = (4. / 9) * (1 / (u * u) + 1 / (d * d)) / kSpinInterpolationDenominator;
    const double third = (8. / 27) * (1 / (down * d * d) - 1 / (up * u * u)) / kSpinInterpolationDenominator;
    const auto angular2 = [&](VwnSpin::Channels c) {
        const double s = c.spin / spin.fpp_zero;
        const double h = c.ferro - c.para - s;
        return second * (s + h * z * z * z * z) + h * (8 * spin.dfz * z * z * z + 12 * spin.fz * z * z);
    };
    // Differentiate the two rational terms of VwnChannel::curvature.
    const auto radial3 = [x](VwnChannel c) {
        const double q = x * x + c.b * x + c.c;
        const double qp = 2 * x + c.b;
        const auto term = [&](double offset) {
            const double r = x - offset;
            const double y = x + c.b + offset;
            return 4 / (r * r * r) + 4 * (qp + y - y * qp * qp / q) / (q * q);
        };
        return c.A * (term(0) - c.b * c.x0 / (c.x0 * c.x0 + c.b * c.x0 + c.c) * term(c.x0));
    };
    const VwnSpin::Channels e{kVwnPara.energy(x), kVwnFerro.energy(x), kVwnStiffness.energy(x)};
    const VwnSpin::Channels r{kVwnPara.radial(x), kVwnFerro.radial(x), kVwnStiffness.radial(x)};
    const VwnSpin::Channels rr{kVwnPara.curvature(x), kVwnFerro.curvature(x), kVwnStiffness.curvature(x)};
    const double s = e.spin / spin.fpp_zero;
    const double h = e.ferro - e.para - s;
    const double ezzz =
        third * (s + h * z * z * z * z) + h * (12 * second * z * z * z + 36 * spin.dfz * z * z + 24 * spin.fz * z);
    // For energy density rho*e, rho*d_s = D + l_s*d_z,
    // D = -x*d_x/6 and l_s = (+1 or -1)-z. Keep scaled derivatives
    // until the last division to avoid subtracting large tail potentials.
    const double de = -x * spin.interpolate(r) / 6;
    const double d2e = (x * x * spin.interpolate(rr) - 6 * de) / 36;
    const double d3e = -(x * x * x * spin.interpolate({radial3(kVwnPara), radial3(kVwnFerro), radial3(kVwnStiffness)}) +
                         3 * x * x * spin.interpolate(rr) - 6 * de) /
                       216;
    const double dez = -x * spin.angular_derivative(r) / 6;
    const double d2ez = (x * x * spin.angular_derivative(rr) - 6 * dez) / 36;
    const double ezz = angular2(e);
    const double dezz = -x * angular2(r) / 6;
    const double ec = spin.interpolate(e);
    const double ez = spin.angular_derivative(e);
    LsdaDerivatives result{};
    result.energy = density.total() * ec;
    const std::array<double, 2> l{down, -up};
    for (int i = 0; i < 2; ++i)
    {
        result.v[i] = ec + de + l[i] * ez;
        for (int j = i; j < 2; ++j)
        {
            result.f[i + j] = (de + d2e + (l[i] + l[j]) * dez + l[i] * l[j] * ezz) / rho;
            for (int t = j; t < 2; ++t)
            {
                result.k[i + j + t] =
                    (d3e - de + (l[i] + l[j] + l[t]) * (d2ez - dez) +
                     (l[i] * l[j] + l[i] * l[t] + l[j] * l[t]) * (dezz - ezz) + l[i] * l[j] * l[t] * ezzz) /
                    (rho * rho);
            }
        }
    }
    for (std::size_t i = 0; i < 2; ++i)
    {
        const double n = i == 0 ? density.alpha : density.beta;
        const double ex = -kSlaterExchange * kCubeRootTwo * std::cbrt(n);
        result.energy += n * ex;
        result.v[i] += 4 * ex / 3;
        // At an empty channel its transition and first density variation
        // vanish. Only use the singular factors in their weighted domain.
        if (n >= kSpinDensityFloor)
        {
            result.f[2 * i] += 4 * ex / (9 * n);
            result.k[3 * i] -= 8 * ex / (27 * n * n);
        }
    }
    return result;
}

LsdaSpectrum::LsdaSpectrum(const RealMatrix& a, const std::vector<double>& gaps)
    : LsdaSpectrum(a, gaps, static_cast<int>(gaps.size()))
{
}

TDHFPack::Roots LsdaSpectrum::lowest_roots(const RealMatrix& a, const std::vector<double>& gaps, int count)
{
    return LsdaSpectrum(a, gaps, count).roots(count);
}

LsdaSpectrum::LsdaSpectrum(const RealMatrix& a, const std::vector<double>& gaps, int count)
    : h_(2 * a), scale_(RealVector::from_shape({gaps.size()}))
{
    const auto n = gaps.size();
    if (!n || a.shape()[0] != n || a.shape()[1] != n ||
        !std::ranges::all_of(a, [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("UKS response needs a finite square A matrix");
    if (count < 1 || static_cast<std::size_t>(count) > n)
        throw std::invalid_argument("UKS response root count outside singles space");
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!(gaps[i] > 1e-10 && std::isfinite(gaps[i])))
            throw std::runtime_error("UKS response requires positive orbital gaps");
        scale_(i) = std::sqrt(gaps[i]);
        h_(i, i) -= gaps[i];
    }
    // A-B = D is diagonal. Form the lower triangle of sqrt(D) (2A-D) sqrt(D)
    // in O(n^2), keeping H unscaled to check the two original response equations.
    auto m = RealMatrix::from_shape({n, n});
    for (std::size_t j = 0; j < n; ++j)
    {
        for (std::size_t i = j; i < n; ++i)
            m(i, j) = h_(i, j) * (scale_(i) * scale_(j));
    }
    const int dim = static_cast<int>(n);
    if (count == dim)
    {
        std::tie(squared_, modes_) = xt::linalg::eigh(m);
    }
    else
    {
        // Reduction remains cubic. Back-transform only k vectors (O(n^2 k)).
        // Index 1 includes the lowest algebraic eigenvalue even for an instability.
        constexpr int first = 1;
        constexpr double zero = 0.;
        const int lw = 26 * dim;
        const int liw = 10 * dim;
        std::vector<double> work(lw);
        std::vector<int> iwork(liw);
        std::vector<int> support(std::size_t{2} * count);
        RealVector values = RealVector::from_shape({n});
        modes_.resize({n, static_cast<std::size_t>(count)});
        int found = 0;
        int info = 0;
        dsyevr_("V", "I", "L", &dim, m.data(), &dim, &zero, &zero, &first, &count, &zero, &found, values.data(),
                modes_.data(), &dim, support.data(), work.data(), &lw, iwork.data(), &liw, &info);
        if (info != 0 || found != count)
            throw std::runtime_error("UKS response eigensolve failed");
        squared_ = xt::view(values, xt::range(0, count));
    }
    if (!std::ranges::all_of(squared_, [](double v) { return v > 1e-10 && std::isfinite(v); }))
        throw std::runtime_error("UKS response has an imaginary or zero excitation");
}

void LsdaSpectrum::require_isolated(int state) const
{
    if (state < 0 || static_cast<std::size_t>(state) >= squared_.size())
        throw std::invalid_argument("UKS response state out of range");
    const auto i = static_cast<std::size_t>(state);
    const double e = std::sqrt(squared_(i));
    if ((i && e - std::sqrt(squared_(i - 1)) <= 1e-7) ||
        (i + 1 < squared_.size() && std::sqrt(squared_(i + 1)) - e <= 1e-7))
        throw std::runtime_error("UKS TDDFT forces require an isolated root");
}

TDHFPack::Roots LsdaSpectrum::roots(int count) const
{
    const auto n = scale_.size();
    const auto k = static_cast<std::size_t>(count);
    if (count < 1 || k > squared_.size())
        throw std::invalid_argument("UKS response root count outside singles space");
    TDHFPack::Roots out;
    out.omega.resize({k});
    out.X.resize({k, n});
    out.Y.resize({k, n});
    for (std::size_t i = 0; i < k; ++i)
    {
        const double omega = std::sqrt(squared_(i));
        out.omega(i) = omega;
        const RealVector u = xt::view(modes_, xt::all(), i);
        const RealVector p = scale_ * u / std::sqrt(omega);
        const RealVector q = std::sqrt(omega) * u / scale_;
        const RealVector rp = dot(h_, p) - omega * q;
        const RealVector rq = scale_ * scale_ * q - omega * p;
        if (!(xt::linalg::norm(rp) < 1e-9 && xt::linalg::norm(rq) < 1e-9 && std::abs(dot(p, q)() - 1) < 1e-10))
            throw std::runtime_error("UKS full response failed residual or metric check");
        xt::view(out.X, i, xt::all()) = 0.5 * (p + q);
        xt::view(out.Y, i, xt::all()) = 0.5 * (p - q);
    }
    return out;
}

RealVector LsdaSpectrum::adjoint(const RealVector& b) const
{
    // H^-1 = sqrt(gap) U diag(omega^-2) U^T sqrt(gap), O(n^2) per root.
    const RealVector projected = dot(xt::transpose(modes_), RealVector(scale_ * b));
    const RealVector z = -scale_ * dot(modes_, RealVector(projected / squared_));
    const RealVector residual = dot(h_, z) + b;
    if (!(xt::linalg::norm(residual) < 1e-10))
        throw std::runtime_error("UKS orbital adjoint did not converge");
    return z;
}

namespace
{
using Spin = SlaterDeterminant::Spin;

// MO matrices use occupied then virtual columns, independently for each spin.
struct ChannelData
{
    RealMatrix c, p, difference, ground, transition, relaxed, g, w;
    RealVector eps;
    int offset{};
};

ChannelData channel_data(const RealMatrix& co, const RealMatrix& cv, const std::vector<int>& occupied,
                         const std::vector<int>& virt, const RealVector& energies, const TDHFPack::Roots& roots,
                         int state, int offset)
{
    const auto no = occupied.size();
    const auto nv = virt.size();
    const auto n = co.shape()[0];
    ChannelData spin;
    spin.offset = offset;
    spin.c = xt::concatenate(xt::xtuple(co, cv), 1);
    spin.eps.resize({no + nv});
    for (std::size_t i = 0; i < no + nv; ++i)
        spin.eps(i) = energies(i < no ? occupied[i] : virt[i - no]);
    RealMatrix x = RealMatrix::from_shape({nv, no});
    RealMatrix y = RealMatrix::from_shape({nv, no});
    for (std::size_t j = 0; j < no; ++j)
    {
        for (std::size_t a = 0; a < nv; ++a)
        {
            x(a, j) = roots.X(state, offset + j * nv + a);
            y(a, j) = roots.Y(state, offset + j * nv + a);
        }
    }
    spin.p = x + y;
    spin.g = xt::zeros<double>({n, n});
    spin.w = spin.g;
    spin.ground = dot(co, xt::transpose(co));
    if (nv == 0)
    {
        spin.difference = xt::zeros<double>({no, no});
        spin.transition = spin.g;
        spin.relaxed = spin.g;
        return spin;
    }
    spin.difference = cis_difference(x) + cis_difference(y);
    spin.relaxed = dot(spin.c, dot(spin.difference, xt::transpose(spin.c)));
    const RealMatrix t = dot(cv, dot(spin.p, xt::transpose(co)));
    spin.transition = 0.5 * (t + xt::transpose(t));
    return spin;
}

using Channels = std::array<ChannelData, 2>;

void integrate_points(const IntegralView& pack, const XCGridBasis::Block& block, const GridPoint* points,
                      const std::array<RealMatrix, 6>& products, std::array<RealMatrix, 4>& weighted,
                      std::vector<LsdaDerivatives>& kernels, const std::vector<double>& dw,
                      xt::xtensor<double, 2>* gradient)
{
    const auto& ao = block.ao;
    const auto m = ao.size();
    const auto& phi = block.phi;
    for (int g = 0; g < block.ng; ++g)
    {
        std::array<double, 6> rho{};
        for (int j = 0; j < 6; ++j)
        {
            for (std::size_t a = 0; a < m; ++a)
                rho[j] += phi(g, a) * products[j](g, a);
        }
        auto& kernel = kernels[block.g0 + g];
        if (!gradient)
            kernel = lsda_derivatives(rho[0], rho[1]);
        const auto& point = points[g];
        double energy = kernel.energy;
        std::array<double, 2> w{};
        std::array<double, 2> ft{};
        for (int s = 0; s < 2; ++s)
        {
            const double ta = rho[4];
            const double tb = rho[5];
            ft[s] = kernel.f[s] * ta + kernel.f[s + 1] * tb;
            w[s] = kernel.f[s] * rho[2] + kernel.f[s + 1] * rho[3] + kernel.k[s] * ta * ta +
                   2 * kernel.k[s + 1] * ta * tb + kernel.k[s + 2] * tb * tb;
            energy += kernel.v[s] * rho[2 + s] + ft[s] * rho[4 + s];
            for (std::size_t a = 0; a < m; ++a)
            {
                weighted[s](g, a) = point.weight * w[s] * phi(g, a);
                if (!gradient)
                    weighted[s + 2](g, a) = point.weight * ft[s] * phi(g, a);
            }
        }
        if (!gradient)
            continue;
        for (std::size_t a = 0; a < m; ++a)
        {
            const int center = pack.shell_atom[ao[a]];
            if (center == point.parent_atom)
                continue;
            double coeff = 0;
            for (int s = 0; s < 2; ++s)
            {
                coeff += (kernel.v[s] + w[s]) * products[s](g, a) + kernel.v[s] * products[s + 2](g, a) +
                         2 * ft[s] * products[s + 4](g, a);
            }
            const std::array<double, 3> dp{block.dx(g, a), block.dy(g, a), block.dz(g, a)};
            for (int d = 0; d < 3; ++d)
            {
                const double value = 2 * point.weight * coeff * dp[d];
                (*gradient)(center, d) -= value;
                (*gradient)(point.parent_atom, d) += value;
            }
        }
        for (std::size_t i = 0; i < gradient->size(); ++i)
            gradient->data()[i] += energy * dw[g * gradient->size() + i];
    }
}

/// Integrate G and W before relaxation, then W and the explicit derivative
/// of e + v.r + t^T f t at fixed AO densities. r denotes D in pass one
/// and R in pass two. The chain rule gives (v + f r + k[t,t], v, 2 f t).
void integrate(const IntegralView& pack, const MolecularGrid& grid, const XCGridBasis& basis, const BeckeGrid& becke,
               Channels& spins, std::vector<LsdaDerivatives>& kernels, xt::xtensor<double, 2>* gradient)
{
    using linalg::internal::gemm;
    const auto n = pack.shells.size();
    const auto cart = [&](const RealMatrix& p) -> RealMatrix {
        if (pack.spherical())
            return dot(pack.c2s, dot(p, xt::transpose(pack.c2s)));
        return p;
    };
    std::array<RealMatrix, 6> densities;
    std::array<RealMatrix, 4> potentials;
    for (auto& mat : potentials)
        mat = xt::zeros<double>({n, n});
    for (int s = 0; s < 2; ++s)
    {
        densities[s] = cart(spins[s].ground);
        densities[s + 2] = cart(spins[s].relaxed);
        densities[s + 4] = cart(spins[s].transition);
    }
    std::vector<double> dw(XCGridBasis::kBlockSize * pack.atoms.size() * 3);
    for (const auto& block : basis.blocks)
    {
        const auto& ao = block.ao;
        const auto m = ao.size();
        if (!m)
            continue;
        const auto& phi = block.phi;
        const int ng = block.ng;
        const int width = static_cast<int>(m);
        std::array<RealMatrix, 6> products;
        RealMatrix sub = RealMatrix::from_shape({m, m});
        for (std::size_t j = 0; j < products.size(); ++j)
        {
            for (std::size_t a = 0; a < m; ++a)
            {
                for (std::size_t b = 0; b < m; ++b)
                    sub(a, b) = densities[j](ao[a], ao[b]);
            }
            products[j].resize(phi.shape());
            gemm('N', 'N', ng, width, width, 1., phi.data(), ng, sub.data(), width, 0., products[j].data(), ng);
        }
        const auto* points = grid.points.data() + block.g0;
        if (gradient)
            becke.response(points, block.ng, dw.data());
        std::array<RealMatrix, 4> weighted;
        const int count = gradient ? 2 : 4;
        for (int j = 0; j < count; ++j)
            weighted[j].resize(phi.shape());
        integrate_points(pack, block, points, products, weighted, kernels, dw, gradient);
        for (int j = 0; j < count; ++j)
        {
            gemm('T', 'N', width, width, ng, 1., phi.data(), ng, weighted[j].data(), ng, 0., sub.data(), width);
            for (std::size_t a = 0; a < m; ++a)
            {
                for (std::size_t b = 0; b < m; ++b)
                    potentials[j](ao[a], ao[b]) += sub(a, b);
            }
        }
    }
    for (int j = 0; j < (gradient ? 2 : 4); ++j)
    {
        auto& mat = j < 2 ? spins[j].w : spins[j - 2].g;
        if (pack.spherical())
        {
            mat = dot(xt::transpose(pack.c2s), dot(potentials[j], pack.c2s));
        }
        else
        {
            mat = std::move(potentials[j]);
        }
    }
}

RealMatrix overlap_multiplier(const ChannelData& spin, const RealMatrix& jr)
{
    const auto& c = spin.c;
    const auto& p = spin.p;
    const auto no = p.shape()[1];
    const auto nm = c.shape()[1];
    auto o = xt::range(0, no);
    auto v = xt::range(no, nm);
    const RealMatrix co = xt::view(c, xt::all(), o);
    RealMatrix im = xt::zeros<double>({nm, nm});
    xt::view(im, o, o) = dot(xt::transpose(co), dot(RealMatrix(spin.w + jr), co));
    if (no < nm)
    {
        const RealMatrix gvo = xt::view(spin.g, v, o);
        const RealMatrix goo = xt::view(spin.g, o, o);
        xt::view(im, o, o) += dot(xt::transpose(gvo), p);
        xt::view(im, v, v) = dot(p, xt::transpose(gvo));
        xt::view(im, v, o) = 2 * dot(p, goo);
    }
    for (std::size_t i = 0; i < nm; ++i)
    {
        if (i < no)
            im(i, i) += spin.eps(i);
        for (std::size_t j = 0; j < nm; ++j)
            im(i, j) += spin.difference(i, j) * (i >= no && j < no ? spin.eps(j) : 0.5 * (spin.eps(i) + spin.eps(j)));
    }
    return dot(c, dot(im, xt::transpose(c)));
}
} // namespace

std::vector<double> uks_tddft_forces(const IntegralView& pack, const ExactJK& jk, const SlaterDeterminant& det,
                                     const UnrestrictedCasida& w, const MolecularGrid& grid, GridLevel level, int state)
{
    const LsdaSpectrum spectrum(w.A, w.de);
    spectrum.require_isolated(state);
    const auto roots = spectrum.roots(std::min(w.nov, state + 2));
    Channels spins{channel_data(w.Coa, w.Cva, w.occ_a, w.virt_a, det.orbital_energies(Spin::alpha), roots, state, 0),
                   channel_data(w.Cob, w.Cvb, w.occ_b, w.virt_b, det.orbital_energies(Spin::beta), roots, state, w.na)};
    const RealMatrix diff = spins[0].relaxed + spins[1].relaxed;
    const RealMatrix t = spins[0].transition + spins[1].transition;
    RealMatrix jd;
    RealMatrix jt;
    const JKRequest requests[] = {{&diff, &jd}, {&t, &jt}};
    jk.compute(requests);
    XCGridBasis basis;
    basis.build(grid, pack.shells, pack.n_ao_cart(), true);
    const auto atoms = pack.elemental_atoms();
    const BeckeGrid becke(atoms.data(), static_cast<int>(atoms.size()), level);
    std::vector<LsdaDerivatives> kernels(grid.points.size());
    integrate(pack, grid, basis, becke, spins, kernels, nullptr);
    RealVector b = xt::zeros<double>({w.nov});
    for (auto& spin : spins)
    {
        const auto& c = spin.c;
        const auto& p = spin.p;
        const auto no = p.shape()[1];
        const auto nv = p.shape()[0];
        if (!nv)
            continue;
        auto o = xt::range(0, no);
        auto v = xt::range(no, no + nv);
        spin.g = dot(xt::transpose(c), dot(RealMatrix(spin.g + jt), c));
        const RealMatrix wm = dot(xt::transpose(c), dot(RealMatrix(spin.w + jd), c));
        const RealMatrix rhs = 2 * (xt::view(wm, v, o) + dot(RealMatrix(xt::view(spin.g, v, v)), p) -
                                    dot(p, RealMatrix(xt::view(spin.g, o, o))));
        std::copy_n(rhs.data(), rhs.size(), b.data() + spin.offset);
    }
    const auto z = spectrum.adjoint(b);
    for (auto& spin : spins)
    {
        const auto no = spin.p.shape()[1];
        const auto nv = spin.p.shape()[0];
        for (std::size_t i = 0; i < no; ++i)
        {
            for (std::size_t a = 0; a < nv; ++a)
                spin.difference(no + a, i) = z(spin.offset + i * nv + a);
        }
        const auto& c = spin.c;
        const RealMatrix r = dot(c, dot(spin.difference, xt::transpose(c)));
        spin.relaxed = 0.5 * (r + xt::transpose(r));
    }
    const ResponseDerivative response{spins[0].relaxed + spins[1].relaxed, t, ResponseDerivative::Kind::Lsda};
    RealMatrix jr;
    const JKRequest relaxed[] = {{&response.relaxed, &jr}};
    jk.compute(relaxed);
    const IntegralDerivPack deriv{pack};
    xt::xtensor<double, 2> grad = deriv.dV_nuc;
    integrate(pack, grid, basis, becke, spins, kernels, &grad);
    const RealMatrix weighted = overlap_multiplier(spins[0], jr) + overlap_multiplier(spins[1], jr);
    const RealMatrix ground = spins[0].ground + spins[1].ground;
    const RealMatrix total = ground + response.relaxed;
    for (int a = 0; a < deriv.n_atoms; ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            for (int i = 0; i < deriv.n_basis; ++i)
            {
                for (int j = 0; j < deriv.n_basis; ++j)
                {
                    grad(a, d) += total(i, j) * (deriv.dT(a, d, i, j) + deriv.dV(a, d, i, j)) -
                                  weighted(i, j) * deriv.dS(a, d, i, j);
                }
            }
        }
    }
    accumulate_two_electron_gradient(grad, pack, ground, spins[0].ground, spins[1].ground, MeanFieldType::KS,
                                     SpinType::Unrestricted, xc::XCType::LSDA, &response);
    std::vector<double> forces;
    forces.reserve(grad.size());
    for (double value : grad)
    {
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite UKS TDDFT force");
        forces.push_back(-units::convert(value, units::Force::HartreePerBohr, units::Force::eVPerAngstrom));
    }
    return forces;
}
} // namespace ATV::cpu::scf::internal
