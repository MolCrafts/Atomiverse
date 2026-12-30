/// @file cpu/scf/internal/pcm.cpp
/// @brief C-PCM / COSMO / IEF-PCM cavity + continuum solve + AO reaction field.

#include "atomiverse/cpu/scf/internal/pcm.h"
#include "rys_pair.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/lebedev_data.h"

namespace ATV::cpu::scf::internal
{

namespace
{

/// Lange & Herbert XI table (JCP 133, 244111 (2010) TABLE II) for the
/// Gaussian charge width ξ = XI / (R √w) on a Lebedev sphere of R points.
double lebedev_xi_factor(int n_leb)
{
    switch (n_leb)
    {
    case 6:
        return 4.84566077868;
    case 14:
        return 4.86458714334;
    case 26:
        return 4.85478226219;
    case 38:
        return 4.90105812685;
    case 50:
        return 4.89250673295;
    case 86:
        return 4.89741372580;
    case 110:
        return 4.90101060987;
    case 146:
        return 4.89825187392;
    case 170:
        return 4.90685517725;
    case 194:
        return 4.90337644248;
    case 302:
        return 4.90498088169;
    case 350:
        return 4.86879474832;
    case 434:
        return 4.90567349080;
    case 590:
        return 4.90624071359;
    case 770:
        return 4.90656435779;
    default:
        throw std::invalid_argument("Pcm: no tabulated Lange-Herbert xi factor for Lebedev order " +
                                    std::to_string(n_leb) + " (supported: 6,38,50,86,110,194,302,590,770)");
    }
}

const lebedev::Point* resolve_lebedev(int n, int& n_pts)
{
    if (n == 6)
    {
        n_pts = lebedev::n_6;
        return lebedev::grid_6;
    }
    if (n == 38)
    {
        n_pts = lebedev::n_38;
        return lebedev::grid_38;
    }
    if (n == 50)
    {
        n_pts = lebedev::n_50;
        return lebedev::grid_50;
    }
    if (n == 86)
    {
        n_pts = lebedev::n_86;
        return lebedev::grid_86;
    }
    if (n == 110)
    {
        n_pts = lebedev::n_110;
        return lebedev::grid_110;
    }
    if (n == 194)
    {
        n_pts = lebedev::n_194;
        return lebedev::grid_194;
    }
    if (n == 302)
    {
        n_pts = lebedev::n_302;
        return lebedev::grid_302;
    }
    if (n == 590)
    {
        n_pts = lebedev::n_590;
        return lebedev::grid_590;
    }
    if (n == 770)
    {
        n_pts = lebedev::n_770;
        return lebedev::grid_770;
    }
    throw std::invalid_argument("Pcm: unsupported Lebedev order n=" + std::to_string(n) +
                                " (supported: 6,38,50,86,110,194,302,590,770)");
}

/// Exposed fraction F of a surface point (dimensionless, 0 to 1): the product over the other spheres of
/// h((r − R_in)/R_sw), with h the C² step 10x³ − 15x⁴ + 6x⁵ (SWIG of Lange & Herbert, J. Chem. Phys. 133, 244111 (2010)).
double exposed_fraction(const std::array<double, 3>& point, int parent, const std::vector<native::Atom>& atoms,
                        const std::vector<double>& radii, int n_leb)
{
    double exposed = 1.0;
    for (std::size_t b = 0; b < atoms.size() && exposed > 0; ++b)
    {
        if (static_cast<int>(b) == parent)
            continue;
        const auto& B = atoms[b];
        const double r = std::hypot(point[0] - B.pos[0], point[1] - B.pos[1], point[2] - B.pos[2]);
        // The switching shell is as thick as the spacing of the points and lies across the sphere.
        const double shells = std::sqrt(n_leb / 14.0); // R/R_sw
        const double width = radii[b] / shells;
        const double alpha = 0.5 + shells - std::sqrt(shells * shells - 1.0 / 28.0);
        const double t = std::clamp((r - (radii[b] - alpha * width)) / width, 0.0, 1.0);
        exposed *= t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
    }
    return exposed;
}

} // namespace

double bondi_radius_ang(int Z)
{
    // Classical Bondi (J. Phys. Chem. 68, 441 (1964)) with the common PCM
    // "modified Bondi" hydrogen radius of 1.1 Å (classic Bondi H is 1.20 Å).
    // Unsupported Z throws — no fallback.
    switch (Z)
    {
    case 1:
        return 1.10; // modified Bondi H (PCM convention)
    case 2:
        return 1.40;
    case 6:
        return 1.70;
    case 7:
        return 1.55;
    case 8:
        return 1.52;
    case 9:
        return 1.47;
    case 10:
        return 1.54;
    case 15:
        return 1.80;
    case 16:
        return 1.80;
    case 17:
        return 1.75;
    case 35:
        return 1.85;
    default:
        throw std::invalid_argument("Pcm: no Bondi vdW radius tabulated for Z=" + std::to_string(Z));
    }
}

Pcm::Pcm(std::vector<native::Atom> atoms, double eps, double radii_scale, double x, int lebedev_n, SolventModel model,
         std::shared_ptr<const FrozenPolarization> frozen)
    : atoms_(std::move(atoms)), radii_scale_(radii_scale), lebedev_n_(lebedev_n), frozen_(std::move(frozen)), eps_(eps),
      x_(x), model_(model)
{
    if (atoms_.empty())
        throw std::invalid_argument("Pcm: empty atom list");
    if (!(eps_ > 0.0) || !std::isfinite(eps_))
        throw std::invalid_argument("Pcm: dielectric eps must be finite and > 0 (got " + std::to_string(eps_) + ")");
    if (!std::isfinite(radii_scale) || !(radii_scale > 0.0))
        throw std::invalid_argument("Pcm: radii_scale must be finite and > 0");
    if (!std::isfinite(x_) || x_ < 0.0)
        throw std::invalid_argument("Pcm: solvent_x must be finite and >= 0 (0=C-PCM, 0.5=COSMO)");

    if (frozen_)
    {
        if (model_ != SolventModel::CPCM || x_ != 0 || eps_ != frozen_->eps_static ||
            radii_scale != frozen_->radii_scale || lebedev_n != frozen_->lebedev_n)
            throw std::invalid_argument("Pcm: frozen polarization requires the same static C-PCM cavity settings");
        // Allow roundoff from conversion to Bohr, but never translate, rotate
        // or permute a frozen surface relative to the nuclei.
        const auto same_atom = [](const native::Atom& a, const native::Atom& b) {
            return a.Z == b.Z && std::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2]) <= 1e-11;
        };
        if (!std::ranges::equal(atoms_, frozen_->atoms, same_atom))
            throw std::invalid_argument("Pcm: frozen polarization requires identical ordered nuclei and geometry");
    }

    // IEF-PCM uses f = (ε−1)/(ε+1) (Cancès–Mennucci–Tomasi); conductor models
    // keep f = (ε−1)/(ε+x).
    if (model_ == SolventModel::IEFPCM)
    {
        f_eps_ = (eps_ - 1.0) / (eps_ + 1.0);
    }
    else
    {
        const double eps_fast = frozen_ ? frozen_->eps_optical : eps_;
        f_eps_ = (eps_fast - 1.0) / (eps_fast + x_);
    }

    place_tesserae_(radii_scale, lebedev_n);
    if (frozen_ && (pos_.size() != frozen_->charges.size() ||
                    !std::ranges::equal(pos_, frozen_->positions, [](const auto& a, const auto& b) {
                        return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= 1e-11;
                    })))
        throw std::invalid_argument("Pcm: frozen surface points do not match the target cavity");
    set_nuclear_potential_();
    if (frozen_)
    {
        factor_ = frozen_->factor;
        return;
    }
    const xt::xtensor<double, 2> D = surface_matrices_();
    if (model_ == SolventModel::IEFPCM)
    {
        set_iefpcm_kernel_(D);
    }
    else
    {
        // S is a Gaussian Coulomb Gram matrix plus a nonnegative exposure correction.
        // Its row-major lower triangle is the upper triangle seen by LAPACK.
        const int nt = n_tesserae();
        int info = 0;
        dpotrf_("U", &nt, S_.data(), &nt, &info);
        if (info != 0)
            throw std::runtime_error("Pcm: cavity Cholesky factorization failed, info=" + std::to_string(info));
        factor_ = std::make_shared<const xt::xtensor<double, 2>>(std::move(S_));
    }
}

void Pcm::place_tesserae_(double radii_scale, int lebedev_n)
{
    const int nat = static_cast<int>(atoms_.size());
    std::vector<double> R(static_cast<std::size_t>(nat));
    for (int a = 0; a < nat; ++a)
    {
        // Bondi [Å] → Bohr (atom positions already in Bohr).
        R[static_cast<std::size_t>(a)] =
            radii_scale * bondi_radius_ang(atoms_[static_cast<std::size_t>(a)].Z) * units::kAngstromInBohr;
    }

    int n_leb = 0;
    const lebedev::Point* leb = resolve_lebedev(lebedev_n, n_leb);

    // Gaussian width of the charge at a point: ξ = XI/(R √w), with w = 4π · leb_weight (unit-sphere sum = 1).
    const double xi_tab = lebedev_xi_factor(n_leb);
    for (int a = 0; a < nat; ++a)
    {
        const double Ra = R[static_cast<std::size_t>(a)];
        const auto& A = atoms_[static_cast<std::size_t>(a)];
        for (int g = 0; g < n_leb; ++g)
        {
            const std::array<double, 3> point{A.pos[0] + Ra * leb[g].x, A.pos[1] + Ra * leb[g].y,
                                              A.pos[2] + Ra * leb[g].z};
            const double exposed = exposed_fraction(point, a, atoms_, R, n_leb);
            // Weights sum to 1 over the unit sphere → area = w * 4π R² F.
            const double w4pi = leb[g].w * (4.0 * units::pi);
            if (w4pi * exposed <= 1e-16)
                continue;
            pos_.push_back(point);
            // Outward unit normal = Lebedev direction on the parent sphere.
            nrm_.push_back({leb[g].x, leb[g].y, leb[g].z});
            exposed_.push_back(exposed);
            area_.push_back(w4pi * Ra * Ra * exposed);
            R_sphere_.push_back(Ra);
            xi_.push_back(xi_tab / (Ra * std::sqrt(w4pi)));
        }
    }
    if (pos_.empty())
        throw std::runtime_error("Pcm: cavity has zero exposed tesserae (check radii / geometry)");
}

void Pcm::set_nuclear_potential_()
{
    const int nat = static_cast<int>(atoms_.size());
    const int nt = static_cast<int>(pos_.size());
    v_nuc_.resize({static_cast<std::size_t>(nt)});
    for (int k = 0; k < nt; ++k)
    {
        double vn = 0.0;
        for (int a = 0; a < nat; ++a)
        {
            const auto& A = atoms_[static_cast<std::size_t>(a)];
            const double dx = A.pos[0] - pos_[static_cast<std::size_t>(k)][0];
            const double dy = A.pos[1] - pos_[static_cast<std::size_t>(k)][1];
            const double dz = A.pos[2] - pos_[static_cast<std::size_t>(k)][2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double xi = xi_[static_cast<std::size_t>(k)];
            vn += A.Z * (r == 0.0 ? 2.0 * xi / std::sqrt(units::pi) : std::erf(xi * r) / r);
        }
        v_nuc_[static_cast<std::size_t>(k)] = vn;
    }
}

xt::xtensor<double, 2> Pcm::surface_matrices_()
{
    const int nt = static_cast<int>(pos_.size());
    S_ = xt::zeros<double>({static_cast<std::size_t>(nt), static_cast<std::size_t>(nt)});
    xt::xtensor<double, 2> D;
    const bool need_D = (model_ == SolventModel::IEFPCM);
    if (need_D)
        D = xt::zeros<double>({static_cast<std::size_t>(nt), static_cast<std::size_t>(nt)});
    const double two_over_sqrt_pi = 2.0 / std::sqrt(units::pi);
    for (int k = 0; k < nt; ++k)
    {
        const auto ku = static_cast<std::size_t>(k);
        const double self = xi_[ku] * std::sqrt(2.0 / units::pi);
        // The self-energy grows without bound while a point leaves the surface, so its charge goes to zero smoothly.
        S_(k, k) = self / exposed_[ku];
        if (need_D)
            D(k, k) = -self / (2.0 * R_sphere_[ku]);
        for (int l = 0; l < k; ++l)
        {
            const auto lu = static_cast<std::size_t>(l);
            const double dx = pos_[ku][0] - pos_[lu][0];
            const double dy = pos_[ku][1] - pos_[lu][1];
            const double dz = pos_[ku][2] - pos_[lu][2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double xi = xi_[ku] * xi_[lu] / std::hypot(xi_[ku], xi_[lu]);
            const double x = xi * r;
            // Points of two spheres can meet on the seam: near x = 0 use the series of both kernels.
            const bool close = x < 1e-3;
            const double s_kl = close ? two_over_sqrt_pi * xi * (1.0 - x * x / 3.0) : std::erf(x) / r;
            S_(k, l) = s_kl;
            if (need_D)
            {
                S_(l, k) = s_kl;
                // −(d/dr)[erf(ξr)/r]/r, to be multiplied by (r_i − r_j)·n_j.
                const double slope = close ? two_over_sqrt_pi * xi * xi * xi * (2.0 / 3.0 - 2.0 * x * x / 5.0)
                                           : (s_kl - two_over_sqrt_pi * xi * std::exp(-x * x)) / (r * r);
                D(k, l) = slope * (dx * nrm_[lu][0] + dy * nrm_[lu][1] + dz * nrm_[lu][2]);
                D(l, k) = -slope * (dx * nrm_[ku][0] + dy * nrm_[ku][1] + dz * nrm_[ku][2]);
            }
        }
    }

    return D;
}

void Pcm::set_iefpcm_kernel_(const xt::xtensor<double, 2>& D)
{
    const int nt = static_cast<int>(pos_.size());
    // DA[i,j] = D[i,j] * A[j] (column-scale by tessera areas).
    // K = S − f/(2π) DA S
    // R = −f (I − DA/(2π)) This is IEF-PCM.
    xt::xtensor<double, 2> DA = xt::zeros<double>({static_cast<std::size_t>(nt), static_cast<std::size_t>(nt)});
    for (int i = 0; i < nt; ++i)
    {
        for (int j = 0; j < nt; ++j)
            DA(i, j) = D(i, j) * area_[static_cast<std::size_t>(j)];
    }
    const auto DAS = xt::linalg::dot(DA, S_);
    const double fac = f_eps_ / (2.0 * units::pi);
    K_ = S_ - fac * DAS;
    R_ = xt::zeros<double>({static_cast<std::size_t>(nt), static_cast<std::size_t>(nt)});
    for (int i = 0; i < nt; ++i)
    {
        for (int j = 0; j < nt; ++j)
        {
            const double eye = (i == j) ? 1.0 : 0.0;
            R_(i, j) = -f_eps_ * (eye - DA(i, j) / (2.0 * units::pi));
        }
    }
}

void Pcm::prepare(const std::vector<native::Shell>& shells, const xt::xtensor<double, 2>& c2s)
{
    const auto n = c2s.size() == 0 ? shells.size() : c2s.shape(1);
    n_ao_ = static_cast<int>(n);
    V_unit_.assign(pos_.size() * n * n, 0.0);
    if (n == 0)
        return;

    const auto blocks = blocks_from_shells(shells);
    // Prepare molecular Gaussian products once for all surface points. The Coulomb
    // norm of a normalized probe is sqrt(ξ sqrt(2/π)). By Cauchy-Schwarz, limiting
    // the discarded product norm to ε / max_probe_norm costs at most ε per AO
    // potential. RysPair divides this budget among the primitive products.
    const double max_probe_norm = std::sqrt(std::ranges::max(xi_) * std::sqrt(2.0 / units::pi));
    std::vector<RysPair> pairs;
    pairs.reserve(blocks.size() * (blocks.size() + 1) / 2);
    for (std::size_t i = 0; i < blocks.size(); ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            pairs.emplace_back(blocks[i], blocks[j], 1.0 / max_probe_norm);
            if (pairs.back().products.empty())
                pairs.pop_back();
        }
    }
    const int nt = n_tesserae();
    // One contiguous column per surface charge for both BLAS contractions.
#pragma omp parallel
    { // NOLINT(openmp-exception-escape): only running out of memory throws here
        xt::xtensor<double, 2> cart;
        if (c2s.size() != 0)
            cart = xt::zeros<double>({shells.size(), shells.size()});
        double buf[kMaxNCart * kMaxNCart];
#pragma omp for schedule(static)
        for (int k = 0; k < nt; ++k)
        { // NOLINT(openmp-exception-escape): only running out of memory throws here
            const auto ku = static_cast<std::size_t>(k);
            double* column = V_unit_.data() + ku * n * n;
            double* V = c2s.size() == 0 ? column : cart.data();
            // The square of this normalized s primitive is the unit SWIG charge
            // (ξ²/π)^(3/2) exp(−ξ²|r−s|²). Thus (AB|ss) is its AO potential.
            const double alpha = 0.5 * xi_[ku] * xi_[ku];
            const double norm = native::phys_norm(alpha);
            const auto& point = pos_[ku];
            const native::ShellBlock probe{1, &alpha, &norm, {point[0], point[1], point[2]}, 0, 1, 0};
            const RysPair charge(probe, probe, 0.0);
            for (const auto& pair : pairs)
            {
                const auto& A = pair.a;
                const auto& B = pair.b;
                if (A.l == 0 && B.l == 0)
                {
                    // The general ssss kernel recomputes the bra. For a unit
                    // Gaussian of exponent q, an s product of exponent p gives
                    // (2π/p) sqrt(t) F₀(pt |P-s|²), t = q/(p+q).
                    const double q = 2.0 * alpha;
                    double v = 0.0;
                    for (const auto& product : pair.products)
                    {
                        const double p = product.exponent;
                        const double t = q / (p + q);
                        const double dx = product.center[0] - point[0];
                        const double dy = product.center[1] - point[1];
                        const double dz = product.center[2] - point[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        v += product.coefficient / p * std::sqrt(t) * ATV::boys_f0(p * t * r2);
                    }
                    buf[0] = 2.0 * units::pi * v;
                }
                else
                {
                    std::fill_n(buf, A.n_cart * B.n_cart, 0.0);
                    pair.accumulate(charge, buf, 0.0);
                }
                for (int ia = 0; ia < A.n_cart; ++ia)
                {
                    for (int ib = 0; ib < B.n_cart; ++ib)
                    {
                        const double v = buf[static_cast<std::size_t>(ia * B.n_cart + ib)];
                        const int row = A.ao_start + ia;
                        const int col = B.ao_start + ib;
                        V[row * shells.size() + col] = -v;
                        if (A.ao_start != B.ao_start)
                            V[col * shells.size() + row] = -v;
                    }
                }
            }
            if (c2s.size() != 0)
            {
                const auto transformed = xt::linalg::dot(xt::transpose(c2s), xt::linalg::dot(cart, c2s));
                std::copy_n(transformed.data(), n * n, column);
            }
        }
    }
}

std::shared_ptr<const FrozenPolarization> Pcm::freeze(const xt::xtensor<double, 2>& density, double eps_optical) const
{
    if (model_ != SolventModel::CPCM || x_ != 0 || frozen_)
        throw std::invalid_argument("Pcm: freeze requires equilibrium C-PCM");
    if (!(eps_optical >= 1 && eps_optical <= eps_))
        throw std::invalid_argument("Pcm: require 1 <= eps_optical <= static eps");

    // Re-evaluate V0 after the last density step. The difference of the two
    // response operators needs just one S inverse application, even at ε = 1.
    const auto v = potential_(density);
    auto slow = conductor_charges_(v, 1.0 / eps_ - 1.0 / eps_optical);
    const double work = -0.5 * xt::sum(v * slow)();
    return std::make_shared<const FrozenPolarization>(atoms_, pos_, eps_, eps_optical, radii_scale_, lebedev_n_,
                                                      std::move(slow), factor_, work);
}

xt::xtensor<double, 1> Pcm::conductor_charges_(const xt::xtensor<double, 1>& v, double scale) const
{
    xt::xtensor<double, 1> q = scale * v;
    const int n = n_tesserae();
    constexpr int one = 1;
    int info = 0;
    dpotrs_("U", &n, &one, factor_->data(), &n, q.data(), &n, &info);
    if (info != 0)
        throw std::runtime_error("Pcm: cavity solve failed, info=" + std::to_string(info));
    return q;
}

Pcm::Result Pcm::solve_and_contract_(const xt::xtensor<double, 1>& v) const
{
    const int nt = static_cast<int>(pos_.size());

    xt::xtensor<double, 1> q_sym;
    if (model_ == SolventModel::IEFPCM)
    {
        // K q = R V; symmetrise for real free energy.
        const auto b = xt::linalg::dot(R_, v);
        auto K_work = K_; // dgesv overwrites A
        const auto q = xt::linalg::solve(K_work, b);
        auto KT = xt::transpose(K_);
        const auto vK = xt::linalg::solve(KT, v);
        const auto qt = xt::linalg::dot(xt::transpose(R_), vK);
        q_sym = 0.5 * (q + qt);
    }
    else
    {
        q_sym = conductor_charges_(v, -f_eps_);
    }

    last_q_.resize(static_cast<std::size_t>(nt));
    // The slow field couples with full weight. Only the induced fast
    // response has the half factor. The derivative uses both charges once.
    double dg = frozen_ ? frozen_->work : 0.0;
    for (int k = 0; k < nt; ++k)
    {
        const double slow = frozen_ ? frozen_->charges(k) : 0.0;
        dg += (0.5 * q_sym(k) + slow) * v(k);
        q_sym(k) += slow;
        last_q_[static_cast<std::size_t>(k)] = q_sym(k);
    }

    Result out;
    out.delta_g_el = dg;
    if (n_ao_ > 0 && !V_unit_.empty())
    {
        out.V_pcm = xt::zeros<double>({static_cast<std::size_t>(n_ao_), static_cast<std::size_t>(n_ao_)});
        const int rows = n_ao_ * n_ao_;
        constexpr int inc = 1;
        constexpr double one = 1;
        constexpr double zero = 0;
        dgemv_("N", &rows, &nt, &one, V_unit_.data(), &rows, q_sym.data(), &inc, &zero, out.V_pcm.data(), &inc);
    }
    else
    {
        out.V_pcm = xt::zeros<double>({0, 0});
    }
    return out;
}

Pcm::Result Pcm::update_nuclear_only() const { return solve_and_contract_(v_nuc_); }

Pcm::Result Pcm::update(const xt::xtensor<double, 2>& P_total) const
{
    return solve_and_contract_(potential_(P_total));
}

xt::xtensor<double, 1> Pcm::potential_(const xt::xtensor<double, 2>& P_total) const
{
    const int nt = static_cast<int>(pos_.size());
    auto V = v_nuc_;
    if (n_ao_ > 0 && !V_unit_.empty())
    {
        if (static_cast<int>(P_total.shape(0)) != n_ao_ || static_cast<int>(P_total.shape(1)) != n_ao_)
        {
            throw std::invalid_argument("Pcm::update: P_total shape does not match prepared AO "
                                        "dimension n_ao=" +
                                        std::to_string(n_ao_));
        }
        // V_unit contains the electron sign: V = v_nuc + V_unitᵀ P.
        const int rows = n_ao_ * n_ao_;
        constexpr int inc = 1;
        constexpr double one = 1;
        dgemv_("T", &rows, &nt, &one, V_unit_.data(), &rows, P_total.data(), &inc, &one, V.data(), &inc);
    }
    return V;
}

} // namespace ATV::cpu::scf::internal
