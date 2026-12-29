#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#include "atomiverse/cpu/electrodes/internal/joint_radial.h"
#include <complex>
#include <limits>
#include <numbers>

namespace ATV::cpu::md
{
namespace
{
constexpr int width = 64;
constexpr std::array<int, 6> row{0, 1, 2, 0, 0, 1};
constexpr std::array<int, 6> col{0, 1, 2, 1, 2, 2};
double dot(const std::array<double, 3>& x, const std::array<double, 3>& y)
{
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}
} // namespace
DipoleElectrodeJoint::DipoleElectrodeJoint(double eta, std::vector<double> alpha, double beta, double cutoff,
                                           double accuracy)
    : DipoleElectrodeJoint(eta, std::move(alpha))
{
    longrange::internal::validate_split(beta, cutoff, accuracy);
    waves_.emplace(beta, accuracy);
    beta_ = beta;
    cutoff_ = cutoff;
}
void DipoleElectrodeJoint::prepare_periodic_(const BuildContext& ctx, longrange::EwaldSum& waves)
{
    auto& frame = ctx.frame;
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("joint Ewald runs on a single process");
    for (size_t i = 0; i < groups_.size(); ++i)
    {
        if (alpha_of_(groups_[i].type) != 0)
            throw std::invalid_argument("joint Ewald requires nonpolarizable electrodes");
        for (size_t j = 0; j < i; ++j)
        {
            if (groups_[i].type == groups_[j].type)
                throw std::invalid_argument("duplicate electrode type");
        }
    }
    for (int a = 0; a < 3; ++a)
    {
        cell_[a] = frame.box.length(a);
        if (!frame.box.is_orthorhombic() || !frame.box.periodic()[a] || !(cell_[a] > 0) ||
            cutoff_ / cell_[a] >= std::numeric_limits<int>::max() - 1)
        {
            throw std::invalid_argument("joint Ewald requires a fully periodic orthorhombic cell with "
                                        "representable image ranges");
        }
    }
    waves.rebuild(frame.box.inv_cell());
    int n = frame.nlocal();
    qi_.resize(n);
    mi_.resize(n);
    const auto type = frame.span(kAtom_type);
    dimension_ = n_electrode() + 1;
    for (int i = 0; i < n; ++i)
    {
        if (alpha_of_(type[i]) > 0)
            dimension_ += 3;
    }
    size_t d = dimension_;
    A_.resize(d * d);
    A_work_.resize(d * d);
    state_.resize(d);
    b_.resize(d);
    batch_.resize(std::max(width * d, static_cast<size_t>(2) * n));
    // Reuse unit phases across the solve, bounding extra storage even for
    // many fixed charges. Recompute modes beyond the 8 MiB workspace.
    constexpr size_t capacity = (8 << 20) / sizeof(std::complex<double>);
    phases_.resize(n != 0 ? n * std::min(waves.size(), capacity / n) : 0);
}

double& DipoleElectrodeJoint::curvature_(int i, int j)
{
    return A_[std::max(i, j) + static_cast<size_t>(dimension_) * std::min(i, j)];
}

DipoleElectrodeJoint::Vec DipoleElectrodeJoint::moment_(int i) const
{
    const double* mu = last_mu_.data() + 3 * static_cast<std::ptrdiff_t>(i);
    return {mu[0], mu[1], mu[2]};
}

void DipoleElectrodeJoint::periodic_(const LaunchContext& ctx, const longrange::EwaldSum& waves)
{
    auto& f = ctx.frame;
    last_joint_converged_ = false;
    if (qi_.size() != static_cast<size_t>(f.nlocal()) || !f.box.is_orthorhombic() ||
        f.box.periodic() != std::array{true, true, true} ||
        cell_ != Vec{f.box.length(0), f.box.length(1), f.box.length(2)})
        throw std::invalid_argument("joint Ewald requires fixed cell and membership");
    sites_.refresh(ctx, elec_atoms_, "joint Ewald");
    const Spans s{.x = f.span(kAtom_x),
                  .y = f.span(kAtom_y),
                  .z = f.span(kAtom_z),
                  .charge = f.span(kAtom_charge),
                  .type = f.span(kAtom_type),
                  .n = f.nlocal(),
                  .box = &f.box};
    index_unknowns_(s);
    std::ranges::fill(A_, 0.);
    for (int i = 0; i < s.n; ++i)
    {
        if (mi_[i] < 0)
            continue;
        for (int a = 0; a < 3; ++a)
            curvature_(mi_[i] + a, mi_[i] + a) += 1 / alpha_of_(s.type[i]);
    }
    const double scale = 8 * std::numbers::pi / f.box.volume();
    real_curvature_(s);
    wave_curvature_(s, waves, scale);
    solve_periodic_();
    PairTotals totals;
    totals.energy = stationary_energy_();
    write_charges_(s);
    ChargePacker::forward(ctx);
    if (!dipoles_match_(f))
        reset_dipoles_(f);
    for (int i = 0; i < s.n; ++i)
    {
        for (int a = 0; a < 3; ++a)
            last_mu_[3 * static_cast<size_t>(i) + a] = mi_[i] < 0 ? 0 : state_[mi_[i] + a];
    }
    real_forces_(ctx, s, totals);
    wave_forces_(ctx, s, waves, scale, totals);
    totals.flush_to(ctx);
    last_joint_iters_ = 1;
    last_joint_converged_ = true;
}

// Unknowns are the m electrode charges, then three components per dipole. The
// last, fixed coordinate collects the permanent charges.
void DipoleElectrodeJoint::index_unknowns_(const Spans& s)
{
    const int m = n_electrode();
    const int fixed = dimension_ - 1;
    std::ranges::fill(qi_, fixed);
    for (int a = 0; a < m; ++a)
    {
        const int i = elec_atoms_[a];
        if (s.type[i] != groups_[elec_group_[a]].type)
            throw std::invalid_argument("changed electrode membership");
        qi_[i] = a;
    }
    permanent_ = 0;
    int next = m;
    for (int i = 0; i < s.n; ++i)
    {
        if (qi_[i] == fixed)
        {
            for (const auto& g : groups_)
            {
                if (s.type[i] == g.type)
                    throw std::invalid_argument("changed electrode membership");
            }
            permanent_ += s.charge[i];
        }
        if (!std::isfinite(s.x[i] + s.y[i] + s.z[i] + permanent_))
            throw std::invalid_argument("nonfinite joint Ewald input");
        mi_[i] = -1;
        if (alpha_of_(s.type[i]) > 0)
        {
            mi_[i] = next;
            next += 3;
        }
    }
    if (next != fixed)
        throw std::invalid_argument("changed polarizable count");
}

// Calls visit(i, j, t, weight, radial) for every image t = r_i - r_j inside the
// cutoff, each unordered pair once and a site with its own images at weight 1/2.
template <class Visit>
void DipoleElectrodeJoint::for_each_real_pair_(const Spans& s, Visit&& visit) const
{
    const int fixed = dimension_ - 1;
    for (int i = 0; i < s.n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const int e = static_cast<int>(qi_[i] != fixed) + static_cast<int>(qi_[j] != fixed);
            const double gamma = e != 0 ? eta_ / std::sqrt(static_cast<double>(e)) : 0;
            const double damp = mi_[i] >= 0 && mi_[j] >= 0
                                    ? std::pow(thole_a_, 3) / std::sqrt(alpha_of_(s.type[i]) * alpha_of_(s.type[j]))
                                    : 0;
            const Vec p = s.position(j);
            Vec r = s.position(i);
            std::array<int, 3> limit{};
            for (int a = 0; a < 3; ++a)
            {
                r[a] = std::remainder(r[a] - p[a], cell_[a]);
                limit[a] = static_cast<int>((cutoff_ + std::abs(r[a])) / cell_[a]);
            }
            for (int u = -limit[0]; u <= limit[0]; ++u)
            {
                for (int v = -limit[1]; v <= limit[1]; ++v)
                {
                    for (int w = -limit[2]; w <= limit[2]; ++w)
                    {
                        const Vec t{r[0] + u * cell_[0], r[1] + v * cell_[1], r[2] + w * cell_[2]};
                        const double rr = dot(t, t);
                        if (rr > cutoff_ * cutoff_)
                            continue;
                        if (rr == 0 && i != j)
                            throw std::invalid_argument("coincident joint Ewald sites");
                        visit(i, j, t, i == j ? .5 : 1.,
                              electrodes::internal::JointRadial(std::sqrt(rr), beta_, gamma, damp));
                    }
                }
            }
        }
    }
}

// Each unordered pair contributes its block and transpose, including coincident
// matrix indices.
void DipoleElectrodeJoint::real_curvature_(const Spans& s)
{
    const int fixed = dimension_ - 1;
    const auto coefficient = [&](int i) { return qi_[i] == fixed ? static_cast<double>(s.charge[i]) : 1.; };
    for_each_real_pair_(s, [&](int i, int j, const Vec& t, double weight, const electrodes::internal::JointRadial& k) {
        const auto add = [&](int a, int b, double value) { curvature_(a, b) += weight * (a == b ? 2 : 1) * value; };
        add(qi_[i], qi_[j], coefficient(i) * coefficient(j) * k.value);
        for (int a = 0; a < 3; ++a)
        {
            if (mi_[i] >= 0)
                add(mi_[i] + a, qi_[j], coefficient(j) * k.gradient * t[a]);
            if (mi_[j] >= 0)
                add(mi_[j] + a, qi_[i], -coefficient(i) * k.gradient * t[a]);
            if (mi_[i] < 0 || mi_[j] < 0)
                continue;
            for (int b = 0; b < 3; ++b)
                add(mi_[i] + a, mi_[j] + b, -((a == b ? k.gradient : 0) + k.hessian * t[a] * t[b]));
        }
    });
}

void DipoleElectrodeJoint::real_forces_(const LaunchContext& ctx, const Spans& s, PairTotals& totals) const
{
    AccReal* fx = ctx.frame.span(kAtom_fx);
    AccReal* fy = ctx.frame.span(kAtom_fy);
    AccReal* fz = ctx.frame.span(kAtom_fz);
    const auto* charge = s.charge;
    for_each_real_pair_(s, [&](int i, int j, const Vec& t, double weight, const electrodes::internal::JointRadial& k) {
        const Vec l = moment_(i);
        const Vec h = moment_(j);
        const double lt = dot(l, t);
        const double ht = dot(h, t);
        const double radial = charge[i] * charge[j] * k.charge_gradient +
                              k.hessian * (charge[j] * lt - charge[i] * ht - dot(l, h)) - k.third * lt * ht;
        Vec force{};
        for (int a = 0; a < 3; ++a)
        {
            force[a] = -qqrd2e_ * weight *
                       (radial * t[a] + k.gradient * (charge[j] * l[a] - charge[i] * h[a]) -
                        k.hessian * (lt * h[a] + ht * l[a]));
        }
        for (int a = 0; a < 6; ++a)
            totals.virial.v[a] += force[row[a]] * t[col[a]];
        if (i == j || !ctx.forces_requested)
            return;
        fx[i] += force[0];
        fy[i] += force[1];
        fz[i] += force[2];
        fx[j] -= force[0];
        fy[j] -= force[1];
        fz[j] -= force[2];
    });
}

// S(k) is linear in the unknowns. Accumulate its real and imaginary outer
// products in panels. The uniform background cancels by neutrality.
void DipoleElectrodeJoint::wave_curvature_(const Spans& s, const longrange::EwaldSum& waves, double scale)
{
    const int d = dimension_;
    const int fixed = d - 1;
    const auto n = static_cast<size_t>(s.n);
    int used = 0;
    for (size_t l = 0; l < waves.size(); ++l)
    {
        const Vec k{waves.kx()[l], waves.ky()[l], waves.kz()[l]};
        const double weight = std::sqrt(scale * waves.kw()[l]);
        double* re = batch_.data() + static_cast<size_t>(used) * d;
        double* im = re + d;
        re[fixed] = im[fixed] = 0;
        for (int i = 0; i < s.n; ++i)
        {
            auto phase = std::polar(1., dot(k, s.position(i)));
            if (l * n + i < phases_.size())
                phases_[l * n + i] = phase;
            phase *= weight;
            if (qi_[i] != fixed)
            {
                re[qi_[i]] = phase.real();
                im[qi_[i]] = phase.imag();
            }
            else
            {
                re[fixed] += s.charge[i] * phase.real();
                im[fixed] += s.charge[i] * phase.imag();
            }
            if (mi_[i] < 0)
                continue;
            for (int a = 0; a < 3; ++a)
            {
                re[mi_[i] + a] = -k[a] * phase.imag();
                im[mi_[i] + a] = k[a] * phase.real();
            }
        }
        used += 2;
        if (used == width || l + 1 == waves.size())
        {
            const double one = 1;
            dsyrk_("L", "N", &d, &used, &one, batch_.data(), &d, &one, A_.data(), &d);
            used = 0;
        }
    }
}

// Neutrality eliminates Q0 = -permanent - (Q1 + ... + Q(m-1)).
void DipoleElectrodeJoint::solve_periodic_()
{
    const int m = n_electrode();
    const int fixed = dimension_ - 1;
    const int size = fixed - 1;
    int info = 0;
    const int one = 1;
    for (int i = 1; i < fixed; ++i)
    {
        double rhs = -curvature_(i, fixed) + permanent_ * curvature_(i, 0);
        if (i < m)
        {
            rhs += (psi_vec_[i] - psi_vec_[0]) / qqrd2e_ + curvature_(0, fixed) - permanent_ * curvature_(0, 0);
        }
        state_[i] = rhs;
        for (int j = 1; j <= i; ++j)
        {
            A_work_[i - 1 + static_cast<size_t>(size) * (j - 1)] = curvature_(i, j) - (i < m ? curvature_(0, j) : 0) -
                                                                   (j < m ? curvature_(i, 0) : 0) +
                                                                   (i < m && j < m ? curvature_(0, 0) : 0);
        }
    }
    if (size != 0)
    {
        dpotrf_("L", &size, A_work_.data(), &size, &info);
        if (info != 0)
            throw std::invalid_argument("joint Ewald nonpositive curvature");
        dpotrs_("L", &size, &one, A_work_.data(), &size, state_.data() + 1, &size, &info);
        if (info != 0)
            throw std::runtime_error("joint Ewald solve failed");
    }
    state_[fixed] = 1;
    state_[0] = -permanent_;
    for (int a = 1; a < m; ++a)
        state_[0] -= state_[a];
}

double DipoleElectrodeJoint::stationary_energy_()
{
    const int m = n_electrode();
    const int fixed = dimension_ - 1;
    double energy = 0;
    std::ranges::fill(total_Q_, 0.0);
    work_ = charge_residual_ = dipole_residual_ = 0;
    for (int i = 0; i < dimension_; ++i)
    {
        double g = 0;
        for (int j = 0; j < dimension_; ++j)
            g += curvature_(i, j) * state_[j];
        g *= qqrd2e_;
        if (!std::isfinite(g))
            throw std::runtime_error("nonfinite joint solution");
        energy += .5 * g * state_[i];
        if (i < m)
        {
            Q_[i] = state_[i];
            total_Q_[elec_group_[i]] += Q_[i];
            work_ -= psi_vec_[i] * Q_[i];
            b_[i] = g - psi_vec_[i];
            charge_residual_ = std::max(charge_residual_, std::abs(b_[i] - b_[0]));
        }
        else if (i < fixed)
        {
            dipole_residual_ = std::max(dipole_residual_, std::abs(g));
        }
    }
    if (neutrality_residual() > 1e-12 || std::max(charge_residual_, dipole_residual_) > tol_)
        throw std::runtime_error("joint Ewald stationarity check failed");
    return energy + work_;
}

// Under strain phases stay fixed, but k and the dipole projections move.
void DipoleElectrodeJoint::wave_forces_(const LaunchContext& ctx, const Spans& s, const longrange::EwaldSum& waves,
                                        double scale, PairTotals& totals)
{
    using Complex = std::complex<double>;
    AccReal* fx = ctx.frame.span(kAtom_fx);
    AccReal* fy = ctx.frame.span(kAtom_fy);
    AccReal* fz = ctx.frame.span(kAtom_fz);
    const auto n = static_cast<size_t>(s.n);
    for (size_t l = 0; l < waves.size(); ++l)
    {
        const Vec k{waves.kx()[l], waves.ky()[l], waves.kz()[l]};
        const double w = qqrd2e_ * scale * waves.kw()[l];
        Complex sum{};
        std::array<Complex, 3> dip{};
        for (int i = 0; i < s.n; ++i)
        {
            const auto phase = l * n + i < phases_.size() ? phases_[l * n + i] : std::polar(1., dot(k, s.position(i)));
            const Vec mu = moment_(i);
            const auto term = phase * Complex(s.charge[i], dot(k, mu));
            batch_[2 * static_cast<size_t>(i)] = term.real();
            batch_[2 * static_cast<size_t>(i) + 1] = term.imag();
            sum += term;
            for (int a = 0; a < 3; ++a)
                dip[a] += phase * mu[a];
        }
        for (int i = 0; ctx.forces_requested && i < s.n; ++i)
        {
            const double amp = w * (batch_[2 * static_cast<size_t>(i) + 1] * sum.real() -
                                    batch_[2 * static_cast<size_t>(i)] * sum.imag());
            fx[i] += amp * k[0];
            fy[i] += amp * k[1];
            fz[i] += amp * k[2];
        }
        for (int a = 0; a < 6; ++a)
        {
            const int b = row[a];
            const int c = col[a];
            totals.virial.v[a] +=
                w * (.5 * std::norm(sum) * (static_cast<double>(b == c) + waves.kvterm()[l] * k[b] * k[c]) -
                     k[b] * std::imag(dip[c] * std::conj(sum)));
        }
    }
}
} // namespace ATV::cpu::md
