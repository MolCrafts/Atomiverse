#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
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
                                           double accuracy, Boundary boundary)
    : DipoleElectrodeJoint(eta, std::move(alpha))
{
    longrange::internal::validate_split(beta, cutoff, accuracy);
    if (boundary == Boundary::conducting)
    {
        waves_.emplace<longrange::EwaldSum>(beta, accuracy);
    }
    else if (boundary == Boundary::slab)
    {
        waves_.emplace<Slab>(accuracy);
    }
    else
    {
        throw std::invalid_argument("unknown joint Ewald boundary");
    }
    beta_ = beta;
    cutoff_ = cutoff;
}
void DipoleElectrodeJoint::prepare_periodic_(const BuildContext& ctx)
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
    periodic_axes_ = frame.box.periodic();
    for (int a = 0; a < 3; ++a)
    {
        cell_[a] = frame.box.length(a);
        if (!frame.box.is_orthorhombic() || (!periodic_axes_[a] && (a != 2 || boundary() != Boundary::slab)) ||
            !(cell_[a] > 0 && std::isfinite(cell_[a])) || cutoff_ / cell_[a] >= std::numeric_limits<int>::max() - 1)
        {
            throw std::invalid_argument("joint Ewald requires an orthorhombic cell periodic in xy (also z for 3D) with "
                                        "representable image ranges");
        }
    }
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
    // After the curvature panels, reuse the workspace for complex site terms
    // and, in a slab, three rows of reciprocal forces.
    const size_t wave_rows = boundary() == Boundary::slab ? 5 : 2;
    batch_.resize(std::max(width * d, wave_rows * n));
    // Reuse unit phases across the solve, bounding extra storage even for
    // many fixed charges. Recompute modes beyond the 8 MiB workspace.
    constexpr size_t capacity = (8 << 20) / sizeof(std::complex<double>);
    if (auto* waves = std::get_if<longrange::EwaldSum>(&waves_))
    {
        waves->rebuild(frame.box.inv_cell());
        phases_.resize(n * std::min(waves->size(), capacity / n));
    }
    else
    {
        prepare_slab_(frame, std::get<Slab>(waves_));
    }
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

void DipoleElectrodeJoint::periodic_(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    last_joint_converged_ = false;
    if (qi_.size() != static_cast<size_t>(f.nlocal()) || !f.box.is_orthorhombic() ||
        f.box.periodic() != periodic_axes_ || cell_ != Vec{f.box.length(0), f.box.length(1), f.box.length(2)})
        throw std::invalid_argument("joint Ewald requires fixed cell and membership");
    sites_.refresh(ctx, elec_atoms_, "joint Ewald");
    Spans s{.x = f.span(kAtom_x),
            .y = f.span(kAtom_y),
            .z = f.span(kAtom_z),
            .charge = f.span(kAtom_charge),
            .type = f.span(kAtom_type),
            .n = f.nlocal(),
            .box = &f.box};
    index_unknowns_(s);
    if (auto* slab = std::get_if<Slab>(&waves_))
        refresh_slab_(ctx, *slab, s);
    std::ranges::fill(A_, 0.);
    for (int i = 0; i < s.n; ++i)
    {
        if (mi_[i] < 0)
            continue;
        for (int a = 0; a < 3; ++a)
            curvature_(mi_[i] + a, mi_[i] + a) += 1 / alpha_of_(s.type[i]);
    }
    real_curvature_(s);
    wave_curvature_(s);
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
    const ForceRows rows{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
    const auto* forces = ctx.forces_requested ? &rows : nullptr;
    real_forces_(forces, s, totals);
    if (s.height && ctx.stress_requested)
    {
        // Heights do not depend on the wave. Take their moments once, using
        // only reciprocal forces, even when the frame already holds forces.
        const auto n = static_cast<size_t>(s.n);
        double* fx = batch_.data() + 2 * n;
        const ForceRows wave{fx, fx + n, fx + 2 * n};
        std::fill_n(fx, 3 * n, 0.);
        wave_forces_(&wave, s, totals);
        auto& virial = totals.virial.v;
        for (int i = 0; i < s.n; ++i)
        {
            const double dz = s.height[i] - s.height[0];
            virial[2] += dz * wave.fz[i];
            virial[4] += dz * wave.fx[i];
            virial[5] += dz * wave.fy[i];
            if (forces)
            {
                forces->fx[i] += wave.fx[i];
                forces->fy[i] += wave.fy[i];
                forces->fz[i] += wave.fz[i];
            }
        }
    }
    else
    {
        wave_forces_(forces, s, totals);
    }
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

template <class Visit>
void DipoleElectrodeJoint::for_each_bulk_image_(Vec r, bool self, Visit&& visit) const
{
    std::array<int, 3> limit{};
    for (int a = 0; a < 3; ++a)
    {
        r[a] = std::remainder(r[a], cell_[a]);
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
                if (rr == 0 && !self)
                    throw std::invalid_argument("coincident joint Ewald sites");
                visit(t, std::sqrt(rr));
            }
        }
    }
}

// Calls visit(i, j, t, weight, radial) for every image t = r_i - r_j inside the
// cutoff, each unordered pair once and a site with its own images at weight 1/2.
template <class Visit>
void DipoleElectrodeJoint::for_each_real_pair_(const Spans& s, Visit&& visit) const
{
    const int fixed = dimension_ - 1;
    const auto radial = [&](int i, int j, double r) {
        const int e = static_cast<int>(qi_[i] != fixed) + static_cast<int>(qi_[j] != fixed);
        const double gamma = e != 0 ? eta_ / std::sqrt(static_cast<double>(e)) : 0;
        const double damp = mi_[i] >= 0 && mi_[j] >= 0
                                ? std::pow(thole_a_, 3) / std::sqrt(alpha_of_(s.type[i]) * alpha_of_(s.type[j]))
                                : 0;
        return electrodes::internal::JointRadial(r, beta_, gamma, damp);
    };
    if (s.list)
    {
        // The half list already folds opposite self images together.
        for (int i = 0; i < s.n; ++i)
            visit(i, i, Vec{}, .5, radial(i, i, 0));
        s.list->for_each_pair([&](int i, int image) {
            const int j = s.owner ? s.owner[image] : image;
            if (j < 0 || j >= s.n)
                throw std::runtime_error("invalid joint slab image owner");
            const Vec t{s.x[i] - s.x[image], s.y[i] - s.y[image], s.z[i] - s.z[image]};
            if (std::abs(t[2] - (s.height[i] - s.height[j])) > .5 * cell_[2])
                return;
            const double rr = dot(t, t);
            if (rr == 0)
                throw std::invalid_argument("coincident joint slab sites");
            if (rr <= cutoff_ * cutoff_)
                visit(i, j, t, 1., radial(i, j, std::sqrt(rr)));
        });
        return;
    }
    for (int i = 0; i < s.n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            Vec r = s.position(i);
            const Vec p = s.position(j);
            for (int a = 0; a < 3; ++a)
                r[a] -= p[a];
            for_each_bulk_image_(r, i == j, [&](const Vec& t, double distance) {
                visit(i, j, t, i == j ? .5 : 1., radial(i, j, distance));
            });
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

void DipoleElectrodeJoint::real_forces_(const ForceRows* forces, const Spans& s, PairTotals& totals) const
{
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
        if (i == j || !forces)
            return;
        forces->fx[i] += force[0];
        forces->fy[i] += force[1];
        forces->fz[i] += force[2];
        forces->fx[j] -= force[0];
        forces->fy[j] -= force[1];
        forces->fz[j] -= force[2];
    });
}

// Each visit supplies twice the energy weight in Coulomb units, its strain
// factor, and the phase at each site. In the slab, positive t folds (-G,-t)
// into (G,t). Only the charge part at G=0 needs the subtracted real phase.
template <class Visit>
void DipoleElectrodeJoint::for_each_wave_(const Spans& s, bool reuse, Visit&& visit)
{
    const auto n = static_cast<size_t>(s.n);
    if (const auto* slab = std::get_if<Slab>(&waves_))
    {
        if (!slab->grid)
            throw std::logic_error("joint slab grid must be prepared before the wave sum");
        const auto& grid = *slab->grid;
        for (size_t m = 0; m < grid.modes.size(); ++m)
        {
            const auto& g = grid.modes[m];
            const auto* planar = slab->planar.data() + m * n;
            for (size_t j = 0; j < grid.nodes.size(); ++j)
            {
                const auto [t, weight] = grid.nodes[j];
                const double inv = 1 / (g.square + t * t);
                const auto* normal = slab->normal.data() + j * n;
                const double* zero = g.square == 0 ? slab->zero_real.data() + j * n : nullptr;
                visit(Vec{g.x, g.y, t}, 2 * weight * g.gaussian * inv,
                      -longrange::PlanarMode::strain_factor(inv, grid.beta), zero,
                      [=](int i) { return planar[i] * normal[i]; });
            }
        }
        return;
    }

    const auto& waves = std::get<longrange::EwaldSum>(waves_);
    const double scale = 8 * std::numbers::pi / s.box->volume();
    for (size_t l = 0; l < waves.size(); ++l)
    {
        const Vec k{waves.kx()[l], waves.ky()[l], waves.kz()[l]};
        visit(k, scale * waves.kw()[l], waves.kvterm()[l], nullptr, [&](int i) {
            const auto index = l * n + i;
            if (reuse && index < phases_.size())
                return phases_[index];
            const auto phase = std::polar(1., dot(k, s.position(i)));
            if (index < phases_.size())
                phases_[index] = phase;
            return phase;
        });
    }
}

// S(k) is linear in the unknowns. Accumulate its real and imaginary outer
// products in panels. The uniform background cancels by neutrality.
void DipoleElectrodeJoint::wave_curvature_(const Spans& s)
{
    const int d = dimension_;
    const int fixed = d - 1;
    int used = 0;
    const auto flush = [&] {
        const double one = 1;
        dsyrk_("L", "N", &d, &used, &one, batch_.data(), &d, &one, A_.data(), &d);
        used = 0;
    };
    for_each_wave_(s, false, [&](const Vec& k, double scale, double, const double* zero, auto phase_at) {
        const double weight = std::sqrt(scale);
        double* re = batch_.data() + static_cast<size_t>(used) * d;
        double* im = re + d;
        re[fixed] = im[fixed] = 0;
        for (int i = 0; i < s.n; ++i)
        {
            const auto phase = phase_at(i) * weight;
            const double real = zero ? weight * zero[i] : phase.real();
            if (qi_[i] != fixed)
            {
                re[qi_[i]] = real;
                im[qi_[i]] = phase.imag();
            }
            else
            {
                re[fixed] += s.charge[i] * real;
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
        if (used == width)
            flush();
    });
    if (used)
        flush();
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

// Planar strain holds the phases fixed and changes the dipole projections.
// Open-z strains instead move the sites at fixed normal frequency.
void DipoleElectrodeJoint::wave_forces_(const ForceRows* forces, const Spans& s, PairTotals& totals)
{
    auto& virial = totals.virial.v;
    for_each_wave_(s, true, [&](const Vec& k, double scale, double strain, const double* zero, auto phase_at) {
        const double w = qqrd2e_ * scale;
        Phase sum{};
        std::array<Phase, 3> dip{};
        for (int i = 0; i < s.n; ++i)
        {
            const auto phase = phase_at(i);
            const double q = s.charge[i];
            double projection = 0;
            Phase term;
            if (mi_[i] < 0)
            {
                // With no dipole, the factor q + i k·μ is real and its strain derivative vanishes.
                term = phase * q;
            }
            else
            {
                const Vec mu = moment_(i);
                projection = dot(k, mu);
                term = phase * Phase(q, projection);
                for (int a = 0; a < 3; ++a)
                    dip[a] += phase * mu[a];
            }
            batch_[2 * static_cast<size_t>(i)] = term.real();
            batch_[2 * static_cast<size_t>(i) + 1] = term.imag();
            sum += zero ? Phase(q * zero[i] - projection * phase.imag(), term.imag()) : term;
        }
        if (forces)
        {
            for (int i = 0; i < s.n; ++i)
            {
                const double amp = w * (batch_[2 * static_cast<size_t>(i) + 1] * sum.real() -
                                        batch_[2 * static_cast<size_t>(i)] * sum.imag());
                forces->fx[i] += amp * k[0];
                forces->fy[i] += amp * k[1];
                forces->fz[i] += amp * k[2];
            }
        }
        for (int a = 0; a < 6; ++a)
        {
            const int b = row[a];
            const int c = col[a];
            if (s.height && c == 2)
                continue;
            virial[a] += w * (.5 * std::norm(sum) * (static_cast<double>(b == c) + strain * k[b] * k[c]) -
                              k[b] * std::imag(dip[c] * std::conj(sum)));
        }
    });
}
} // namespace ATV::cpu::md
