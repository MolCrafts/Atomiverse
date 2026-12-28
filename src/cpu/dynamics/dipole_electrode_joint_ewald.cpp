#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#include "atomiverse/cpu/electrodes/internal/joint_radial.h"
#include <complex>
#include <limits>
#include <numbers>

extern "C" void dpotrf_(const char*, const int*, double*, const int*, int*);
extern "C" void dpotrs_(const char*, const int*, const int*, const double*,
                        const int*, double*, const int*, int*);

extern "C" void dsyrk_(const char*, const char*, const int*, const int*,
                       const double*, const double*, const int*, const double*,
                       double*, const int*);
namespace ATV::cpu::md {
namespace {
constexpr int width = 64;
using Vec = std::array<double, 3>;
constexpr int row[] = {0, 1, 2, 0, 0, 1}, col[] = {0, 1, 2, 1, 2, 2};
double dot(const Vec& x, const Vec& y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}
} // namespace
DipoleElectrodeJoint::DipoleElectrodeJoint(double eta,
                                           std::vector<double> alpha,
                                           double beta, double cutoff,
                                           double accuracy)
    : DipoleElectrodeJoint(eta, std::move(alpha)) {
    longrange::internal::validate_split(beta, cutoff, accuracy);
    waves_.emplace(beta, accuracy);
    beta_ = beta;
    cutoff_ = cutoff;
}
void DipoleElectrodeJoint::prepare_periodic_(const BuildContext& ctx) {
    auto& frame = ctx.frame;
    if (ctx.runtime.mpi_size != 1 || !electroneutrality || xy_image_range
        || !(eta > 0 && std::isfinite(eta))
        || !(thole_a >= 0 && std::isfinite(thole_a)))
        throw std::invalid_argument("joint Ewald requires local neutral mode, "
                                    "finite widths and damping, no xy images");
    for (double alpha : alpha_by_type)
        if (!(alpha >= 0 && std::isfinite(alpha)))
            throw std::invalid_argument("invalid joint Ewald polarizability");
    for (size_t i = 0; i < groups_.size(); ++i) {
        if (!std::isfinite(groups_[i].psi) || alpha_of_(groups_[i].type) != 0)
            throw std::invalid_argument("joint Ewald requires nonpolarizable "
                                        "electrodes and finite potentials");
        for (size_t j = 0; j < i; ++j)
            if (groups_[i].type == groups_[j].type)
                throw std::invalid_argument("duplicate electrode type");
    }
    for (int a = 0; a < 3; ++a) {
        cell_[a] = frame.box.length(a);
        if (!frame.box.is_orthorhombic() || !frame.box.periodic()[a]
            || !(cell_[a] > 0)
            || cutoff_ / cell_[a] >= std::numeric_limits<int>::max() - 1)
            throw std::invalid_argument(
                "joint Ewald requires a fully periodic orthorhombic cell with "
                "representable image ranges");
    }
    waves_->rebuild(frame.box.inv_cell());
    int n = frame.nlocal();
    qi_.resize(n);
    mi_.resize(n);
    const auto type = frame.span(kAtom_type);
    dimension_ = n_electrode() + 1;
    for (int i = 0; i < n; ++i)
        if (alpha_of_(type[i]) > 0)
            dimension_ += 3;
    size_t d = dimension_;
    A_.resize(d * d);
    A_work_.resize(d * d);
    state_.resize(d);
    b_.resize(d);
    batch_.resize(std::max(width * d, size_t(2) * n));
    // Reuse unit phases across the solve, bounding extra storage even for
    // many fixed charges. Recompute modes beyond the 8 MiB workspace.
    constexpr size_t capacity = (8 << 20) / sizeof(std::complex<double>);
    phases_.resize(n ? n * std::min(waves_->size(), capacity / n) : 0);
}
void DipoleElectrodeJoint::periodic_(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    int n = f.nlocal(), m = n_electrode(), d = dimension_, fixed = d - 1;
    last_joint_converged_ = false;
    if (qi_.size() != size_t(n) || !f.box.is_orthorhombic()
        || f.box.periodic() != std::array{true, true, true}
        || cell_ != Vec{f.box.length(0), f.box.length(1), f.box.length(2)})
        throw std::invalid_argument(
            "joint Ewald requires fixed cell and membership");
    sites_.refresh(ctx, elec_atoms_, "joint Ewald");
    auto type = f.span(kAtom_type);
    auto charge = f.span(kAtom_charge);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto position = [&](int i) -> Vec { return {x[i], y[i], z[i]}; };
    std::fill(qi_.begin(), qi_.end(), fixed);
    for (int a = 0; a < m; ++a) {
        int i = elec_atoms_[a];
        if (type[i] != groups_[elec_group_[a]].type)
            throw std::invalid_argument("changed electrode membership");
        qi_[i] = a;
    }
    permanent_ = 0;
    int next = m;
    for (int i = 0; i < n; ++i) {
        if (qi_[i] == fixed) {
            for (auto& g : groups_)
                if (type[i] == g.type)
                    throw std::invalid_argument("changed electrode membership");
            permanent_ += charge[i];
        }
        if (!std::isfinite(x[i] + y[i] + z[i] + permanent_))
            throw std::invalid_argument("nonfinite joint Ewald input");
        mi_[i] = -1;
        if (alpha_of_(type[i]) > 0) {
            mi_[i] = next;
            next += 3;
        }
    }
    if (next != fixed)
        throw std::invalid_argument("changed polarizable count");
    auto coefficient = [&](int i) {
        return qi_[i] == fixed ? double(charge[i]) : 1.;
    };
    auto H = [&](int i, int j) -> double& {
        return A_[std::max(i, j) + size_t(d) * std::min(i, j)];
    };
    std::fill(A_.begin(), A_.end(), 0.);
    for (int i = 0; i < n; ++i)
        if (mi_[i] >= 0)
            for (int a = 0; a < 3; ++a)
                H(mi_[i] + a, mi_[i] + a) += 1 / alpha_of_(type[i]);
    PairTotals totals;
    auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy), fz = f.span(kAtom_fz);
    auto scatter = [&](int i, const Vec& force) {
        if (ctx.forces_requested) {
            fx[i] += force[0];
            fy[i] += force[1];
            fz[i] += force[2];
        }
    };
    auto moment = [&](int i) -> Vec {
        return {last_mu_[3 * i], last_mu_[3 * i + 1], last_mu_[3 * i + 2]};
    };
    // The fixed coordinate collects permanent charges. Each unordered pair
    // contributes its block and transpose, including coincident matrix indices.
    auto real = [&](bool forces) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                int e = (qi_[i] != fixed) + (qi_[j] != fixed);
                double gamma = e ? eta / std::sqrt(double(e)) : 0;
                double damp = mi_[i] >= 0 && mi_[j] >= 0
                                  ? std::pow(thole_a, 3)
                                        / std::sqrt(alpha_of_(type[i])
                                                    * alpha_of_(type[j]))
                                  : 0;
                Vec r = position(i), p = position(j);
                int limit[3];
                for (int a = 0; a < 3; ++a) {
                    r[a] = std::remainder(r[a] - p[a], cell_[a]);
                    limit[a] = int((cutoff_ + std::abs(r[a])) / cell_[a]);
                }
                for (int u = -limit[0]; u <= limit[0]; ++u)
                    for (int v = -limit[1]; v <= limit[1]; ++v)
                        for (int w = -limit[2]; w <= limit[2]; ++w) {
                            Vec t{r[0] + u * cell_[0], r[1] + v * cell_[1],
                                  r[2] + w * cell_[2]};
                            double rr = dot(t, t);
                            if (rr > cutoff_ * cutoff_)
                                continue;
                            if (!rr && i != j)
                                throw std::invalid_argument(
                                    "coincident joint Ewald sites");
                            electrodes::internal::JointRadial k(
                                std::sqrt(rr), beta_, gamma, damp);
                            double weight = i == j ? .5 : 1;
                            if (!forces) {
                                auto add = [&](int a, int b, double value) {
                                    H(a, b) +=
                                        weight * (a == b ? 2 : 1) * value;
                                };
                                add(qi_[i], qi_[j],
                                    coefficient(i) * coefficient(j) * k.value);
                                for (int a = 0; a < 3; ++a) {
                                    if (mi_[i] >= 0)
                                        add(mi_[i] + a, qi_[j],
                                            coefficient(j) * k.gradient * t[a]);
                                    if (mi_[j] >= 0)
                                        add(mi_[j] + a, qi_[i],
                                            -coefficient(i) * k.gradient
                                                * t[a]);
                                    if (mi_[i] >= 0 && mi_[j] >= 0)
                                        for (int b = 0; b < 3; ++b)
                                            add(mi_[i] + a, mi_[j] + b,
                                                -((a == b ? k.gradient : 0)
                                                  + k.hessian * t[a] * t[b]));
                                }
                            } else {
                                Vec l = moment(i), h = moment(j), force;
                                double lt = dot(l, t), ht = dot(h, t);
                                double radial =
                                    charge[i] * charge[j] * k.charge_gradient
                                    + k.hessian
                                          * (charge[j] * lt - charge[i] * ht
                                             - dot(l, h))
                                    - k.third * lt * ht;
                                for (int a = 0; a < 3; ++a)
                                    force[a] =
                                        -qqrd2e_ * weight
                                        * (radial * t[a]
                                           + k.gradient
                                                 * (charge[j] * l[a]
                                                    - charge[i] * h[a])
                                           - k.hessian
                                                 * (lt * h[a] + ht * l[a]));
                                for (int a = 0; a < 6; ++a)
                                    totals.virial.v[a] +=
                                        force[row[a]] * t[col[a]];
                                if (i != j) {
                                    scatter(i, force);
                                    for (auto& component : force)
                                        component = -component;
                                    scatter(j, force);
                                }
                            }
                        }
            }
    };
    real(false);
    // S(k) is linear in the unknowns. Accumulate its real and imaginary
    // outer products in panels. The uniform background cancels by neutrality.
    auto& waves = *waves_;
    double scale = 8 * std::numbers::pi / f.box.volume();
    auto wave = [&](size_t l) -> Vec {
        return {waves.kx()[l], waves.ky()[l], waves.kz()[l]};
    };
    int used = 0;
    for (size_t l = 0; l < waves.size(); ++l) {
        Vec k = wave(l);
        double weight = std::sqrt(scale * waves.kw()[l]);
        double *re = batch_.data() + used * d, *im = re + d;
        re[fixed] = im[fixed] = 0;
        for (int i = 0; i < n; ++i) {
            auto phase = std::polar(1., dot(k, position(i)));
            if (l * n + i < phases_.size())
                phases_[l * n + i] = phase;
            phase *= weight;
            if (qi_[i] != fixed) {
                re[qi_[i]] = phase.real();
                im[qi_[i]] = phase.imag();
            } else {
                re[fixed] += charge[i] * phase.real();
                im[fixed] += charge[i] * phase.imag();
            }
            if (mi_[i] >= 0)
                for (int a = 0; a < 3; ++a) {
                    re[mi_[i] + a] = -k[a] * phase.imag();
                    im[mi_[i] + a] = k[a] * phase.real();
                }
        }
        used += 2;
        if (used == width || l + 1 == waves.size()) {
            const double one = 1;
            dsyrk_("L", "N", &d, &used, &one, batch_.data(), &d, &one,
                   A_.data(), &d);
            used = 0;
        }
    }
    // Eliminate Q0 = -sum(permanent) - sum(Q1..Qm-1).
    int size = fixed - 1, info = 0, one = 1;
    for (int i = 1; i < fixed; ++i) {
        double rhs = -H(i, fixed) + permanent_ * H(i, 0);
        if (i < m)
            rhs += (psi_vec_[i] - psi_vec_[0]) / qqrd2e_ + H(0, fixed)
                   - permanent_ * H(0, 0);
        state_[i] = rhs;
        for (int j = 1; j <= i; ++j)
            A_work_[i - 1 + size_t(size) * (j - 1)] =
                H(i, j) - (i < m ? H(0, j) : 0) - (j < m ? H(i, 0) : 0)
                + (i < m && j < m ? H(0, 0) : 0);
    }
    if (size) {
        dpotrf_("L", &size, A_work_.data(), &size, &info);
        if (info)
            throw std::invalid_argument("joint Ewald nonpositive curvature");
        dpotrs_("L", &size, &one, A_work_.data(), &size, state_.data() + 1,
                &size, &info);
        if (info)
            throw std::runtime_error("joint Ewald solve failed");
    }
    state_[fixed] = 1;
    state_[0] = -permanent_;
    for (int a = 1; a < m; ++a)
        state_[0] -= state_[a];
    std::fill(total_Q_.begin(), total_Q_.end(), 0);
    work_ = charge_residual_ = dipole_residual_ = 0;
    for (int i = 0; i < d; ++i) {
        double g = 0;
        for (int j = 0; j < d; ++j)
            g += H(i, j) * state_[j];
        g *= qqrd2e_;
        if (!std::isfinite(g))
            throw std::runtime_error("nonfinite joint solution");
        totals.energy += .5 * g * state_[i];
        if (i < m) {
            Q_[i] = state_[i];
            total_Q_[elec_group_[i]] += Q_[i];
            work_ -= psi_vec_[i] * Q_[i];
            b_[i] = g - psi_vec_[i];
            charge_residual_ =
                std::max(charge_residual_, std::abs(b_[i] - b_[0]));
        } else if (i < fixed)
            dipole_residual_ = std::max(dipole_residual_, std::abs(g));
    }
    if (neutrality_residual() > 1e-12
        || std::max(charge_residual_, dipole_residual_) > joint_tol)
        throw std::runtime_error("joint Ewald stationarity check failed");
    totals.energy += work_;
    write_charges_({x, y, z, charge, type, n, &f.box});
    ChargePacker::forward(ctx);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            last_mu_[3 * i + a] = mi_[i] < 0 ? 0 : state_[mi_[i] + a];
    real(true);
    // Under strain phases stay fixed, but k and the dipole projections move.
    using Complex = std::complex<double>;
    for (size_t l = 0; l < waves.size(); ++l) {
        Vec k = wave(l);
        double w = qqrd2e_ * scale * waves.kw()[l];
        Complex sum{}, dip[3]{};
        for (int i = 0; i < n; ++i) {
            auto phase = l * n + i < phases_.size()
                             ? phases_[l * n + i]
                             : std::polar(1., dot(k, position(i)));
            Vec mu = moment(i);
            auto term = phase * Complex(charge[i], dot(k, mu));
            batch_[2 * i] = term.real();
            batch_[2 * i + 1] = term.imag();
            sum += term;
            for (int a = 0; a < 3; ++a)
                dip[a] += phase * mu[a];
        }
        for (int i = 0; i < n; ++i) {
            double amp =
                w
                * (batch_[2 * i + 1] * sum.real() - batch_[2 * i] * sum.imag());
            scatter(i, {amp * k[0], amp * k[1], amp * k[2]});
        }
        for (int a = 0; a < 6; ++a) {
            int b = row[a], c = col[a];
            totals.virial.v[a] +=
                w
                * (.5 * std::norm(sum)
                       * ((b == c) + waves.kvterm()[l] * k[b] * k[c])
                   - k[b] * std::imag(dip[c] * std::conj(sum)));
        }
    }
    totals.flush_to(ctx);
    last_joint_iters_ = 1;
    last_joint_converged_ = true;
}
} // namespace ATV::cpu::md
