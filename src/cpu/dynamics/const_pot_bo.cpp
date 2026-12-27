/// @file cpu/dynamics/const_pot_bo.cpp
/// @brief Dense / CG BO constant-potential electrode charge solve + ASPC.

#include "atomiverse/cpu/dynamics/const_pot_bo.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/electrode_sites.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/electrodes/charge_aspc.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/gaussian_charge.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV {
namespace cpu {
namespace md {

namespace {

// The pair walk requires r > 0. The BO matrix also needs the finite
// overlap limit for different widths and for a point ion on a site.
double gaussian_green(double r, double eta_i, double eta_j) {
    if (!std::isfinite(r))
        throw std::runtime_error("ConstPotBO: nonfinite separation");
    if (r == 0.0)
        return GaussianChargeKernel::self_greens(
            std::sqrt(2.0) * GaussianChargeKernel::eta_eff(eta_i, eta_j));
    return GaussianChargeKernel::greens(r, eta_i, eta_j);
}

// Row-major lower triangle. Reject pivots lost to cancellation relative
// to their own diagonal, including nearly coincident Gaussian sites.
void cholesky_factor(int n, std::vector<double>& A) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[static_cast<std::size_t>(i) * n + k]
                     * A[static_cast<std::size_t>(j) * n + k];
            if (i == j) {
                const double scale = A[static_cast<std::size_t>(i) * n + i];
                if (!std::isfinite(s)
                    || s <= n * std::numeric_limits<double>::epsilon() * scale)
                    throw std::runtime_error("ConstPotBO: singular or "
                                             "nonfinite SPD system (Cholesky)");
                A[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
            } else {
                A[static_cast<std::size_t>(i) * n + j] =
                    s / A[static_cast<std::size_t>(j) * n + j];
            }
        }
    }
}

void cholesky_solve(int n, const std::vector<double>& A,
                    std::vector<double>& x) {
    // Forward L y = b
    for (int i = 0; i < n; ++i) {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= A[static_cast<std::size_t>(i) * n + k]
                 * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] =
            s / A[static_cast<std::size_t>(i) * n + i];
    }
    // Back L^T x = y
    for (int i = n - 1; i >= 0; --i) {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= A[static_cast<std::size_t>(k) * n + i]
                 * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] =
            s / A[static_cast<std::size_t>(i) * n + i];
    }
}

void matvec(const std::vector<double>& A, int n, const std::vector<double>& x,
            std::vector<double>& y) {
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j)
            s += A[static_cast<std::size_t>(i) * n + j]
                 * x[static_cast<std::size_t>(j)];
        y[static_cast<std::size_t>(i)] = s;
    }
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}

} // namespace

ConstPotBO::ConstPotBO(double eta_in) : eta(eta_in) {
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("ConstPotBO: eta must be > 0 [1/Å]");
}

double ConstPotBO::capacitance() const {
    const double dpsi = std::abs(delta_psi());
    if (dpsi < 1e-30 || groups_.size() < 2)
        return 0.0;
    // |Q| on the last electrode group (opposite of first under neutrality).
    return std::abs(total_charge(groups_.size() - 1)) / dpsi;
}

ConstPotBO& ConstPotBO::add_electrode(int type, double psi) & {
    groups_.push_back(ElectrodeGroup{type, psi});
    return *this;
}

ConstPotBO ConstPotBO::add_electrode(int type, double psi) && {
    add_electrode(type, psi);
    return std::move(*this);
}

ConstPotBO& ConstPotBO::add_electrode(int type, double psi, double eta_e) & {
    if (!(eta_e > 0.0) || !std::isfinite(eta_e))
        throw std::invalid_argument(
            "ConstPotBO: per-electrode eta must be > 0 [1/Å]");
    groups_.push_back(ElectrodeGroup{type, psi, eta_e});
    return *this;
}

ConstPotBO ConstPotBO::add_electrode(int type, double psi, double eta_e) && {
    add_electrode(type, psi, eta_e); // lvalue overload validates + pushes
    return std::move(*this);
}

ConstPotBO& ConstPotBO::add_electrode_charge(int type, double q_total) & {
    if (!std::isfinite(q_total))
        throw std::invalid_argument("ConstPotBO: q_total must be finite [e]");
    groups_.push_back(ElectrodeGroup{type, /*psi=*/0.0, /*eta=*/0.0,
                                     /*const_charge=*/true, q_total});
    return *this;
}

ConstPotBO ConstPotBO::add_electrode_charge(int type, double q_total) && {
    add_electrode_charge(type, q_total);
    return std::move(*this);
}

double ConstPotBO::electrode_potential(std::size_t ie) const {
    if (ie >= groups_.size())
        throw std::out_of_range("ConstPotBO::electrode_potential");
    if (ie < solved_psi_.size())
        return potential_units_.inverse(solved_psi_[ie]);
    return groups_[ie].psi;
}

void ConstPotBO::build(const BuildContext& ctx) {
    qqrd2e_ = ctx.runtime.units.coulomb_constant();
    potential_units_ = ctx.runtime.units.electric_potential;
    field_units_ = ctx.runtime.units.electric_field;
    if (groups_.empty())
        throw std::runtime_error(
            "ConstPotBO: add at least one electrode via add_electrode(type, "
            "Psi) or add_electrode_charge(type, Q)");
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("ConstPotBO: eta must be > 0 [1/Å]");
    if (l_tf < 0.0)
        throw std::invalid_argument("ConstPotBO: l_tf must be >= 0 [Å]");
    if (l_tf > 0.0 && (site_density > 0.0) == !site_volume.empty())
        throw std::invalid_argument(
            "ConstPotBO: exactly one of site_density [1/Å³] or per-site "
            "site_volume [Å³] must be set when l_tf > 0");
    collect_electrodes_(ctx.frame);
    if (alpha_)
        prepare_slab_(ctx.frame);
    else
        build_matrix_(ctx.frame);
    matrix_ready_ = true;
    total_Q_.assign(groups_.size(), 0.0);
    aspc_.prepare_(static_cast<int>(elec_atoms_.size()));
    aspc_.select_order_(std::max(0, predictor_order));
    last_iters_ = 0;
    last_used_predictor_ = false;
}

void ConstPotBO::launch(const LaunchContext& ctx) {
    sites_.refresh(ctx, elec_atoms_, "ConstPotBO");
    if (alpha_) {
        launch_slab_(ctx);
        return;
    }
    const bool changed_projection =
        constrained_.empty() && (electroneutrality != !multipliers_.empty());
    if (!matrix_ready_ || rebuild_matrix_every_step || changed_projection
        || use_cg != A_work_.empty()) {
        build_matrix_(ctx.frame);
        matrix_ready_ = true;
    }
    aspc_.select_order_(std::max(0, predictor_order));
    build_rhs_(ctx.frame);
    const bool use_history = !ctx.runtime.exec.initializing_forces
                             && !ctx.runtime.exec.trial_evaluation;
    solve_(use_history);
    write_charges_(ctx.frame);
    ChargePacker::forward(ctx);
    if (write_electrode_forces)
        write_electrode_forces_(ctx.frame);
    if (use_history && predictor_order > 0)
        aspc_.record(aspc_record_);
}

void ConstPotBO::destroy(const DestroyContext&) {
    // Release the dense workspace only. The last solution (sites, charges,
    // potentials) stays readable through the accessors after the driver
    // that ran this component is gone; build() re-collects it.
    matrix_ready_ = false;
    A_work_.clear();
    A_work_.shrink_to_fit();
    responses_.clear();
    schur_.clear();
    schur_.shrink_to_fit();
    if (!alpha_) {
        A_.clear();
        A_.shrink_to_fit();
    }
    slab_.reset();
    decltype(site_pairs_){}.swap(site_pairs_);
    partials_.clear();
    aspc_.reset();
    last_iters_ = 0;
    last_used_predictor_ = false;
}

double ConstPotBO::total_charge(std::size_t ie) const {
    if (ie >= total_Q_.size())
        throw std::out_of_range("ConstPotBO::total_charge");
    return total_Q_[ie];
}

double ConstPotBO::delta_psi() const {
    if (groups_.size() < 2)
        return 0.0;
    return electrode_potential(groups_.size() - 1) - electrode_potential(0);
}

double ConstPotBO::neutrality_residual() const {
    double s = alpha_ ? -neutrality_target_ : 0.0;
    for (double q : Q_)
        s += q;
    return std::abs(s);
}

void ConstPotBO::collect_electrodes_(const cpu::Frame& frame) {
    elec_atoms_.clear();
    elec_group_.clear();
    psi_vec_.clear();
    eta_vec_.clear();
    column_.clear();
    ATV::internal::electrode_sites<std::runtime_error>(
        groups_, frame.span(kAtom_type), ElectrodeRows::owned_by_tag(frame),
        electroneutrality, constrained_, [&](int row, int g, int column) {
            const auto& group = groups_[g];
            elec_atoms_.push_back(row);
            elec_group_.push_back(g);
            column_.push_back(column);
            psi_vec_.push_back(
                group.const_charge ? 0.0 : potential_units_(group.psi));
            eta_vec_.push_back(group.eta > 0.0 ? group.eta : eta);
        });
    sites_.bind(frame, elec_atoms_);
    const int m = static_cast<int>(elec_atoms_.size());
    Q_.assign(static_cast<std::size_t>(m), 0.0);
    b_.assign(static_cast<std::size_t>(m), 0.0);
    is_elec_.resize(frame.capacity());
    ion_field_.resize(m);
    solved_psi_.clear();
    solved_psi_.reserve(groups_.size());
    aspc_record_.reserve(m);
    A_.resize(static_cast<std::size_t>(m) * m);
    A_work_.reserve(A_.size());
    cg_r_.resize(m);
    cg_p_.resize(m);
    cg_product_.resize(m);
    cg_guess_.resize(m);
    // Keep the optional neutrality column even while it is inactive.
    const auto columns = std::max<std::size_t>(1, constrained_.size());
    responses_.resize(columns);
    for (auto& response : responses_)
        response.resize(m);
    schur_.reserve(columns * columns);
    multipliers_.reserve(columns);
}

void ConstPotBO::build_matrix_(const cpu::Frame& frame) {
    ++matrix_generation_;
    const int m = static_cast<int>(elec_atoms_.size());
    if (m == 0)
        return;
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    const cpu::Box& box = frame.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range < 0 ? 0 : xy_image_range;

    std::fill(A_.begin(), A_.end(), 0.0);
    for (int a = 0; a < m; ++a) {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        const double eta_a = eta_vec_[static_cast<std::size_t>(a)];
        // Self: k * η_a * sqrt(2/π)
        A_[static_cast<std::size_t>(a) * m + a] =
            qqrd2e_ * GaussianChargeKernel::self_greens(eta_a);

        for (int b = a + 1; b < m; ++b) {
            const int ib = elec_atoms_[static_cast<std::size_t>(b)];
            const double eta_b = eta_vec_[static_cast<std::size_t>(b)];
            double aij = 0.0;
            for (int nx = -R; nx <= R; ++nx) {
                for (int ny = -R; ny <= R; ++ny) {
                    // Primary cell: include once; for a==b images only nx,ny≠0
                    // handled in self loop below for a==b.
                    double dx = x[ia] - x[ib] + nx * Lx;
                    double dy = y[ia] - y[ib] + ny * Ly;
                    double dz = z[ia] - z[ib];
                    if (R == 0)
                        box.min_image(dx, dy, dz);
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (r == 0.0 && eta_a == eta_b)
                        throw std::runtime_error(
                            "ConstPotBO: coincident identical Gaussian sites");
                    aij += qqrd2e_ * gaussian_green(r, eta_a, eta_b);
                }
            }
            A_[static_cast<std::size_t>(a) * m + b] = aij;
            A_[static_cast<std::size_t>(b) * m + a] = aij;
        }

        // Self images (nx,ny) ≠ (0,0) for 2D lattice
        if (R > 0) {
            double self_img = 0.0;
            for (int nx = -R; nx <= R; ++nx) {
                for (int ny = -R; ny <= R; ++ny) {
                    if (nx == 0 && ny == 0)
                        continue;
                    const double r = std::sqrt((nx * Lx) * (nx * Lx)
                                               + (ny * Ly) * (ny * Ly));
                    // Same-site images use η_a/√2 (plate_cap / Gaussian product)
                    self_img += qqrd2e_ * gaussian_green(r, eta_a, eta_a);
                }
            }
            A_[static_cast<std::size_t>(a) * m + a] += self_img;
        }
    }

    // Thomas–Fermi metallicity (Scalfi et al. JCP 153, 174704 (2020)):
    // U_TF^(2) = Σ_i (l_TF² / (2 ε0 v_i)) Q_i²  ⇒  A_ii += l_TF² / (ε0 v_i)
    // with 1/ε0 = 4π k_e and k_e = qqrd2e_ [eV·Å/e²]. The fixed-
    // density foothold uses v_i = 1/site_density for every site; the
    // MetalWalls `voronoi_volume` companion supplies per-site v_i.
    if (l_tf > 0.0) {
        constexpr double kPi = 3.14159265358979323846;
        const double pref = 4.0 * kPi * qqrd2e_ * l_tf * l_tf;
        if (!site_volume.empty()) {
            if (site_volume.size() != static_cast<std::size_t>(frame.nlocal()))
                throw std::invalid_argument(
                    "ConstPotBO: site_volume size must equal the frame's "
                    "nlocal (per-site volumes are indexed by frame row)");
            for (int a = 0; a < m; ++a) {
                const double v = site_volume[static_cast<std::size_t>(
                    elec_atoms_[static_cast<std::size_t>(a)])];
                if (!(v > 0.0))
                    throw std::invalid_argument(
                        "ConstPotBO: site_volume must be > 0 [Å³] on every "
                        "electrode row");
                A_[static_cast<std::size_t>(a) * m + a] += pref / v;
            }
        } else {
            const double hardness = pref * site_density;
            for (int a = 0; a < m; ++a)
                A_[static_cast<std::size_t>(a) * m + a] += hardness;
        }
    }
    if (use_cg) {
        A_work_.clear();
    } else {
        A_work_ = A_;
        cholesky_factor(m, A_work_);
    }
    // Cache U = A^-1 D and the factor of S = D^T U for this geometry.
    const int n = constrained_.empty() ? int(electroneutrality)
                                       : static_cast<int>(constrained_.size());
    if (constrained_.empty())
        std::fill(column_.begin(), column_.end(), electroneutrality ? 0 : -1);
    schur_.assign(static_cast<std::size_t>(n) * n, 0.0);
    multipliers_.resize(n);
    for (int e = 0; e < n; ++e) {
        auto& u = responses_[e];
        auto& indicator = use_cg ? cg_guess_ : u;
        for (int i = 0; i < m; ++i)
            indicator[i] = column_[i] == e ? 1.0 : 0.0;
        if (use_cg) {
            std::fill(u.begin(), u.end(), 0.0);
            cg_solve_(A_, m, indicator, u);
        } else {
            cholesky_solve(m, A_work_, u);
        }
        for (int i = 0; i < m; ++i)
            if (column_[i] >= 0)
                schur_[static_cast<std::size_t>(column_[i]) * n + e] += u[i];
    }
    cholesky_factor(n, schur_);
}

void ConstPotBO::build_rhs_(const cpu::Frame& frame) {
    const int m = static_cast<int>(elec_atoms_.size());
    const int n = frame.nlocal();
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto q = frame.span(kAtom_charge);
    const cpu::Box& box = frame.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range < 0 ? 0 : xy_image_range;

    // Mark electrode rows for skip
    is_elec_.assign(n, 0);
    for (int ia : elec_atoms_)
        is_elec_[static_cast<std::size_t>(ia)] = 1;

    // Global neutrality target: sum_Q + sum_q_elyt = 0.
    neutrality_target_ = 0.0;
    if (constrained_.empty() && electroneutrality && global_electroneutrality) {
        double q_elyt = 0.0;
        for (int j = 0; j < n; ++j) {
            if (is_elec_[static_cast<std::size_t>(j)])
                continue;
            q_elyt += static_cast<double>(q[j]);
        }
        neutrality_target_ = -q_elyt;
    }

    // b stores Φ_electrolyte − E·r so that RHS = Ψ − b = Ψ − Φ_elyt + E·r.
    // Φ_ext = −E·r (U = q Φ_ext = −q E·r). Ex=Ey=Ez=0 → E1 path unchanged.
    const double ex = field_units_(Ex);
    const double ey = field_units_(Ey);
    const double ez = field_units_(Ez);

    std::fill(b_.begin(), b_.end(), 0.0);
    for (int a = 0; a < m; ++a) {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        const double eta_a = eta_vec_[static_cast<std::size_t>(a)];
        double bi = 0.0;
        auto& field = ion_field_[a];
        field = {};
        for (int j = 0; j < n; ++j) {
            if (is_elec_[static_cast<std::size_t>(j)])
                continue;
            const double qj = static_cast<double>(q[j]);
            if (qj == 0.0)
                continue;
            for (int nx = -R; nx <= R; ++nx) {
                for (int ny = -R; ny <= R; ++ny) {
                    double dx = x[ia] - x[j] + nx * Lx;
                    double dy = y[ia] - y[j] + ny * Ly;
                    double dz = z[ia] - z[j];
                    if (R == 0)
                        box.min_image(dx, dy, dz);
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double pref = qqrd2e_ * qj;
                    bi += pref * gaussian_green(r, eta_a, 0.0);
                    if (write_electrode_forces && r > 0.0) {
                        const double scale =
                            -pref
                            * GaussianChargeKernel::dgreens_dr(r, eta_a, 0.0)
                            / r;
                        field[0] += scale * dx;
                        field[1] += scale * dy;
                        field[2] += scale * dz;
                    }
                }
            }
        }
        // Finite-field term: b ← Φ_elyt − E·r  (primary-cell r)
        bi -= ex * static_cast<double>(x[ia]) + ey * static_cast<double>(y[ia])
              + ez * static_cast<double>(z[ia]);
        b_[static_cast<std::size_t>(a)] = bi;
    }
}

int ConstPotBO::cg_solve_(const std::vector<double>& A, int n,
                          const std::vector<double>& b,
                          std::vector<double>& x) {
    auto& r = cg_r_;
    auto& p = cg_p_;
    auto& Ap = cg_product_;
    matvec(A, n, x, Ap);
    for (int i = 0; i < n; ++i)
        r[static_cast<std::size_t>(i)] =
            b[static_cast<std::size_t>(i)] - Ap[static_cast<std::size_t>(i)];
    p = r;
    double rsold = dot(r, r);
    const double bnorm = std::sqrt(std::max(dot(b, b), 1e-300));
    const double tol2 = (cg_tol * bnorm) * (cg_tol * bnorm);

    if (rsold <= tol2)
        return 0;

    const int cap = max_cg_iters > 0 ? max_cg_iters : n * 4;
    for (int it = 0; it < cap; ++it) {
        matvec(A, n, p, Ap);
        const double pAp = dot(p, Ap);
        if (!(std::abs(pAp) > 1e-300))
            throw std::runtime_error("ConstPotBO: CG breakdown (p·Ap ≈ 0)");
        const double alpha = rsold / pAp;
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i)] +=
                alpha * p[static_cast<std::size_t>(i)];
            r[static_cast<std::size_t>(i)] -=
                alpha * Ap[static_cast<std::size_t>(i)];
        }
        const double rsnew = dot(r, r);
        if (rsnew <= tol2)
            return it + 1;
        const double beta = rsnew / rsold;
        for (int i = 0; i < n; ++i)
            p[static_cast<std::size_t>(i)] =
                r[static_cast<std::size_t>(i)]
                + beta * p[static_cast<std::size_t>(i)];
        rsold = rsnew;
    }
    throw std::runtime_error(
        "ConstPotBO: CG failed to converge within max_cg_iters");
}

void ConstPotBO::solve_(bool use_history) {
    const int m = static_cast<int>(elec_atoms_.size());
    if (m == 0)
        return;

    // Per-group potential readout: applied for const-Ψ; const-Q entries are
    // overwritten with the solved response by the constraint solve.
    solved_psi_.assign(groups_.size(), 0.0);
    for (std::size_t g = 0; g < groups_.size(); ++g)
        solved_psi_[g] =
            groups_[g].const_charge ? 0.0 : potential_units_(groups_[g].psi);

    for (int i = 0; i < m; ++i)
        Q_[i] = psi_vec_[i] - b_[i];
    last_used_predictor_ = false;
    last_iters_ = 0;
    if (use_cg) {
        auto& guess = cg_guess_;
        if (use_history && predictor_order > 0 && aspc_.predict(guess)
            && static_cast<int>(guess.size()) == m)
            last_used_predictor_ = true;
        else
            guess.assign(m, 0.0);
        last_iters_ = cg_solve_(A_, m, Q_, guess);
        Q_.swap(guess);
    } else {
        cholesky_solve(m, A_work_, Q_);
    }

    // ASPC predicts the unconstrained solution, before projection.
    if (use_history && predictor_order > 0)
        aspc_record_ = Q_;

    // S lambda = t - D^T Q0. Only conq multipliers are group potentials.
    const int n = static_cast<int>(multipliers_.size());
    for (int e = 0; e < n; ++e)
        multipliers_[e] = constrained_.empty()
                              ? neutrality_target_
                              : groups_[constrained_[e]].q_target;
    for (int i = 0; i < m; ++i)
        if (column_[i] >= 0)
            multipliers_[column_[i]] -= Q_[i];
    cholesky_solve(n, schur_, multipliers_);
    for (int e = 0; e < n; ++e) {
        if (!constrained_.empty())
            solved_psi_[constrained_[e]] = multipliers_[e];
        for (int i = 0; i < m; ++i)
            Q_[i] += responses_[e][i] * multipliers_[e];
    }

    // Preserve the raw residual, including the neutrality shift.
    residual_ = 0.0;
    total_Q_.assign(groups_.size(), 0.0);
    for (int i = 0; i < m; ++i) {
        const int g = elec_group_[i];
        double Ax = 0.0;
        for (int j = 0; j < m; ++j)
            Ax += A_[static_cast<std::size_t>(i) * m + j] * Q_[j];
        const double error = Ax - (solved_psi_[g] - b_[i]);
        total_Q_[g] += Q_[i];
        if (!std::isfinite(error) || !std::isfinite(total_Q_[g]))
            throw std::runtime_error("ConstPotBO: nonfinite charge solution");
        residual_ = std::max(residual_, std::abs(error));
    }
}

void ConstPotBO::write_charges_(cpu::Frame& frame) const {
    auto q = frame.span(kAtom_charge);
    // Zero electrode charges first (only electrode sites we own).
    for (std::size_t a = 0; a < elec_atoms_.size(); ++a)
        q[elec_atoms_[a]] = static_cast<StorageReal>(Q_[a]);
}

void ConstPotBO::write_electrode_forces_(cpu::Frame& frame) const {
    // Fixed-Q point-ion contribution only, using the RHS image sum.
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (std::size_t a = 0; a < elec_atoms_.size(); ++a) {
        const int i = elec_atoms_[a];
        fx[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][0]);
        fy[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][1]);
        fz[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][2]);
    }
}

double ConstPotBO::matrix_condition() const {
    const int m = static_cast<int>(elec_atoms_.size());
    if (m <= 0 || A_.empty())
        return 0.0;
    // Diagonal scale ratio, independent of the Cholesky workspace.
    double amin = A_[0], amax = A_[0];
    for (int i = 0; i < m; ++i) {
        const double aii = A_[static_cast<std::size_t>(i) * m + i];
        amin = std::min(amin, aii);
        amax = std::max(amax, aii);
    }
    if (!(amin > 0.0))
        return 1e300;
    return amax / amin;
}

} // namespace md
} // namespace cpu
} // namespace ATV
