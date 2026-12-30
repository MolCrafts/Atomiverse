/// @file cpu/dynamics/dipole_electrode_joint.cpp
/// @brief Coupled PIM ⊕ ConstPot electrode joint solve.

#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{
namespace
{

constexpr double kSqrt2 = std::numbers::sqrt2;
constexpr double kSqrt2OverPi = 0.79788456080286535588; // sqrt(2/π)

void cholesky_solve(int n, std::vector<double>& A, std::vector<double>& x)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            double s = A[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[static_cast<std::size_t>(i) * n + k] * A[static_cast<std::size_t>(j) * n + k];
            if (i == j)
            {
                if (s <= 0.0)
                    throw std::runtime_error("DipoleElectrodeJoint: elastance not SPD");
                A[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
            }
            else
            {
                A[static_cast<std::size_t>(i) * n + j] = s / A[static_cast<std::size_t>(j) * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= A[static_cast<std::size_t>(i) * n + k] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / A[static_cast<std::size_t>(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= A[static_cast<std::size_t>(k) * n + i] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / A[static_cast<std::size_t>(i) * n + i];
    }
}

void invert_spd(int n, const std::vector<double>& A_in, std::vector<double>& inv)
{
    inv.assign(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> Awork;
    std::vector<double> col(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j)
    {
        Awork = A_in;
        std::ranges::fill(col, 0.0);
        col[static_cast<std::size_t>(j)] = 1.0;
        cholesky_solve(n, Awork, col);
        for (int i = 0; i < n; ++i)
            inv[static_cast<std::size_t>(i) * n + j] = col[static_cast<std::size_t>(i)];
    }
}

double min_image_r(const cpu::Box& box, double dx, double dy, double dz)
{
    double rx = dx;
    double ry = dy;
    double rz = dz;
    box.min_image(rx, ry, rz);
    return std::sqrt(rx * rx + ry * ry + rz * rz);
}

inline double thole_u(double r, double ai, double aj, double a)
{
    if (!(a > 0.0) || !(ai > 0.0) || !(aj > 0.0) || !(r > 0.0))
        return 0.0;
    return a * r / std::pow(ai * aj, 1.0 / 6.0);
}

inline void thole_lambda(double u, double& l3, double& l5, double& l7)
{
    if (!(u > 0.0))
    {
        l3 = l5 = l7 = 1.0;
        return;
    }
    const double u3 = u * u * u;
    const double u6 = u3 * u3;
    const double expu = std::exp(-u3);
    l3 = 1.0 - expu;
    l5 = 1.0 - (1.0 + u3) * expu;
    l7 = 1.0 - (1.0 + u3 + 0.6 * u6) * expu;
}

} // namespace

DipoleElectrodeJoint::DipoleElectrodeJoint(double eta, std::vector<double> alpha_by_type)
    : eta_(eta), alpha_by_type_(std::move(alpha_by_type))
{
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("DipoleElectrodeJoint: eta must be finite and > 0 [1/Å]");
    for (double a : alpha_by_type_)
    {
        if (!(a >= 0.0) || !std::isfinite(a))
            throw std::invalid_argument("DipoleElectrodeJoint: alpha_by_type entries must be finite and >= 0 [Å³]");
    }
}

void DipoleElectrodeJoint::add_electrode(int type, double psi)
{
    if (!std::isfinite(psi))
        throw std::invalid_argument("DipoleElectrodeJoint: psi must be finite [V]");
    groups_.push_back(ElectrodeGroup{type, psi});
}

void DipoleElectrodeJoint::set_electroneutrality(bool neutral)
{
    if (!neutral && provides_force())
        throw std::invalid_argument("DipoleElectrodeJoint: the periodic solve needs electroneutrality");
    electroneutrality_ = neutral;
}

void DipoleElectrodeJoint::set_xy_image_range(int range)
{
    if (range < 0)
        throw std::invalid_argument("DipoleElectrodeJoint: xy_image_range must be >= 0");
    if (range > 0 && provides_force())
        throw std::invalid_argument("DipoleElectrodeJoint: the periodic solve has no xy_image_range");
    if (range != xy_image_range_)
        matrix_ready_ = false;
    xy_image_range_ = range;
}

void DipoleElectrodeJoint::set_thole(double a)
{
    if (!(a >= 0.0) || !std::isfinite(a))
        throw std::invalid_argument("DipoleElectrodeJoint: thole_a must be finite and >= 0");
    thole_a_ = a;
}

void DipoleElectrodeJoint::set_convergence(double tol, std::optional<double> dipole_tol)
{
    const double inner = dipole_tol.value_or(tol);
    if (!(tol > 0.0) || !std::isfinite(tol) || !(inner > 0.0) || !std::isfinite(inner))
        throw std::invalid_argument("DipoleElectrodeJoint: tol and dipole_tol must be finite and > 0");
    tol_ = tol;
    dipole_tol_ = inner;
}

void DipoleElectrodeJoint::set_max_iter(int max_iter, std::optional<int> dipole_max_iter)
{
    constexpr int largest = std::numeric_limits<int>::max() / 2;
    const int inner = dipole_max_iter.value_or(max_iter <= largest ? 2 * max_iter : max_iter);
    if (max_iter < 1 || inner < 1)
        throw std::invalid_argument("DipoleElectrodeJoint: max_iter and dipole_max_iter must be >= 1");
    max_iter_ = max_iter;
    dipole_max_iter_ = inner;
}

double DipoleElectrodeJoint::alpha_of_(int type) const
{
    if (type < 0 || static_cast<std::size_t>(type) >= alpha_by_type_.size())
        return 0.0;
    return alpha_by_type_[static_cast<std::size_t>(type)];
}

double DipoleElectrodeJoint::pair_A_(double r, double eta_i, double eta_j) const
{
    if (r < 1e-14)
        return qqrd2e_ * eta_i * kSqrt2OverPi;
    const double etaij = eta_i * eta_j / std::sqrt(eta_i * eta_i + eta_j * eta_j);
    return qqrd2e_ * std::erf(etaij * r) / r;
}

double DipoleElectrodeJoint::pair_b_(double r, double q, double eta_i) const
{
    if (r < 1e-14)
        return 0.0;
    return qqrd2e_ * q * std::erf(eta_i * r) / r;
}

void DipoleElectrodeJoint::collect_electrodes_(const cpu::Frame& frame)
{
    elec_atoms_.clear();
    elec_group_.clear();
    psi_vec_.clear();
    const int n = frame.nlocal();
    auto type = frame.span(kAtom_type);
    is_elec_.assign(static_cast<std::size_t>(n), 0);
    // Tag order: the site order must survive atom sorting (ElectrodeRows).
    for (int i : ElectrodeRows::owned_by_tag(frame))
    {
        for (std::size_t g = 0; g < groups_.size(); ++g)
        {
            if (static_cast<int>(type[i]) == groups_[g].type)
            {
                elec_atoms_.push_back(i);
                elec_group_.push_back(static_cast<int>(g));
                psi_vec_.push_back(potential_units_(groups_[g].psi));
                is_elec_[static_cast<std::size_t>(i)] = 1;
                break;
            }
        }
    }
    sites_.bind(frame, elec_atoms_);
    const int m = static_cast<int>(elec_atoms_.size());
    Q_.assign(static_cast<std::size_t>(m), 0.0);
    b_.assign(static_cast<std::size_t>(m), 0.0);
    A_.assign(static_cast<std::size_t>(m) * m, 0.0);
    reset_dipoles_(frame);
}

bool DipoleElectrodeJoint::dipoles_match_(const cpu::Frame& frame) const
{
    return std::ranges::equal(dipole_tags_, std::span(frame.span(kAtom_tag).data(), frame.nlocal()));
}

void DipoleElectrodeJoint::reset_dipoles_(const cpu::Frame& frame)
{
    const TagInt* tag = frame.span(kAtom_tag);
    dipole_tags_.assign(tag, tag + frame.nlocal());
    last_mu_.assign(3 * dipole_tags_.size(), 0.0);
}

std::vector<double> DipoleElectrodeJoint::last_mu() const
{
    std::vector<std::size_t> rows(dipole_tags_.size());
    std::iota(rows.begin(), rows.end(), std::size_t{0});
    std::ranges::stable_sort(rows, {}, [this](std::size_t row) { return dipole_tags_[row]; });
    std::vector<double> ordered;
    ordered.reserve(last_mu_.size());
    for (const std::size_t row : rows)
        ordered.insert(ordered.end(), &last_mu_[3 * row], &last_mu_[3 * row] + 3);
    return ordered;
}

void DipoleElectrodeJoint::build_matrix_(const cpu::Frame& frame)
{
    const int m = static_cast<int>(elec_atoms_.size());
    if (m == 0)
        return;
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    const cpu::Box& box = frame.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range_;

    std::ranges::fill(A_, 0.0);
    for (int a = 0; a < m; ++a)
    {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        A_[static_cast<std::size_t>(a) * m + a] = qqrd2e_ * eta_ * kSqrt2OverPi;

        for (int b = a + 1; b < m; ++b)
        {
            const int ib = elec_atoms_[static_cast<std::size_t>(b)];
            double aij = 0.0;
            for (int nx = -R; nx <= R; ++nx)
            {
                for (int ny = -R; ny <= R; ++ny)
                {
                    double r = 0.0;
                    if (R == 0)
                    {
                        r = min_image_r(box, x[ia] - x[ib], y[ia] - y[ib], z[ia] - z[ib]);
                    }
                    else
                    {
                        const double dx = x[ia] - x[ib] + nx * Lx;
                        const double dy = y[ia] - y[ib] + ny * Ly;
                        const double dz = z[ia] - z[ib];
                        r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    }
                    if (r < 1e-14)
                        continue;
                    aij += pair_A_(r, eta_, eta_);
                    if (R == 0)
                        break;
                }
                if (R == 0)
                    break;
            }
            A_[static_cast<std::size_t>(a) * m + b] = aij;
            A_[static_cast<std::size_t>(b) * m + a] = aij;
        }

        if (R > 0)
        {
            double self_img = 0.0;
            for (int nx = -R; nx <= R; ++nx)
            {
                for (int ny = -R; ny <= R; ++ny)
                {
                    if (nx == 0 && ny == 0)
                        continue;
                    const double r = std::sqrt((nx * Lx) * (nx * Lx) + (ny * Ly) * (ny * Ly));
                    self_img += qqrd2e_ * std::erf((eta_ / kSqrt2) * r) / r;
                }
            }
            A_[static_cast<std::size_t>(a) * m + a] += self_img;
        }
    }
}

// α_elec = 0, so the potential is undamped (λ3 = 1).
double DipoleElectrodeJoint::add_dipole_potential_(const Spans& s, const std::vector<double>& mu, int ia,
                                                   double bi) const
{
    const StorageReal* x = s.x;
    const StorageReal* y = s.y;
    const StorageReal* z = s.z;
    const cpu::Box& box = *s.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range_;
    const double k = qqrd2e_;
    for (int j = 0; j < s.n; ++j)
    {
        if (is_elec_[static_cast<std::size_t>(j)])
            continue;
        const double aj = alpha_of_(s.type[j]);
        if (!(aj > 0.0))
            continue;
        const double* muj = mu.data() + 3 * static_cast<std::ptrdiff_t>(j);
        if (muj[0] == 0.0 && muj[1] == 0.0 && muj[2] == 0.0)
            continue;
        for (int nx = -R; nx <= R; ++nx)
        {
            for (int ny = -R; ny <= R; ++ny)
            {
                double dx = x[ia] - x[j];
                double dy = y[ia] - y[j];
                double dz = z[ia] - z[j];
                if (R == 0)
                {
                    box.min_image(dx, dy, dz);
                }
                else
                {
                    dx += nx * Lx;
                    dy += ny * Ly;
                }
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 1e-28))
                {
                    if (R == 0)
                        break;
                    continue;
                }
                const double r = std::sqrt(r2);
                const double mdotr = muj[0] * dx + muj[1] * dy + muj[2] * dz;
                bi += k * mdotr / (r2 * r);
                if (R == 0)
                    break;
            }
            if (R == 0)
                break;
        }
    }
    return bi;
}

void DipoleElectrodeJoint::build_rhs_(const Spans& s, const std::vector<double>& mu)
{
    const int m = static_cast<int>(elec_atoms_.size());
    const int n = s.n;
    const StorageReal* x = s.x;
    const StorageReal* y = s.y;
    const StorageReal* z = s.z;
    const StorageReal* q = s.charge;
    const cpu::Box& box = *s.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range_;

    std::ranges::fill(b_, 0.0);
    for (int a = 0; a < m; ++a)
    {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        double bi = 0.0;

        // Permanent non-electrode charges (Gaussian–point).
        for (int j = 0; j < n; ++j)
        {
            if (is_elec_[static_cast<std::size_t>(j)])
                continue;
            const auto qj = static_cast<double>(q[j]);
            if (qj == 0.0)
                continue;
            for (int nx = -R; nx <= R; ++nx)
            {
                for (int ny = -R; ny <= R; ++ny)
                {
                    double r = 0.0;
                    if (R == 0)
                    {
                        r = min_image_r(box, x[ia] - x[j], y[ia] - y[j], z[ia] - z[j]);
                    }
                    else
                    {
                        const double dx = x[ia] - x[j] + nx * Lx;
                        const double dy = y[ia] - y[j] + ny * Ly;
                        const double dz = z[ia] - z[j];
                        r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    }
                    bi += pair_b_(r, qj, eta_);
                    if (R == 0)
                        break;
                }
                if (R == 0)
                    break;
            }
        }

        b_[static_cast<std::size_t>(a)] = add_dipole_potential_(s, mu, ia, bi);
    }
}

void DipoleElectrodeJoint::solve_Q_()
{
    const int m = static_cast<int>(elec_atoms_.size());
    std::vector<double> rhs(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i)
        rhs[static_cast<std::size_t>(i)] = psi_vec_[static_cast<std::size_t>(i)] - b_[static_cast<std::size_t>(i)];

    A_work_ = A_;
    std::vector<double> Q_unconst = rhs;
    cholesky_solve(m, A_work_, Q_unconst);

    if (electroneutrality_ && m >= 1)
    {
        std::vector<double> inv;
        invert_spd(m, A_, inv);
        std::vector<double> u(static_cast<std::size_t>(m), 0.0);
        for (int i = 0; i < m; ++i)
        {
            double s = 0.0;
            for (int j = 0; j < m; ++j)
                s += inv[static_cast<std::size_t>(i) * m + j];
            u[static_cast<std::size_t>(i)] = s;
        }
        double eT_u = 0.0;
        double eT_Q = 0.0;
        for (int i = 0; i < m; ++i)
        {
            eT_u += u[static_cast<std::size_t>(i)];
            eT_Q += Q_unconst[static_cast<std::size_t>(i)];
        }
        if (std::abs(eT_u) < 1e-30)
            throw std::runtime_error("DipoleElectrodeJoint: singular neutrality projector");
        const double scale = eT_Q / eT_u;
        for (int i = 0; i < m; ++i)
        {
            Q_[static_cast<std::size_t>(i)] =
                Q_unconst[static_cast<std::size_t>(i)] - scale * u[static_cast<std::size_t>(i)];
        }
    }
    else
    {
        Q_ = Q_unconst;
    }

    // Unconstrained residual of AQ − (Ψ − b) after neutrality projection
    // still reports the physical equation residual (with projected Q).
    charge_residual_ = 0.0;
    for (int i = 0; i < m; ++i)
    {
        double Ax = 0.0;
        for (int j = 0; j < m; ++j)
            Ax += A_[static_cast<std::size_t>(i) * m + j] * Q_[static_cast<std::size_t>(j)];
        charge_residual_ = std::max(charge_residual_, std::abs(Ax - rhs[static_cast<std::size_t>(i)]));
    }

    total_Q_.assign(groups_.size(), 0.0);
    for (int a = 0; a < m; ++a)
    {
        const int g = elec_group_[static_cast<std::size_t>(a)];
        total_Q_[static_cast<std::size_t>(g)] += Q_[static_cast<std::size_t>(a)];
    }
}

void DipoleElectrodeJoint::write_charges_(const Spans& s) const
{
    for (std::size_t a = 0; a < elec_atoms_.size(); ++a)
        s.charge[elec_atoms_[a]] = static_cast<StorageReal>(Q_[a]);
}

// Point charges, Thole damped when both sites are polarizable.
std::vector<double> DipoleElectrodeJoint::permanent_field_(const Spans& s, const std::vector<double>& alpha) const
{
    const int n = s.n;
    const StorageReal* x = s.x;
    const StorageReal* y = s.y;
    const StorageReal* z = s.z;
    const cpu::Box& box = *s.box;
    const StorageReal* charge = s.charge;
    std::vector<double> e_perm(3 * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i)
    {
        const double ai = alpha[static_cast<std::size_t>(i)];
        if (!(ai > 0.0))
            continue;
        for (int j = 0; j < n; ++j)
        {
            if (i == j)
                continue;
            const auto qj = static_cast<double>(charge[j]);
            if (qj == 0.0)
                continue;
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0.0))
                continue;
            const double r = std::sqrt(r2);
            const double aj = alpha[static_cast<std::size_t>(j)];
            double l3 = 1.0;
            double l5 = 1.0;
            double l7 = 1.0;
            if (thole_a_ > 0.0 && ai > 0.0 && aj > 0.0)
                thole_lambda(thole_u(r, ai, aj, thole_a_), l3, l5, l7);
            (void)l5;
            (void)l7;
            const double fac = l3 * qj / (r2 * r);
            e_perm[3 * static_cast<std::size_t>(i)] += fac * dx;
            e_perm[3 * static_cast<std::size_t>(i) + 1] += fac * dy;
            e_perm[3 * static_cast<std::size_t>(i) + 2] += fac * dz;
        }
    }
    return e_perm;
}

void DipoleElectrodeJoint::add_dipole_field_(const Spans& s, const std::vector<double>& alpha,
                                             const std::vector<double>& mu, std::vector<double>& field) const
{
    const int n = s.n;
    const StorageReal* x = s.x;
    const StorageReal* y = s.y;
    const StorageReal* z = s.z;
    const cpu::Box& box = *s.box;
    for (int i = 0; i < n; ++i)
    {
        const double ai = alpha[static_cast<std::size_t>(i)];
        if (!(ai > 0.0))
            continue;
        for (int j = 0; j < n; ++j)
        {
            if (i == j)
                continue;
            const double aj = alpha[static_cast<std::size_t>(j)];
            if (!(aj > 0.0))
                continue;
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0.0))
                continue;
            const double r = std::sqrt(r2);
            const double r3 = r2 * r;
            const double r5 = r3 * r2;
            double l3 = 1.0;
            double l5 = 1.0;
            double l7 = 1.0;
            if (thole_a_ > 0.0)
                thole_lambda(thole_u(r, ai, aj, thole_a_), l3, l5, l7);
            (void)l7;
            const double f3 = l3 / r3;
            const double f5 = l5 / r5;
            const double* muj = mu.data() + 3 * static_cast<std::ptrdiff_t>(j);
            const double mdotr = muj[0] * dx + muj[1] * dy + muj[2] * dz;
            field[3 * static_cast<std::size_t>(i)] += 3.0 * f5 * mdotr * dx - f3 * muj[0];
            field[3 * static_cast<std::size_t>(i) + 1] += 3.0 * f5 * mdotr * dy - f3 * muj[1];
            field[3 * static_cast<std::size_t>(i) + 2] += 3.0 * f5 * mdotr * dz - f3 * muj[2];
        }
    }
}

double DipoleElectrodeJoint::scc_mu_(const Spans& s)
{
    const int n = s.n;
    const int* type = s.type;

    std::vector<double> alpha(static_cast<std::size_t>(n), 0.0);
    bool any_pol = false;
    for (int i = 0; i < n; ++i)
    {
        // Electrode sites are never polarizable.
        if (is_elec_[static_cast<std::size_t>(i)])
        {
            alpha[static_cast<std::size_t>(i)] = 0.0;
            continue;
        }
        alpha[static_cast<std::size_t>(i)] = alpha_of_(type[i]);
        if (alpha[static_cast<std::size_t>(i)] > 0.0)
            any_pol = true;
    }

    if (!any_pol)
    {
        std::ranges::fill(last_mu_, 0.0);
        dipole_residual_ = 0.0;
        return 0.0;
    }

    const std::vector<double> e_perm = permanent_field_(s, alpha);
    std::vector<double> mu = last_mu_; // warm-start outer loop
    if (static_cast<int>(mu.size()) != 3 * n)
        mu.assign(3 * static_cast<std::size_t>(n), 0.0);
    // Zero electrode dipoles
    for (int i = 0; i < n; ++i)
    {
        if (is_elec_[static_cast<std::size_t>(i)] || !(alpha[static_cast<std::size_t>(i)] > 0.0))
        {
            mu[3 * static_cast<std::size_t>(i)] = 0.0;
            mu[3 * static_cast<std::size_t>(i) + 1] = 0.0;
            mu[3 * static_cast<std::size_t>(i) + 2] = 0.0;
        }
    }

    std::vector<double> mu_new(3 * static_cast<std::size_t>(n), 0.0);
    std::vector<double> e_tot(3 * static_cast<std::size_t>(n), 0.0);
    double dmax = 0.0;
    bool ok = false;
    for (int it = 0; it < dipole_max_iter_; ++it)
    {
        std::ranges::copy(e_perm, e_tot.begin());
        add_dipole_field_(s, alpha, mu, e_tot);

        dmax = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double ai = alpha[static_cast<std::size_t>(i)];
            for (int c = 0; c < 3; ++c)
            {
                const double m = ai * e_tot[3 * static_cast<std::size_t>(i) + c];
                mu_new[3 * static_cast<std::size_t>(i) + c] = m;
                dmax = std::max(dmax, std::fabs(m - mu[3 * static_cast<std::size_t>(i) + c]));
            }
        }
        mu.swap(mu_new);
        if (dmax < dipole_tol_)
        {
            ok = true;
            break;
        }
    }
    if (!ok)
        throw std::runtime_error("DipoleElectrodeJoint: inner PIM SCC did not converge");

    double d_outer = 0.0;
    for (std::size_t k = 0; k < mu.size(); ++k)
        d_outer = std::max(d_outer, std::fabs(mu[k] - last_mu_[k]));
    last_mu_ = std::move(mu);
    dipole_residual_ = d_outer;
    return d_outer;
}

void DipoleElectrodeJoint::build(const BuildContext& ctx)
{
    qqrd2e_ = ctx.runtime.units.coulomb_constant();
    potential_units_ = ctx.runtime.units.electric_potential;
    field_units_ = ctx.runtime.units.electric_field;
    if (groups_.empty())
    {
        throw std::runtime_error("DipoleElectrodeJoint: add at least one electrode via "
                                 "add_electrode(type, Psi)");
    }
    collect_electrodes_(ctx.frame);
    if (elec_atoms_.empty())
        throw std::runtime_error("DipoleElectrodeJoint: no atoms match registered electrode types");
    if (provides_force())
    {
        prepare_periodic_(ctx);
    }
    else
    {
        build_matrix_(ctx.frame);
    }
    matrix_ready_ = true;
    total_Q_.assign(groups_.size(), 0.0);
    last_joint_iters_ = 0;
    last_joint_converged_ = false;
}

void DipoleElectrodeJoint::launch(const LaunchContext& ctx)
{
    if (provides_force())
    {
        periodic_(ctx);
        return;
    }
    if (!matrix_ready_ || rebuild_matrix_every_step_)
    {
        collect_electrodes_(ctx.frame);
        build_matrix_(ctx.frame);
        matrix_ready_ = true;
    }
    {
        // Rows moved (sort / migration): re-resolve the sites and re-mark the
        // electrode rows.
        const std::vector<int> before = elec_atoms_;
        sites_.refresh(ctx, elec_atoms_, "DipoleElectrodeJoint");
        if (elec_atoms_ != before)
        {
            std::ranges::fill(is_elec_, 0);
            for (int ia : elec_atoms_)
                is_elec_[static_cast<std::size_t>(ia)] = 1;
        }
    }
    // The warm start is by row.
    if (!dipoles_match_(ctx.frame))
        reset_dipoles_(ctx.frame);

    // Resolve Frame columns once per launch (resolution budget).
    Spans s;
    s.n = ctx.frame.nlocal();
    s.x = ctx.frame.span(kAtom_x);
    s.y = ctx.frame.span(kAtom_y);
    s.z = ctx.frame.span(kAtom_z);
    s.charge = ctx.frame.span(kAtom_charge);
    s.type = ctx.frame.span(kAtom_type);
    s.box = &ctx.frame.box;

    const int m = static_cast<int>(elec_atoms_.size());

    std::vector<double> Q_prev(static_cast<std::size_t>(m), 0.0);
    last_joint_converged_ = false;
    last_joint_iters_ = 0;

    for (int outer = 0; outer < max_iter_; ++outer)
    {
        build_rhs_(s, last_mu_);
        Q_prev = Q_;
        solve_Q_();
        write_charges_(s);

        double dQ = 0.0;
        for (int a = 0; a < m; ++a)
            dQ = std::max(dQ, std::abs(Q_[static_cast<std::size_t>(a)] - Q_prev[static_cast<std::size_t>(a)]));

        const double dmu = scc_mu_(s);
        last_joint_iters_ = outer + 1;

        if (dQ < tol_ && dmu < tol_)
        {
            last_joint_converged_ = true;
            break;
        }
    }
    if (!last_joint_converged_)
        throw std::runtime_error("DipoleElectrodeJoint: joint Q–μ loop did not converge");
    ChargePacker::forward(ctx);
}

void DipoleElectrodeJoint::destroy(const DestroyContext& /*ctx*/)
{
    // Release the elastance only; the last joint solution (charges, dipoles,
    // convergence) stays readable after the driver is gone, as for
    // ConstPotBO. build() resets it.
    matrix_ready_ = false;
    A_.clear();
    A_.shrink_to_fit();
}

double DipoleElectrodeJoint::total_charge(std::size_t ie) const
{
    if (ie >= total_Q_.size())
        throw std::out_of_range("DipoleElectrodeJoint::total_charge");
    return total_Q_[ie];
}

double DipoleElectrodeJoint::neutrality_residual() const
{
    double s = permanent_;
    for (double q : Q_)
        s += q;
    return std::abs(s);
}

} // namespace ATV::cpu::md
