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
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/potentials/gaussian_charge.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::md
{

namespace
{

// The pair walk requires r > 0. The BO matrix also needs the finite
// overlap limit for different widths and for a point ion on a site.
double gaussian_green(double r, double eta_i, double eta_j)
{
    if (!std::isfinite(r))
        throw std::runtime_error("ConstPotBO: nonfinite separation");
    if (r == 0.0)
        return GaussianChargeKernel::self_greens(std::numbers::sqrt2 * GaussianChargeKernel::eta_eff(eta_i, eta_j));
    return GaussianChargeKernel::greens(r, eta_i, eta_j);
}

// The column-major upper factor occupies the row-major lower triangle used by
// cholesky_solve. Save the diagonal in idle solve scratch to check each squared
// pivot against its original scale, including nearly coincident Gaussian sites.
void cholesky_factor(int n, std::vector<double>& A, std::vector<double>& diagonal)
{
    if (n == 0)
        return;
    for (int i = 0; i < n; ++i)
        diagonal[i] = A[static_cast<std::size_t>(i) * n + i];

    int info = 0;
    dpotrf_("U", &n, A.data(), &n, &info);
    bool singular = info != 0;
    for (int i = 0; i < n && !singular; ++i)
    {
        const double pivot = A[static_cast<std::size_t>(i) * n + i];
        singular = !std::isfinite(pivot) || pivot * pivot <= n * std::numeric_limits<double>::epsilon() * diagonal[i];
    }
    if (singular)
        throw std::runtime_error("ConstPotBO: singular or nonfinite SPD system (Cholesky)");
}

void cholesky_solve(int n, const std::vector<double>& A, std::vector<double>& x)
{
    // Forward L y = b
    for (int i = 0; i < n; ++i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= A[static_cast<std::size_t>(i) * n + k] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / A[static_cast<std::size_t>(i) * n + i];
    }
    // Back L^T x = y
    for (int i = n - 1; i >= 0; --i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= A[static_cast<std::size_t>(k) * n + i] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / A[static_cast<std::size_t>(i) * n + i];
    }
}

void matvec(const std::vector<double>& A, int n, const std::vector<double>& x, std::vector<double>& y)
{
    for (int i = 0; i < n; ++i)
    {
        double s = 0.0;
        for (int j = 0; j < n; ++j)
            s += A[static_cast<std::size_t>(i) * n + j] * x[static_cast<std::size_t>(j)];
        y[static_cast<std::size_t>(i)] = s;
    }
}

double dot(const std::vector<double>& a, const std::vector<double>& b, std::size_t n)
{
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

} // namespace

ConstPotBO::ConstPotBO(double eta) : eta_(eta)
{
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("ConstPotBO: eta must be finite and > 0 [1/Å]");
}

void ConstPotBO::require_finite_cell_(const char* option) const
{
    if (alpha_ != 0.0)
    {
        throw std::invalid_argument(
            std::string("ConstPotBO: the slab requires global neutrality and does not support ") + option);
    }
}

void ConstPotBO::set_neutrality(ATV::md::ElectrodeNeutrality neutrality)
{
    if (neutrality != ATV::md::ElectrodeNeutrality::System)
        require_finite_cell_("neutrality other than System");
    const bool projected = neutral_();
    neutrality_ = neutrality;
    // The projection column is cached with the factorized matrix.
    if (projected != neutral_())
        matrix_ready_ = false;
}

void ConstPotBO::set_write_electrode_forces(bool write)
{
    if (write)
        require_finite_cell_("write_electrode_forces");
    write_electrode_forces_ = write;
}

void ConstPotBO::set_xy_image_range(int range)
{
    if (range < 0)
        throw std::invalid_argument("ConstPotBO: xy_image_range must be >= 0");
    if (range > 0)
        require_finite_cell_("xy_image_range");
    if (range != xy_image_range_)
    {
        xy_image_range_ = range;
        matrix_ready_ = false;
        ++force_revision_;
    }
}

void ConstPotBO::set_field(double Ex, double Ey, double Ez)
{
    if (!std::isfinite(Ex) || !std::isfinite(Ey) || !std::isfinite(Ez))
        throw std::invalid_argument("ConstPotBO: field Ex, Ey, Ez must be finite [V/Å]");
    if (Ex != 0.0 || Ey != 0.0)
        require_finite_cell_("in-plane field (use Ex=Ey=0 for a slab)");
    if (Ex != Ex_ || Ey != Ey_ || Ez != Ez_)
    {
        Ex_ = Ex;
        Ey_ = Ey;
        Ez_ = Ez;
        ++force_revision_;
    }
}

void ConstPotBO::set_solver(Solver solver)
{
    if (solver != solver_)
    {
        solver_ = solver;
        matrix_ready_ = false;
        ++force_revision_;
    }
}

void ConstPotBO::set_convergence(double tol)
{
    if (!(tol > 0.0) || !std::isfinite(tol))
        throw std::invalid_argument("ConstPotBO: tol must be finite and > 0");
    if (use_cg_() && tol < tol_)
    {
        // Only finite-cell constraint responses and their Schur factor depend on tol.
        if (alpha_ == 0.0 && !multipliers_.empty())
            matrix_ready_ = false;
        ++force_revision_;
    }
    tol_ = tol;
}

void ConstPotBO::set_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument("ConstPotBO: max_iter must be >= 1");
    if (max_iter != max_iter_)
    {
        max_iter_ = max_iter;
        ++force_revision_;
    }
}

void ConstPotBO::set_predictor(int order)
{
    if (order < 0)
        throw std::invalid_argument("ConstPotBO: predictor order must be >= 0");
    if (order == predictor_order())
        return;
    aspc_.select_order_(order);
    last_used_predictor_ = false;
}

void ConstPotBO::set_thomas_fermi(double l_tf, double site_density)
{
    if (!(l_tf >= 0.0) || !std::isfinite(l_tf))
        throw std::invalid_argument("ConstPotBO: l_tf must be finite and >= 0 [Å]");
    if (!(site_density >= 0.0) || !std::isfinite(site_density) || (l_tf > 0.0 && site_density == 0.0))
        throw std::invalid_argument("ConstPotBO: site_density must be finite and > 0 [1/Å³] when l_tf > 0");
    l_tf_ = l_tf;
    site_density_ = site_density;
    site_volume_.clear();
    volume_rows_.clear();
    matrix_ready_ = false;
    ++force_revision_;
}

void ConstPotBO::set_thomas_fermi(double l_tf, std::vector<double> site_volume)
{
    if (!(l_tf >= 0.0) || !std::isfinite(l_tf))
        throw std::invalid_argument("ConstPotBO: l_tf must be finite and >= 0 [Å]");
    if (l_tf > 0.0 && site_volume.empty())
        throw std::invalid_argument("ConstPotBO: site_volume needs one volume [Å³] for each frame row when l_tf > 0");
    l_tf_ = l_tf;
    site_density_ = 0.0;
    site_volume_ = std::move(site_volume);
    volume_rows_.clear();
    matrix_ready_ = false;
    ++force_revision_;
}

double ConstPotBO::capacitance() const
{
    const double dpsi = std::abs(delta_psi());
    if (dpsi < 1e-30 || groups_.size() < 2)
        return 0.0;
    // |Q| on the last electrode group (opposite of first under neutrality).
    return std::abs(total_charge(groups_.size() - 1)) / dpsi;
}

void ConstPotBO::add_electrode(int type, double psi)
{
    if (!std::isfinite(psi))
        throw std::invalid_argument("ConstPotBO: psi must be finite [V]");
    groups_.push_back(ElectrodeGroup{type, psi});
}

void ConstPotBO::add_electrode(int type, double psi, double eta)
{
    if (!std::isfinite(psi))
        throw std::invalid_argument("ConstPotBO: psi must be finite [V]");
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("ConstPotBO: per-electrode eta must be finite and > 0 [1/Å]");
    groups_.push_back(ElectrodeGroup{type, psi, eta});
}

void ConstPotBO::add_electrode_charge(int type, double q_total)
{
    if (!std::isfinite(q_total))
        throw std::invalid_argument("ConstPotBO: q_total must be finite [e]");
    require_finite_cell_("prescribed electrode charge");
    groups_.push_back(ElectrodeGroup{type, /*psi=*/0.0, /*eta=*/0.0,
                                     /*const_charge=*/true, q_total});
}

double ConstPotBO::electrode_potential(std::size_t ie) const
{
    if (ie >= groups_.size())
        throw std::out_of_range("ConstPotBO::electrode_potential");
    if (ie < solved_psi_.size())
        return potential_units_.inverse(solved_psi_[ie]);
    return groups_[ie].psi;
}

void ConstPotBO::build(const BuildContext& ctx)
{
    qqrd2e_ = ctx.runtime.units.coulomb_constant();
    potential_units_ = ctx.runtime.units.electric_potential;
    field_units_ = ctx.runtime.units.electric_field;
    if (groups_.empty())
    {
        throw std::runtime_error("ConstPotBO: add at least one electrode via add_electrode(type, "
                                 "Psi) or add_electrode_charge(type, Q)");
    }
    collect_electrodes_(ctx.frame);
    if (alpha_ != 0.0)
    {
        prepare_slab_(ctx.frame);
    }
    else
    {
        build_matrix_(ctx.frame);
    }
    matrix_ready_ = true;
    total_Q_.assign(groups_.size(), 0.0);
    aspc_.prepare_(static_cast<int>(elec_atoms_.size()));
    last_iters_ = 0;
    last_used_predictor_ = false;
}

void ConstPotBO::invalidate_inputs(InputChange changes, const BuildContext& /*ctx*/)
{
    if (slab_ && changes != InputChange::None)
    {
        aspc_.prepare_(n_electrode());
        last_used_predictor_ = false;
    }
}

void ConstPotBO::launch(const LaunchContext& ctx)
{
    sites_.refresh(ctx, elec_atoms_, "ConstPotBO");
    const bool use_history =
        predictor_order() > 0 && !ctx.runtime.exec.initializing_forces && !ctx.runtime.exec.trial_evaluation;
    if (alpha_ != 0.0)
    {
        if (!slab_)
            throw std::logic_error("ConstPotBO: build before launch");
        launch_slab_(ctx, *slab_, use_history);
        return;
    }
    if (!matrix_ready_ || rebuild_matrix_every_step_)
    {
        build_matrix_(ctx.frame);
        matrix_ready_ = true;
    }
    build_rhs_(ctx.frame);
    solve_(use_history);
    write_charges_(ctx.frame);
    ChargePacker::forward(ctx);
    if (write_electrode_forces_)
        add_electrode_forces_(ctx.frame);
    if (use_history)
        aspc_.record(aspc_record_);
}

void ConstPotBO::destroy(const DestroyContext& /*ctx*/)
{
    // Release the dense workspace only. The last solution (sites, charges,
    // potentials) stays readable through the accessors after the driver
    // that ran this component is gone; build() re-collects it.
    matrix_ready_ = false;
    A_work_.clear();
    A_work_.shrink_to_fit();
    responses_.clear();
    schur_.clear();
    schur_.shrink_to_fit();
    if (alpha_ == 0.0)
    {
        A_.clear();
        A_.shrink_to_fit();
    }
    slab_.reset();
    decltype(site_pairs_){}.swap(site_pairs_);
    partials_.clear();
    aspc_.reset();
}

double ConstPotBO::total_charge(std::size_t ie) const
{
    if (ie >= total_Q_.size())
        throw std::out_of_range("ConstPotBO::total_charge");
    return total_Q_[ie];
}

double ConstPotBO::delta_psi() const
{
    if (groups_.size() < 2)
        return 0.0;
    return electrode_potential(groups_.size() - 1) - electrode_potential(0);
}

double ConstPotBO::neutrality_residual() const
{
    double s = (alpha_ != 0.0) ? -neutrality_target_ : 0.0;
    for (double q : Q_)
        s += q;
    return std::abs(s);
}

void ConstPotBO::collect_electrodes_(const cpu::Frame& frame)
{
    elec_atoms_.clear();
    elec_group_.clear();
    psi_vec_.clear();
    eta_vec_.clear();
    column_.clear();
    ATV::internal::electrode_sites<std::runtime_error>(
        groups_, frame.span(kAtom_type), ElectrodeRows::owned_by_tag(frame), neutral_(), constrained_,
        [&](int row, int g, int column) {
            const auto& group = groups_[g];
            elec_atoms_.push_back(row);
            elec_group_.push_back(g);
            column_.push_back(column);
            psi_vec_.push_back(group.const_charge ? 0.0 : potential_units_(group.psi));
            eta_vec_.push_back(group.eta > 0.0 ? group.eta : eta_);
        });
    sites_.bind(frame, elec_atoms_);
    build_rows_ = elec_atoms_;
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

// Thomas–Fermi metallicity (Scalfi et al. JCP 153, 174704 (2020)):
// U_TF^(2) = Σ_i (l_TF² / (2 ε0 v_i)) Q_i² ⇒ A_ii += l_TF² / (ε0 v_i)
// with 1/ε0 = 4π k_e and k_e = qqrd2e_ [eV·Å/e²]. The fixed-
// density form uses v_i = 1/site_density for every site; the Voronoi
// volumes supply per-site v_i.
void ConstPotBO::add_thomas_fermi_(const Frame& frame)
{
    if (l_tf_ == 0.0)
        return;
    if (!site_volume_.empty() && site_volume_.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::invalid_argument("ConstPotBO: site_volume size must equal the frame's nlocal");

    const double pref = 4.0 * std::numbers::pi * l_tf_ * l_tf_;
    const double uniform = pref * site_density_;
    const auto tags = frame.span(kAtom_tag);
    const auto m = build_rows_.size();
    for (std::size_t i = 0; i < m; ++i)
    {
        double increment = uniform;
        if (!site_volume_.empty())
        {
            const int row = volume_rows_.empty() ? build_rows_[i] : volume_rows_.at(tags[elec_atoms_[i]]);
            const double volume = site_volume_.at(row);
            if (!(volume > 0.0) || !std::isfinite(volume))
            {
                throw std::invalid_argument(
                    "ConstPotBO: site_volume must be finite and > 0 [Å³] on every electrode row");
            }
            increment = pref / volume;
        }
        if (alpha_ != 0.0)
        {
            // The slab energy uses the same self term with weight Q_i²/2.
            // Static volumes have no force or virial derivative.
            auto& self = site_pairs_[i * (i + 1) / 2 + i];
            self.value += increment;
            A_[i * m + i] = qqrd2e_ * self.value;
        }
        else
        {
            A_[i * m + i] += qqrd2e_ * increment;
        }
    }
}

void ConstPotBO::build_matrix_(const cpu::Frame& frame)
{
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
    const int R = xy_image_range_;

    std::ranges::fill(A_, 0.0);
    for (int a = 0; a < m; ++a)
    {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        const double eta_a = eta_vec_[static_cast<std::size_t>(a)];
        // Self: k * η_a * sqrt(2/π)
        A_[static_cast<std::size_t>(a) * m + a] = qqrd2e_ * GaussianChargeKernel::self_greens(eta_a);

        for (int b = a + 1; b < m; ++b)
        {
            const int ib = elec_atoms_[static_cast<std::size_t>(b)];
            const double eta_b = eta_vec_[static_cast<std::size_t>(b)];
            double aij = 0.0;
            for (int nx = -R; nx <= R; ++nx)
            {
                for (int ny = -R; ny <= R; ++ny)
                {
                    // Primary cell: include once; for a==b images only nx,ny≠0
                    // handled in self loop below for a==b.
                    double dx = x[ia] - x[ib] + nx * Lx;
                    double dy = y[ia] - y[ib] + ny * Ly;
                    double dz = z[ia] - z[ib];
                    if (R == 0)
                        box.min_image(dx, dy, dz);
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (r == 0.0 && eta_a == eta_b)
                        throw std::runtime_error("ConstPotBO: coincident identical Gaussian sites");
                    aij += qqrd2e_ * gaussian_green(r, eta_a, eta_b);
                }
            }
            A_[static_cast<std::size_t>(a) * m + b] = aij;
            A_[static_cast<std::size_t>(b) * m + a] = aij;
        }

        // Self images (nx,ny) ≠ (0,0) for 2D lattice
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
                    // Same-site images use η_a/√2 (plate_cap / Gaussian product)
                    self_img += qqrd2e_ * gaussian_green(r, eta_a, eta_a);
                }
            }
            A_[static_cast<std::size_t>(a) * m + a] += self_img;
        }
    }

    add_thomas_fermi_(frame);
    factor_matrix_();
}

void ConstPotBO::factor_matrix_()
{
    const int m = static_cast<int>(elec_atoms_.size());
    if (use_cg_())
    {
        A_work_.clear();
    }
    else
    {
        A_work_ = A_;
        cholesky_factor(m, A_work_, cg_r_);
    }
    // Cache U = A^-1 D and the factor of S = D^T U for this geometry.
    const int n = constrained_.empty() ? static_cast<int>(neutral_()) : static_cast<int>(constrained_.size());
    if (constrained_.empty())
        std::ranges::fill(column_, neutral_() ? 0 : -1);
    schur_.assign(static_cast<std::size_t>(n) * n, 0.0);
    multipliers_.resize(n);
    for (int e = 0; e < n; ++e)
    {
        auto& u = responses_[e];
        auto& indicator = use_cg_() ? cg_guess_ : u;
        for (int i = 0; i < m; ++i)
            indicator[i] = column_[i] == e ? 1.0 : 0.0;
        if (use_cg_())
        {
            std::ranges::fill(u, 0.0);
            cg_solve_(A_, m, indicator, u);
        }
        else
        {
            cholesky_solve(m, A_work_, u);
        }
        for (int i = 0; i < m; ++i)
        {
            if (column_[i] >= 0)
                schur_[static_cast<std::size_t>(column_[i]) * n + e] += u[i];
        }
    }
    cholesky_factor(n, schur_, multipliers_);
}

void ConstPotBO::build_rhs_(const cpu::Frame& frame)
{
    const int m = static_cast<int>(elec_atoms_.size());
    const int n = frame.nlocal();
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto q = frame.span(kAtom_charge);
    const cpu::Box& box = frame.box;
    const double Lx = box.length(0);
    const double Ly = box.length(1);
    const int R = xy_image_range_;

    // Mark electrode rows for skip
    is_elec_.assign(n, 0);
    for (int ia : elec_atoms_)
        is_elec_[static_cast<std::size_t>(ia)] = 1;

    // Global neutrality target: sum_Q + sum_q_elyt = 0.
    neutrality_target_ = 0.0;
    if (constrained_.empty() && neutrality_ == ATV::md::ElectrodeNeutrality::System)
    {
        double q_elyt = 0.0;
        for (int j = 0; j < n; ++j)
        {
            if (is_elec_[static_cast<std::size_t>(j)])
                continue;
            q_elyt += static_cast<double>(q[j]);
        }
        neutrality_target_ = -q_elyt;
    }

    // b stores Φ_electrolyte − E·r so that RHS = Ψ − b = Ψ − Φ_elyt + E·r.
    // Φ_ext = −E·r (U = q Φ_ext = −q E·r).
    const double ex = field_units_(Ex_);
    const double ey = field_units_(Ey_);
    const double ez = field_units_(Ez_);

    std::ranges::fill(b_, 0.0);
    for (int a = 0; a < m; ++a)
    {
        const int ia = elec_atoms_[static_cast<std::size_t>(a)];
        const double eta_a = eta_vec_[static_cast<std::size_t>(a)];
        double bi = 0.0;
        auto& field = ion_field_[a];
        field = {};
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
                    double dx = x[ia] - x[j] + nx * Lx;
                    double dy = y[ia] - y[j] + ny * Ly;
                    double dz = z[ia] - z[j];
                    if (R == 0)
                        box.min_image(dx, dy, dz);
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double pref = qqrd2e_ * qj;
                    bi += pref * gaussian_green(r, eta_a, 0.0);
                    if (write_electrode_forces_ && r > 0.0)
                    {
                        const double scale = -pref * GaussianChargeKernel::dgreens_dr(r, eta_a, 0.0) / r;
                        field[0] += scale * dx;
                        field[1] += scale * dy;
                        field[2] += scale * dz;
                    }
                }
            }
        }
        // Finite-field term: b ← Φ_elyt − E·r  (primary-cell r)
        bi -= ex * static_cast<double>(x[ia]) + ey * static_cast<double>(y[ia]) + ez * static_cast<double>(z[ia]);
        b_[static_cast<std::size_t>(a)] = bi;
    }
}

int ConstPotBO::cg_solve_(const std::vector<double>& A, int n, const std::vector<double>& b, std::vector<double>& x,
                          bool cold_slab)
{
    auto& r = cg_r_;
    auto& p = cg_p_;
    auto& Ap = cg_product_;
    const bool slab = alpha_ != 0.0;
    const auto recompute_residual = [&] {
        matvec(A, n, x, Ap);
        for (int i = 0; i < n; ++i)
            r[i] = b[i] - Ap[i];
    };
    // The uniform compensating charge is zero in reduced coordinates.
    if (cold_slab)
    {
        std::fill_n(x.begin(), n, 0.0);
        std::copy_n(b.begin(), n, r.begin());
    }
    else
    {
        recompute_residual();
    }
    std::copy_n(r.begin(), n, p.begin());
    double rsold = dot(r, r, n);
    const double rhs2 = cold_slab ? rsold : dot(b, b, n);
    const double bnorm = std::sqrt(slab ? rhs2 : std::max(rhs2, 1e-300));
    double target = tol_ * bnorm;
    if (slab)
        target = std::min(target, kSlabPotentialTolerance);
    const double tol2 = target * target;

    if (rsold <= tol2)
        return 0;

    for (int it = 0; it < max_iter_; ++it)
    {
        matvec(A, n, p, Ap);
        const double pAp = dot(p, Ap, n);
        if (slab && (!(pAp > 0.0) || !std::isfinite(pAp)))
            throw std::runtime_error("ConstPotBO: invalid slab CG curvature");
        if (!(std::abs(pAp) > 1e-300))
            throw std::runtime_error("ConstPotBO: CG breakdown (p·Ap ≈ 0)");
        const double alpha = rsold / pAp;
        for (int i = 0; i < n; ++i)
        {
            x[static_cast<std::size_t>(i)] += alpha * p[static_cast<std::size_t>(i)];
            r[static_cast<std::size_t>(i)] -= alpha * Ap[static_cast<std::size_t>(i)];
        }
        const double rsnew = dot(r, r, n);
        if (rsnew <= tol2)
        {
            if (!slab)
                return it + 1;
            // Roundoff can make the recurrence underestimate the reduced residual.
            recompute_residual();
            rsold = dot(r, r, n);
            if (rsold <= tol2)
                return it + 1;
            std::copy_n(r.begin(), n, p.begin());
            continue;
        }
        const double beta = rsnew / rsold;
        for (int i = 0; i < n; ++i)
            p[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(i)] + beta * p[static_cast<std::size_t>(i)];
        rsold = rsnew;
    }
    throw std::runtime_error("ConstPotBO: CG failed to converge within max_iter");
}

void ConstPotBO::solve_(bool use_history)
{
    const int m = static_cast<int>(elec_atoms_.size());
    if (m == 0)
        return;

    // Per-group potential readout: applied for const-Ψ; const-Q entries are
    // overwritten with the solved response by the constraint solve.
    solved_psi_.assign(groups_.size(), 0.0);
    for (std::size_t g = 0; g < groups_.size(); ++g)
        solved_psi_[g] = groups_[g].const_charge ? 0.0 : potential_units_(groups_[g].psi);

    for (int i = 0; i < m; ++i)
        Q_[i] = psi_vec_[i] - b_[i];
    last_used_predictor_ = false;
    last_iters_ = 0;
    if (use_cg_())
    {
        auto& guess = cg_guess_;
        if (use_history && aspc_.predict(guess) && static_cast<int>(guess.size()) == m)
        {
            last_used_predictor_ = true;
        }
        else
        {
            guess.assign(m, 0.0);
        }
        last_iters_ = cg_solve_(A_, m, Q_, guess);
        Q_.swap(guess);
    }
    else
    {
        cholesky_solve(m, A_work_, Q_);
    }

    // ASPC predicts the unconstrained solution, before projection.
    if (use_history)
        aspc_record_ = Q_;

    // S lambda = t - D^T Q0. Only conq multipliers are group potentials.
    const int n = static_cast<int>(multipliers_.size());
    for (int e = 0; e < n; ++e)
        multipliers_[e] = constrained_.empty() ? neutrality_target_ : groups_[constrained_[e]].q_target;
    for (int i = 0; i < m; ++i)
    {
        if (column_[i] >= 0)
            multipliers_[column_[i]] -= Q_[i];
    }
    cholesky_solve(n, schur_, multipliers_);
    for (int e = 0; e < n; ++e)
    {
        if (!constrained_.empty())
            solved_psi_[constrained_[e]] = multipliers_[e];
        for (int i = 0; i < m; ++i)
            Q_[i] += responses_[e][i] * multipliers_[e];
    }

    // Preserve the raw residual, including the neutrality shift.
    // Fixed-charge group potentials already include their multipliers.
    const bool project = neutral_() && constrained_.empty();
    offset_ = residual_ = projected_error_ = 0.0;
    total_Q_.assign(groups_.size(), 0.0);
    for (int i = 0; i < m; ++i)
    {
        const int g = elec_group_[i];
        double Ax = 0.0;
        for (int j = 0; j < m; ++j)
            Ax += A_[static_cast<std::size_t>(i) * m + j] * Q_[j];
        const double error = Ax - (solved_psi_[g] - b_[i]);
        total_Q_[g] += Q_[i];
        if (!std::isfinite(error) || !std::isfinite(total_Q_[g]))
            throw std::runtime_error("ConstPotBO: nonfinite charge solution");
        cg_r_[i] = error;
        residual_ = std::max(residual_, std::abs(error));
        if (project)
            offset_ += error / m;
    }
    for (double error : cg_r_)
        projected_error_ = std::max(projected_error_, std::abs(error - offset_));
}

void ConstPotBO::write_charges_(cpu::Frame& frame) const
{
    auto q = frame.span(kAtom_charge);
    // Zero electrode charges first (only electrode sites we own).
    for (std::size_t a = 0; a < elec_atoms_.size(); ++a)
        q[elec_atoms_[a]] = static_cast<StorageReal>(Q_[a]);
}

void ConstPotBO::add_electrode_forces_(cpu::Frame& frame) const
{
    // Fixed-Q point-ion contribution only, using the RHS image sum.
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (std::size_t a = 0; a < elec_atoms_.size(); ++a)
    {
        const int i = elec_atoms_[a];
        fx[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][0]);
        fy[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][1]);
        fz[i] += static_cast<AccReal>(Q_[a] * ion_field_[a][2]);
    }
}

double ConstPotBO::matrix_condition() const
{
    const int m = static_cast<int>(elec_atoms_.size());
    if (m <= 0 || A_.empty())
        return 0.0;
    // Diagonal scale ratio, independent of the Cholesky workspace.
    double amin = A_[0];
    double amax = A_[0];
    for (int i = 0; i < m; ++i)
    {
        const double aii = A_[static_cast<std::size_t>(i) * m + i];
        amin = std::min(amin, aii);
        amax = std::max(amax, aii);
    }
    if (!(amin > 0.0))
        return 1e300;
    return amax / amin;
}

} // namespace ATV::cpu::md
