/// @file cpu/dynamics/qeq.cpp
/// @brief QEq / fluctuating-charge equilibration.

#include "atomiverse/cpu/dynamics/qeq.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/qeq_pcg.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::md
{

namespace
{
namespace pcg = ATV::internal::qeq;

/// Dense symmetric positive-definite solve via Cholesky (row-major), the
/// same private per-TU pattern as the const-potential electrode solvers.
/// A is overwritten with L (lower).
void cholesky_factor(int n, std::vector<double>& A)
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
                if (!(s > 0.0) || !std::isfinite(s))
                {
                    throw std::runtime_error("QEq: hardness matrix not SPD (Cholesky); eta too "
                                             "small vs 1/r coupling");
                }
                A[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
            }
            else
            {
                A[static_cast<std::size_t>(i) * n + j] = s / A[static_cast<std::size_t>(j) * n + j];
            }
        }
    }
}

/// Forward/back substitution reusing an already-computed factor L in A.
void cholesky_substitute(int n, const std::vector<double>& L, std::vector<double>& x)
{
    for (int i = 0; i < n; ++i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= L[static_cast<std::size_t>(i) * n + k] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= L[static_cast<std::size_t>(k) * n + i] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * n + i];
    }
}

double coupling(double r_sq, double cutoff_sq, double coulomb)
{
    if (!(r_sq > 0) || !std::isfinite(r_sq))
        throw std::runtime_error("QEq: coincident atoms or invalid distance");
    return r_sq > cutoff_sq ? 0.0 : coulomb / std::sqrt(r_sq);
}

void require_finite_positions(const cpu::Frame& frame)
{
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const StorageReal* q = frame.span(key);
        if (!std::all_of(q, q + frame.nlocal(), [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("QEq: nonfinite position");
    }
}

} // namespace

QEq::QEq(double cutoff) : QEq(cutoff, 0.0) {}

QEq::QEq(double cutoff, double qtot) : cutoff_(cutoff), qtot_(qtot)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: cutoff must be finite and > 0 [length]");
    set_total_charge(qtot);
}

void QEq::set_total_charge(double qtot)
{
    if (!std::isfinite(qtot))
        throw std::invalid_argument("QEq: qtot must be finite [charge]");
    qtot_ = qtot;
}

void QEq::set_type(int type, double chi, double eta)
{
    if (!std::isfinite(chi))
        throw std::invalid_argument("QEq: chi must be finite");
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("QEq: eta must be > 0 [energy/charge²]");
    for (auto& p : params_)
    {
        if (p.type == type)
        {
            p.chi = chi;
            p.eta = eta;
            return;
        }
    }
    params_.push_back(TypeParam{type, chi, eta});
}

void QEq::prepare_(const cpu::Frame& frame)
{
    const std::size_t n = frame.nlocal();
    if (!n && qtot_ != 0.)
        throw std::invalid_argument("QEq: nonzero target on an empty frame");
    if (n && params_.empty())
        throw std::runtime_error("QEq: register per-type parameters via set_type(type, chi, eta)");
    chi_i_.resize(n);
    eta_i_.resize(n);
    s_.resize(n);
    t_.resize(n);
    residual_.resize(n);
    direction_.resize(n);
    product_.resize(n);
    q_.reserve(n);
    if (n)
        collect_params_(frame);
}

void QEq::run(cpu::Frame& frame, std::string_view style)
{
    const auto run_units = units::from_style(style);
    units::Conversion length;
    units::Conversion restore;
    if (units::needs_conversion(frame, style))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto target = units::PhysicalUnits::from_style(style);
        length = units::Conversion(source.length(), target.length());
        restore = units::Conversion(target.charge(), source.charge());
    }
    coulomb_ = units::for_frame(run_units, frame).coulomb_constant();
    prepare_(frame);
    if (frame.nlocal() > 0)
    {
        collect_edges_(frame, length);
        constexpr int kDirect = 16; // Cholesky is exact and as fast for a molecule.
        if (frame.nlocal() > kDirect && diagonally_dominant_())
        {
            pcg_solve_([&](auto add) { std::ranges::for_each(edges_, add); });
        }
        else
        {
            dense_solve_();
        }
    }
    write_(frame, restore);
}

void QEq::build(const BuildContext& ctx)
{
    coulomb_ = ctx.runtime.units.coulomb_constant();
    prepare_(ctx.frame);
    // A bounded cache, never a limit on coordination. Stream larger lists.
    edges_.clear();
    edges_.reserve(64 * static_cast<std::size_t>(ctx.frame.nlocal()));
}

void QEq::launch(const LaunchContext& ctx)
{
    collect_params_(ctx.frame);
    const int n = ctx.frame.nlocal();
    const NearestPairs pairs(ctx, NeighborListMode::Half, cutoff_, "QEq");
    require_finite_positions(ctx.frame);
    const auto walk = [&](auto visit) {
        for (int i = 0; i < n; ++i)
        {
            pairs.for_each(i, [&](int j, double, double, double, double r2) {
                visit(Edge{i, j, coupling(r2, cutoff_ * cutoff_, coulomb_)});
            });
        }
    };
    if (static_cast<std::size_t>(pairs.list().total_pairs) <= edges_.capacity())
    {
        edges_.clear();
        walk([&](Edge edge) { edges_.push_back(edge); });
        pcg_solve_([&](auto add) { std::ranges::for_each(edges_, add); });
    }
    else
    {
        pcg_solve_(walk);
    }
    write_(ctx.frame);
    ChargePacker::forward(ctx);
}

double QEq::net_charge() const
{
    double s = 0.0;
    for (double qi : q_)
        s += qi;
    return s;
}

void QEq::collect_params_(const cpu::Frame& frame)
{
    const int n = frame.nlocal();
    auto type = frame.span(kAtom_type);
    if (static_cast<std::size_t>(n) != chi_i_.size())
        throw std::runtime_error("QEq: rebuild after changing the atom count");
    for (int i = 0; i < n; ++i)
    {
        const int ti = static_cast<int>(type[i]);
        const TypeParam* found = nullptr;
        for (const auto& p : params_)
        {
            if (p.type == ti)
            {
                found = &p;
                break;
            }
        }
        if (!found)
        {
            throw std::runtime_error("QEq: no set_type parameters for atom type " + std::to_string(ti) +
                                     " (no fallback)");
        }
        chi_i_[static_cast<std::size_t>(i)] = found->chi;
        eta_i_[static_cast<std::size_t>(i)] = found->eta;
    }
}

void QEq::dense_solve_()
{
    iterations_ = {};
    const std::size_t n = s_.size();
    std::vector<double> factor(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        factor[i * n + i] = eta_i_[i];
        s_[i] = -chi_i_[i];
        t_[i] = -1.0;
    }
    for (const auto [i, j, w] : edges_)
        factor[static_cast<std::size_t>(std::max(i, j)) * n + std::min(i, j)] = w;
    cholesky_factor(static_cast<int>(n), factor);
    cholesky_substitute(static_cast<int>(n), factor, s_);
    cholesky_substitute(static_cast<int>(n), factor, t_);
}

void QEq::collect_edges_(const cpu::Frame& frame, units::Conversion length)
{
    require_finite_positions(frame);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const int n = frame.nlocal();
    double reach = length.inverse(cutoff_);
    // No nearest image is farther than half the sum of the cell vectors.
    if (std::ranges::all_of(frame.box.periodic(), [](bool p) { return p; }))
    {
        double sum = 0;
        for (const Vec3& e : {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}})
            sum += frame.box.to_cartesian(e).norm();
        reach = std::min(reach, 0.5 * sum);
    }
    // The list only selects candidates. Rounding of the positions and of the
    // unit conversion must not lose a pair at the inclusive cutoff.
    double extent = reach;
    for (int i = 0; i < n; ++i)
        extent = std::max<double>({extent, std::abs(x[i]), std::abs(y[i]), std::abs(z[i])});
    reach += 16 * std::numeric_limits<StorageReal>::epsilon() * extent;

    FramePairs list(frame, reach, NeighborListMode::Half);
    const auto context = list.context();
    const NearestPairs pairs(context, NeighborListMode::Half, reach, "QEq");
    edges_.clear();
    for (int i = 0; i < n; ++i)
    {
        pairs.for_each(i, [&](int j, double, double, double, double) {
            // Convert the displacement. Converted positions can round a
            // translated pair outside the cutoff.
            double dx = x[j] - x[i];
            double dy = y[j] - y[i];
            double dz = z[j] - z[i];
            frame.box.min_image(dx, dy, dz);
            const Vec3 d{length(dx), length(dy), length(dz)};
            const double w = coupling(d.norm_squared(), cutoff_ * cutoff_, coulomb_);
            if (w != 0.0)
                edges_.push_back({i, j, w});
        });
    }
}

bool QEq::diagonally_dominant_() const
{
    std::vector<double> row_sum(eta_i_.size());
    for (const auto [i, j, w] : edges_)
    {
        row_sum[i] += w;
        row_sum[j] += w;
    }
    // Strict dominance certifies a positive definite matrix. Keep a margin for conditioning.
    for (std::size_t i = 0; i < row_sum.size(); ++i)
    {
        if (row_sum[i] > .9 * eta_i_[i])
            return false;
    }
    return true;
}

void QEq::pcg_solve_(const auto& for_each_edge)
{
    const int n = static_cast<int>(s_.size());
    iterations_ = {};
    Pair rho{};
    for (int i = 0; i < n; ++i)
    {
        s_[i] = t_[i] = 0;
        residual_[i] = {-chi_i_[i], -1};
        for (int d = 0; d < 2; ++d)
        {
            direction_[i][d] = residual_[i][d] / eta_i_[i];
            rho[d] += direction_[i][d] * residual_[i][d];
        }
    }
    auto multiply = [&] {
        for (int i = 0; i < n; ++i)
        {
            for (int d = 0; d < 2; ++d)
                product_[i][d] = eta_i_[i] * direction_[i][d];
        }
        auto add = [&](Edge edge) {
            const auto [i, j, w] = edge;
            for (int d = 0; d < 2; ++d)
            {
                product_[i][d] += w * direction_[j][d];
                product_[j][d] += w * direction_[i][d];
            }
        };
        for_each_edge(add);
    };
    const Pair initial = rho;
    auto active = [&](int d) { return rho[d] > pcg::residual_tol_sq * initial[d]; };
    for (int iter = 0; iter < pcg::max_iterations && (active(0) || active(1)); ++iter)
    {
        multiply();
        for (int d = 0; d < 2; ++d)
        {
            if (!active(d))
                continue;
            double curvature = 0;
            for (int i = 0; i < n; ++i)
                curvature += direction_[i][d] * product_[i][d];
            if (!(curvature > 0) || !std::isfinite(curvature))
                throw std::runtime_error("QEq: nonpositive or invalid curvature");
            const double alpha = rho[d] / curvature;
            auto& solution = d == 0 ? s_ : t_;
            double next = 0;
            for (int i = 0; i < n; ++i)
            {
                solution[i] += alpha * direction_[i][d];
                double& r = residual_[i][d];
                r -= alpha * product_[i][d];
                next += r * r / eta_i_[i];
            }
            const double beta = next / rho[d];
            for (int i = 0; i < n; ++i)
                direction_[i][d] = residual_[i][d] / eta_i_[i] + beta * direction_[i][d];
            rho[d] = next;
            ++iterations_[d];
        }
    }
    for (int i = 0; i < n; ++i)
        direction_[i] = {s_[i], t_[i]};
    multiply();
    Pair error{};
    for (int i = 0; i < n; ++i)
    {
        const Pair r = {product_[i][0] + chi_i_[i], product_[i][1] + 1};
        for (int d = 0; d < 2; ++d)
            error[d] += r[d] * r[d] / eta_i_[i];
    }
    for (int d = 0; d < 2; ++d)
    {
        if (active(d) || !std::isfinite(error[d]) || error[d] > pcg::recomputed_tol_sq * initial[d])
            throw std::runtime_error("QEq: failed residual check");
    }
}

void QEq::write_(cpu::Frame& frame, units::Conversion restore)
{
    const int n = frame.nlocal();
    q_.resize(n);
    if (n == 0)
    {
        iterations_ = {};
        energy_ = 0;
        return;
    }
    double s_sum = 0.0;
    double t_sum = 0.0;
    for (int i = 0; i < n; ++i)
    {
        s_sum += s_[i];
        t_sum += t_[i];
    }
    // For SPD H the denominator is -1ᵀ H⁻¹ 1 < 0 in every unit style.
    if (!(t_sum < 0) || !std::isfinite(t_sum))
        throw std::runtime_error("QEq: invalid charge constraint denominator");
    const double u = (s_sum - qtot_) / t_sum;
    double chi_q = 0.0;
    for (int i = 0; i < n; ++i)
    {
        q_[i] = s_[i] - u * t_[i];
        chi_q += chi_i_[i] * q_[i];
    }
    // Hq = -χ + u1, so the objective needs no second matrix traversal.
    const double objective = 0.5 * (chi_q + u * qtot_);
    if (!std::isfinite(objective))
        throw std::runtime_error("QEq: nonfinite solution");
    energy_ = objective;

    auto charge = frame.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
        charge[i] = restore(q_[static_cast<std::size_t>(i)]);
}

} // namespace ATV::cpu::md
