/// @file cpu/dynamics/qeq.cpp
/// @brief QEq / fluctuating-charge equilibration (LAMMPS `fix qeq/point` twin).

#include "atomiverse/cpu/dynamics/qeq.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV {
namespace cpu {
namespace md {

namespace {

/// Dense symmetric positive-definite solve via Cholesky (row-major), the
/// same private per-TU pattern as the const-potential electrode solvers.
/// A is overwritten with L (lower).
void cholesky_factor(int n, std::vector<double>& A) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[static_cast<std::size_t>(i) * n + k]
                     * A[static_cast<std::size_t>(j) * n + k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s))
                    throw std::runtime_error(
                        "QEq: hardness matrix not SPD (Cholesky); eta too "
                        "small vs 1/r coupling");
                A[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
            } else {
                A[static_cast<std::size_t>(i) * n + j] =
                    s / A[static_cast<std::size_t>(j) * n + j];
            }
        }
    }
}

/// Forward/back substitution reusing an already-computed factor L in A.
void cholesky_substitute(int n, const std::vector<double>& L,
                         std::vector<double>& x) {
    for (int i = 0; i < n; ++i) {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= L[static_cast<std::size_t>(i) * n + k]
                 * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] =
            s / L[static_cast<std::size_t>(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= L[static_cast<std::size_t>(k) * n + i]
                 * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] =
            s / L[static_cast<std::size_t>(i) * n + i];
    }
}

} // namespace

QEq::QEq(double cutoff_in) : cutoff(cutoff_in) {
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: cutoff must be > 0 [length]");
}

QEq& QEq::set_type(int type, double chi, double eta) & {
    if (!std::isfinite(chi))
        throw std::invalid_argument("QEq: chi must be finite");
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("QEq: eta must be > 0 [energy/charge²]");
    for (auto& p : params_) {
        if (p.type == type) {
            p.chi = chi;
            p.eta = eta;
            return *this;
        }
    }
    params_.push_back(TypeParam{type, chi, eta});
    return *this;
}

QEq QEq::set_type(int type, double chi, double eta) && {
    set_type(type, chi, eta);
    return std::move(*this);
}

void QEq::build(const BuildContext& ctx) {
    coulomb_ = ctx.runtime.units.coulomb_constant();
    if (params_.empty())
        throw std::runtime_error(
            "QEq: register per-type parameters via set_type(type, chi, eta)");
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: cutoff must be > 0 [length]");
    if (!std::isfinite(qtot))
        throw std::invalid_argument("QEq: total charge must be finite");
    const std::size_t n = ctx.frame.nlocal();
    chi_i_.resize(n);
    eta_i_.resize(n);
    s_.resize(n);
    t_.resize(n);
    q_.reserve(n);
    factor_.resize(n * n);
    collect_params_(ctx.frame);
}

void QEq::launch(const LaunchContext& ctx) {
    collect_params_(ctx.frame);
    build_matrix_(ctx.frame);
    solve_and_write_(ctx.frame);
    ChargePacker::forward(ctx);
}

void QEq::destroy(const DestroyContext&) {
    // Keep the last charges and objective readable after teardown.
    factor_.clear();
    factor_.shrink_to_fit();
}

double QEq::net_charge() const {
    double s = 0.0;
    for (double qi : q_)
        s += qi;
    return s;
}

void QEq::collect_params_(const cpu::Frame& frame) {
    const int n = frame.nlocal();
    auto type = frame.span(kAtom_type);
    if (static_cast<std::size_t>(n) != chi_i_.size())
        throw std::runtime_error("QEq: rebuild after changing the atom count");
    for (int i = 0; i < n; ++i) {
        const int ti = static_cast<int>(type[i]);
        const TypeParam* found = nullptr;
        for (const auto& p : params_) {
            if (p.type == ti) {
                found = &p;
                break;
            }
        }
        if (!found)
            throw std::runtime_error(
                "QEq: no set_type parameters for atom type "
                + std::to_string(ti) + " (no fallback)");
        chi_i_[static_cast<std::size_t>(i)] = found->chi;
        eta_i_[static_cast<std::size_t>(i)] = found->eta;
    }
}

void QEq::build_matrix_(const cpu::Frame& frame) {
    const int n = frame.nlocal();
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    const cpu::Box& box = frame.box;
    const double rc_sq = cutoff * cutoff;

    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])
            || !std::isfinite(z[i]))
            throw std::runtime_error("QEq: nonfinite position");
        const auto row = static_cast<std::size_t>(i) * n;
        factor_[row + i] = eta_i_[i];
        for (int j = 0; j < i; ++j) {
            double dx = static_cast<double>(x[j]) - static_cast<double>(x[i]);
            double dy = static_cast<double>(y[j]) - static_cast<double>(y[i]);
            double dz = static_cast<double>(z[j]) - static_cast<double>(z[i]);
            box.min_image(dx, dy, dz);
            const double r_sq = dx * dx + dy * dy + dz * dz;
            if (!(r_sq > 0) || !std::isfinite(r_sq))
                throw std::runtime_error(
                    "QEq: coincident atoms or invalid distance");
            factor_[row + j] = r_sq > rc_sq ? 0.0 : coulomb_ / std::sqrt(r_sq);
        }
    }
}

void QEq::solve_and_write_(cpu::Frame& frame) {
    const int n = frame.nlocal();
    if (n == 0) {
        q_.clear();
        energy_ = 0.0;
        return;
    }

    // Factor once (H overwritten with L), substitute the two RHS:
    //   H s = -chi,  H t = -1  →  q = s − ((Σs − qtot)/Σt)·t.
    cholesky_factor(n, factor_);
    q_.resize(static_cast<std::size_t>(n)); // capacity reserved at build
    for (int i = 0; i < n; ++i)
        s_[i] = -chi_i_[i];
    std::fill(t_.begin(), t_.end(), -1.0);
    cholesky_substitute(n, factor_, s_);
    cholesky_substitute(n, factor_, t_);

    double s_sum = 0.0;
    double t_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        s_sum += s_[i];
        t_sum += t_[i];
    }
    // For SPD H the denominator is -1ᵀ H⁻¹ 1 < 0 in every unit style.
    if (!(t_sum < 0) || !std::isfinite(t_sum))
        throw std::runtime_error("QEq: invalid charge constraint denominator");
    const double u = (s_sum - qtot) / t_sum;
    double chi_q = 0.0;
    for (int i = 0; i < n; ++i) {
        q_[i] = s_[i] - u * t_[i];
        chi_q += chi_i_[i] * q_[i];
    }
    // Hq = -χ + u1, so the objective needs no second matrix traversal.
    const double objective = 0.5 * (chi_q + u * qtot);
    if (!std::isfinite(objective))
        throw std::runtime_error("QEq: nonfinite solution");
    energy_ = objective;

    auto charge = frame.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
        charge[i] = q_[static_cast<std::size_t>(i)];
}

} // namespace md
} // namespace cpu
} // namespace ATV
