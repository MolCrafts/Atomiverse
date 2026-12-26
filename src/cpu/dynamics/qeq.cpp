/// @file cpu/dynamics/qeq.cpp
/// @brief QEq / fluctuating-charge equilibration (LAMMPS `fix qeq/point` twin).

#include "atomiverse/cpu/dynamics/qeq.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/qeq_pcg.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV {
namespace cpu {
namespace md {

namespace {
namespace pcg = ATV::internal::qeq;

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

double coupling(const cpu::Box& box, double dx, double dy, double dz,
                units::Conversion length, double cutoff_sq, double coulomb) {
    // Converting absolute positions first can round a translated
    // cutoff pair outside the inclusive boundary.
    box.min_image(dx, dy, dz);
    dx = length(dx);
    dy = length(dy);
    dz = length(dz);
    const double r_sq = dx * dx + dy * dy + dz * dz;
    if (!(r_sq > 0) || !std::isfinite(r_sq))
        throw std::runtime_error("QEq: coincident atoms or invalid distance");
    return r_sq > cutoff_sq ? 0.0 : coulomb / std::sqrt(r_sq);
}

} // namespace

QEq::QEq(double cutoff_in) : QEq(cutoff_in, 0.) {}

QEq::QEq(double cutoff_in, double target) : cutoff(cutoff_in), qtot(target) {
    if (!std::isfinite(qtot))
        throw std::invalid_argument("QEq: total charge must be finite");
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

void QEq::prepare_(const cpu::Frame& frame) {
    const std::size_t n = frame.nlocal();
    if (!n && qtot != 0.)
        throw std::invalid_argument("QEq: nonzero target on an empty frame");
    if (n && params_.empty())
        throw std::runtime_error(
            "QEq: register per-type parameters via set_type(type, chi, eta)");
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: cutoff must be > 0 [length]");
    if (!std::isfinite(qtot))
        throw std::invalid_argument("QEq: total charge must be finite");
    chi_i_.resize(n);
    eta_i_.resize(n);
    s_.resize(n);
    t_.resize(n);
    q_.reserve(n);
    if (n)
        collect_params_(frame);
}

void QEq::run(cpu::Frame& frame, std::string_view style) {
    const auto run_units = units::from_style(style);
    units::Conversion length, restore;
    if (units::needs_conversion(frame, style)) {
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto target = units::PhysicalUnits::from_style(style);
        length = units::Conversion(source.length(), target.length());
        restore = units::Conversion(target.charge(), source.charge());
    }
    coulomb_ = units::for_frame(run_units, frame).coulomb_constant();
    prepare_(frame);
    const std::size_t n = frame.nlocal();
    if (!periodic_solve_(frame, length)) {
        std::vector<double> factor(n * n);
        dense_solve_(frame, factor, length);
    }
    write_(frame, restore);
}

void QEq::build(const BuildContext& ctx) {
    coulomb_ = ctx.runtime.units.coulomb_constant();
    prepare_(ctx.frame);
    const std::size_t n = ctx.frame.nlocal();
    const auto* list = ctx.runtime.md.pair_list;
    bool sparse = ctx.runtime.mpi_size == 1 && list && list->cutoff >= cutoff;
    for (int d = 0; d < 3; ++d) {
        const double height = ctx.frame.box.face_height(d);
        if (height > 0 && height <= 2 * cutoff)
            sparse = false;
    }
    factor_.resize(sparse ? 0 : n * n);
    residual_.resize(sparse ? n : 0);
    direction_.resize(residual_.size());
    product_.resize(residual_.size());
    // A bounded cache, never a limit on coordination. Stream larger lists.
    if (sparse)
        edges_.reserve(64 * n);
}

void QEq::launch(const LaunchContext& ctx) {
    collect_params_(ctx.frame);
    if (factor_.empty() && ctx.frame.nlocal()) {
        sparse_solve_(ctx);
    } else {
        dense_solve_(ctx.frame, factor_);
    }
    write_(ctx.frame);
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

void QEq::dense_solve_(const cpu::Frame& frame, std::vector<double>& factor,
                       units::Conversion length) {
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
        factor[row + i] = eta_i_[i];
        for (int j = 0; j < i; ++j) {
            factor[row + j] =
                coupling(box, x[j] - double(x[i]), y[j] - double(y[i]),
                         z[j] - double(z[i]), length, rc_sq, coulomb_);
        }
    }
    cholesky_factor(n, factor);
    for (int i = 0; i < n; ++i)
        s_[i] = -chi_i_[i];
    std::fill(t_.begin(), t_.end(), -1.);
    cholesky_substitute(n, factor, s_);
    cholesky_substitute(n, factor, t_);
}

bool QEq::periodic_solve_(const cpu::Frame& frame, units::Conversion length) {
    const int n = frame.nlocal();
    const auto& box = frame.box;
    // A cutoff displacement spans at most cutoff / face_height in each
    // fractional coordinate, even in a skew cell. Three bins span the
    // whole axis without visiting a wrapped neighbor twice.
    // Bound the grid to four bins per atom even in a mostly empty box.
    const int limit = static_cast<int>(std::cbrt(4. * n));
    if (limit <= 3)
        return false;
    std::array<int, 3> bins;
    for (int d = 0; d < 3; ++d) {
        const double reach = length(box.face_height(d)) / cutoff;
        if (!(reach > 0))
            return false;
        bins[d] = std::max(
            3, static_cast<int>(std::min<double>(limit, reach * (1. - 1e-10))));
    }
    if (*std::max_element(bins.begin(), bins.end()) == 3)
        return false;

    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    std::vector<int> head(static_cast<size_t>(bins[0]) * bins[1] * bins[2], -1),
        next(n);
    std::vector<double> row_sum(n);
    std::vector<Edge> edges;
    edges.reserve(n);
    // The standalone Frame has no image rows. Insert each owner after
    // visiting earlier owners so that every unordered pair occurs once.
    for (int i = 0; i < n; ++i) {
        const auto s = box.to_fractional({x[i], y[i], z[i]});
        std::size_t neighbor[3][3];
        std::size_t stride = 1;
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(s[d]))
                throw std::runtime_error("QEq: nonfinite position");
            const int k =
                std::min(bins[d] - 1,
                         static_cast<int>((s[d] - std::floor(s[d])) * bins[d]));
            neighbor[d][0] = (k ? k - 1 : bins[d] - 1) * stride;
            neighbor[d][1] = k * stride;
            neighbor[d][2] = (k + 1 == bins[d] ? 0 : k + 1) * stride;
            stride *= bins[d];
        }
        for (auto a : neighbor[0])
            for (auto b : neighbor[1])
                for (auto c : neighbor[2])
                    for (int j = head[a + b + c]; j >= 0; j = next[j]) {
                        const double w =
                            coupling(box, x[j] - double(x[i]),
                                     y[j] - double(y[i]), z[j] - double(z[i]),
                                     length, cutoff * cutoff, coulomb_);
                        if (!w)
                            continue;
                        row_sum[i] += w;
                        row_sum[j] += w;
                        // Strict diagonal dominance certifies SPD. Keep a
                        // margin for conditioning, otherwise use Cholesky.
                        if (row_sum[i] > .9 * eta_i_[i]
                            || row_sum[j] > .9 * eta_i_[j])
                            return false;
                        edges.push_back({i, j, w});
                    }
        int& first = head[neighbor[0][1] + neighbor[1][1] + neighbor[2][1]];
        next[i] = first;
        first = i;
    }
    residual_.resize(n);
    direction_.resize(n);
    product_.resize(n);
    pcg_solve_(n, [&](auto add) {
        for (auto edge : edges)
            add(edge);
    });
    return true;
}

void QEq::sparse_solve_(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    const int n = f.nlocal();
    const auto* list = ctx.runtime.md.pair_list;
    if (!list || list->cutoff < cutoff || list->inum != n)
        throw std::runtime_error("QEq: rebuild with a covering half list");
    for (int d = 0; d < 3; ++d) {
        const double h = f.box.face_height(d);
        if (h > 0 && h <= 2 * cutoff)
            throw std::runtime_error(
                "QEq: rebuild after losing unique periodic images");
    }
    const ResolveView owners(ctx);
    const auto tag = f.span(kAtom_tag);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    auto walk = [&](auto visit) {
        list->for_each_pair([&](int i, int row) {
            const double dx = x[i] - x[row], dy = y[i] - y[row],
                         dz = z[i] - z[row];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0) || !std::isfinite(r2))
                throw std::runtime_error("QEq: invalid pair distance");
            if (r2 > cutoff * cutoff)
                return;
            const int j = row < n ? row : owners.resolve(tag[row]);
            if (j < 0 || j >= n || j == i)
                throw std::runtime_error("QEq: invalid image owner");
            visit(Edge{i, j, coulomb_ / std::sqrt(r2)});
        });
    };
    edges_.clear();
    const bool cache =
        static_cast<size_t>(list->total_pairs) <= edges_.capacity();
    if (cache)
        walk([&](Edge edge) { edges_.push_back(edge); });
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])
            || !std::isfinite(z[i]))
            throw std::runtime_error("QEq: nonfinite position");
    pcg_solve_(n, [&](auto add) {
        if (cache)
            for (auto edge : edges_)
                add(edge);
        else
            walk(add);
    });
}

void QEq::pcg_solve_(int n, const auto& for_each_edge) {
    Pair rho{};
    for (int i = 0; i < n; ++i) {
        s_[i] = t_[i] = 0;
        residual_[i] = {-chi_i_[i], -1};
        for (int d = 0; d < 2; ++d) {
            direction_[i][d] = residual_[i][d] / eta_i_[i];
            rho[d] += direction_[i][d] * residual_[i][d];
        }
    }
    auto multiply = [&] {
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 2; ++d)
                product_[i][d] = eta_i_[i] * direction_[i][d];
        auto add = [&](Edge edge) {
            const auto [i, j, w] = edge;
            for (int d = 0; d < 2; ++d) {
                product_[i][d] += w * direction_[j][d];
                product_[j][d] += w * direction_[i][d];
            }
        };
        for_each_edge(add);
    };
    const Pair initial = rho;
    auto active = [&](int d) {
        return rho[d] > pcg::residual_tol_sq * initial[d];
    };
    for (int iter = 0; iter < pcg::max_iterations && (active(0) || active(1));
         ++iter) {
        multiply();
        for (int d = 0; d < 2; ++d) {
            if (!active(d))
                continue;
            double curvature = 0;
            for (int i = 0; i < n; ++i)
                curvature += direction_[i][d] * product_[i][d];
            if (!(curvature > 0) || !std::isfinite(curvature))
                throw std::runtime_error(
                    "QEq: nonpositive or invalid curvature");
            const double alpha = rho[d] / curvature;
            auto& solution = d == 0 ? s_ : t_;
            double next = 0;
            for (int i = 0; i < n; ++i) {
                solution[i] += alpha * direction_[i][d];
                double& r = residual_[i][d];
                r -= alpha * product_[i][d];
                next += r * r / eta_i_[i];
            }
            const double beta = next / rho[d];
            for (int i = 0; i < n; ++i)
                direction_[i][d] =
                    residual_[i][d] / eta_i_[i] + beta * direction_[i][d];
            rho[d] = next;
        }
    }
    for (int i = 0; i < n; ++i)
        direction_[i] = {s_[i], t_[i]};
    multiply();
    Pair error{};
    for (int i = 0; i < n; ++i) {
        const Pair r = {product_[i][0] + chi_i_[i], product_[i][1] + 1};
        for (int d = 0; d < 2; ++d)
            error[d] += r[d] * r[d] / eta_i_[i];
    }
    for (int d = 0; d < 2; ++d)
        if (active(d) || !std::isfinite(error[d])
            || error[d] > pcg::recomputed_tol_sq * initial[d])
            throw std::runtime_error("QEq: failed residual check");
}

void QEq::write_(cpu::Frame& frame, units::Conversion restore) {
    const int n = frame.nlocal();
    q_.resize(n);
    if (n == 0) {
        energy_ = 0;
        return;
    }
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
        charge[i] = restore(q_[static_cast<std::size_t>(i)]);
}

} // namespace md
} // namespace cpu
} // namespace ATV
