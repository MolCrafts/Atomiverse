/// @file src/cpu/path/string_method.cpp
#include "atomiverse/cpu/path/string_method.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/path/internal/string_band.h"

namespace ATV::cpu::path
{
using ATV::path::internal::CompensatedSum;

namespace
{
// Independent partial sums overlap the latency of compensated addition.
// Keep the low parts when combining lanes, including for cancelling forces.
double sum_rows(int count, const auto& term)
{
    CompensatedSum a{};
    CompensatedSum b{};
    CompensatedSum c{};
    CompensatedSum d{};
    int j = 0;
    for (; j <= count - 4; j += 4)
    {
        a += term(j);
        b += term(j + 1);
        c += term(j + 2);
        d += term(j + 3);
    }
    for (; j < count; ++j)
        a += term(j);
    return ((a + b) + (c + d)).high;
}
} // namespace

namespace internal
{
void validate_string(int n_images, double step, BigInt max_iter, double f_tol)
{
    if (n_images < 3)
        throw std::invalid_argument("StringMethod: n_images >= 3");
    if (!std::isfinite(step) || step <= 0)
        throw std::invalid_argument("StringMethod: finite step > 0");
    if (max_iter < 1 || !std::isfinite(f_tol) || f_tol < 0)
        throw std::invalid_argument("StringMethod: max_iter >= 1 and finite f_tol >= 0");
}

void validate_endpoints(const Frame& start, const Frame& end, bool allow_fixed)
{
    const int n = start.nlocal();
    if (n <= 0 || n != end.nlocal() || n > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("StringMethod needs matching nonempty endpoints");
    for (const auto* f : {&start, &end})
    {
        for (auto key : kPosition)
        {
            const auto values = f->span(key);
            for (int a = 0; a < n; ++a)
            {
                if (!std::isfinite(values[a]))
                    throw std::invalid_argument("StringMethod requires finite coordinates");
            }
        }
        if (!allow_fixed && cpu::minimizer::internal::mobile_count(*f, false))
            throw std::invalid_argument("StringMethod: atoms.fixed is not supported");
    }
}
} // namespace internal

StringMethod::StringMethod(int n_images, double step, BigInt max_iter, double f_tol)
    : n_images_(n_images), step_(step), max_iter_(max_iter), f_tol_(f_tol)
{
    internal::validate_string(n_images, step, max_iter, f_tol);
}

void StringMethod::set_convergence(double f_tol)
{
    internal::validate_string(n_images_, step_, max_iter_, f_tol);
    f_tol_ = f_tol;
}

void StringMethod::set_max_iter(BigInt max_iter)
{
    internal::validate_string(n_images_, step_, max_iter, f_tol_);
    max_iter_ = max_iter;
}

void StringMethod::install_defaults()
{
    StaticForces::install_defaults();
    if (!has_convergence_criterion())
        add_criterion(AllReplicasConverged{});
}

std::vector<double> StringMethod::projected_force(int i) const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    return band_.projected_force(i);
}

std::vector<double> internal::StringBand::projected_force(int i) const
{
    if (i < 1 || static_cast<size_t>(i) > projections_.size())
        throw std::out_of_range("StringMethod: expected interior image");
    return projections_[i - 1];
}

double StringMethod::max_energy() const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    double result = std::numeric_limits<double>::lowest();
    for (const auto& image : images_)
        result = std::max(result, static_cast<double>(image.meta.get(kEnergy)));
    return result;
}

double StringMethod::energy(int i) const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    return images_.at(static_cast<size_t>(i)).meta.get(kEnergy);
}

void StringMethod::image(int i, cpu::Frame& out) const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    out = images_.at(static_cast<size_t>(i));
}

void internal::StringBand::redistribute(std::vector<Frame>& images, const cpu::internal::BandRows& rows)
{
    const int N = static_cast<int>(images.size());
    auto& s = arc_;
    const int n = rows.size();
    CompensatedSum length{};
    for (int i = 1; i < N; ++i)
    {
        const auto& cur = evolved_[i];
        const auto& prev = evolved_[i - 1];
        const double d2 = sum_rows(n, [&](int a) {
            const double dx = cur[a] - prev[a];
            const double dy = cur[n + a] - prev[n + a];
            const double dz = cur[2 * n + a] - prev[2 * n + a];
            return std::fma(dz, dz, std::fma(dy, dy, std::fma(dx, dx, 0.0)));
        });
        length += std::sqrt(d2);
        s[i] = length.high;
    }
    const double L = s.back();
    if (!std::isfinite(L))
        throw std::runtime_error("StringMethod: nonfinite arc length");
    size_t j = 0;
    for (int i = 1; i < N - 1; ++i)
    {
        const double target = L * (static_cast<double>(i) / (N - 1));
        while (j + 1 < s.size() && s[j + 1] < target)
            ++j;
        const double s0 = s[j];
        const double s1 = s[j + 1];
        const double t = (s1 > s0) ? (target - s0) / (s1 - s0) : 0.0;
        // On a collapsed band keep the evolved positions.
        const auto& left = evolved_[L > 0 ? j : static_cast<size_t>(i)];
        const auto& right = evolved_[j + 1];
        int offset = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto out = images[i].span(key);
            for (int a = 0; a < n; ++a)
                out[rows[a]] = std::fma(1 - t, left[offset + a], t * right[offset + a]);
            offset += n;
        }
    }
}

void StringMethod::evaluate_band_()
{
    for (auto& image : images_)
        evaluate(image);
}

double internal::string_chord(const cpu::internal::BandRows& rows, Positions prev, Positions next,
                              std::vector<double>& tau)
{
    const int n = rows.size();
    const auto [next_x, next_y, next_z] = next;
    const auto [prev_x, prev_y, prev_z] = prev;
    return sum_rows(n, [&](int j) {
        const size_t a = rows[j];
        const double tx = next_x[a] - prev_x[a];
        const double ty = next_y[a] - prev_y[a];
        const double tz = next_z[a] - prev_z[a];
        tau[3 * a] = tx;
        tau[3 * a + 1] = ty;
        tau[3 * a + 2] = tz;
        return std::fma(tz, tz, std::fma(ty, ty, std::fma(tx, tx, 0.0)));
    });
}

double internal::project_normal(const cpu::internal::BandRows& rows, Forces force, double chord2,
                                std::vector<double>& tau)
{
    const int n = rows.size();
    const auto [force_fx, force_fy, force_fz] = force;
    const double dot = sum_rows(n, [&](int j) {
        const size_t a = rows[j];
        return std::fma(force_fz[a], tau[3 * a + 2],
                        std::fma(force_fy[a], tau[3 * a + 1], std::fma(force_fx[a], tau[3 * a], 0.0)));
    });
    const double fdot = chord2 > 0 ? dot / chord2 : 0;
    double fperp2 = 0;
    for (int j = 0; j < n; ++j)
    {
        const size_t a = rows[j];
        const double fpx = std::fma(-fdot, tau[3 * a + 0], force_fx[a]);
        const double fpy = std::fma(-fdot, tau[3 * a + 1], force_fy[a]);
        const double fpz = std::fma(-fdot, tau[3 * a + 2], force_fz[a]);
        fperp2 += std::fma(fpz, fpz, std::fma(fpy, fpy, std::fma(fpx, fpx, 0.0)));
        tau[3 * a] = fpx;
        tau[3 * a + 1] = fpy;
        tau[3 * a + 2] = fpz;
    }
    return std::sqrt(fperp2);
}

void internal::StringBand::project(const std::vector<Frame>& images, const cpu::internal::BandRows& rows, double step,
                                   double f_tol, ConvergenceMetrics& metrics)
{
    const int N = static_cast<int>(images.size());
    double max_fperp = 0;
    int below = 0;
    // Frame::block binds resolution state even on a const lookup. Resolve
    // the columns once before workers read the same image.
    const int n = rows.size();
    for (int i = 0; i < N; ++i)
    {
        const auto& image = images[i];
        positions_[i] = {image.span(kAtom_x).data(), image.span(kAtom_y).data(), image.span(kAtom_z).data()};
        forces_[i] = {image.span(kAtom_fx).data(), image.span(kAtom_fy).data(), image.span(kAtom_fz).data()};
    }
    bool invalid = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : max_fperp) reduction(+ : below)                              \
    reduction(|| : invalid) if (images.size() * n >= 16384)
#endif
    for (int i = 1; i < N - 1; ++i)
    {
        auto& tau = projections_[i - 1];
        const double chord2 = string_chord(rows, positions_[i - 1], positions_[i + 1], tau);
        const double tnorm = std::sqrt(chord2);
        const double norm = project_normal(rows, forces_[i], chord2, tau);
        const auto [pos_x, pos_y, pos_z] = positions_[i];
        if (!std::isfinite(norm) || !std::isfinite(tnorm))
            invalid = true;
        max_fperp = std::max(max_fperp, norm);
        below += static_cast<int>(norm < f_tol);
        // Bound a steep step to half the local spacing (a quarter chord).
        const double scale = norm > 0 && tnorm > 0 ? std::min(step, 0.25 * tnorm / norm) : step;
        for (int j = 0; j < n; ++j)
        {
            const size_t a = rows[j];
            evolved_[i][j] = std::fma(scale, tau[3 * a], pos_x[a]);
            evolved_[i][n + j] = std::fma(scale, tau[3 * a + 1], pos_y[a]);
            evolved_[i][2 * n + j] = std::fma(scale, tau[3 * a + 2], pos_z[a]);
        }
    }
    if (invalid)
        throw std::runtime_error("StringMethod: nonfinite projected update");
    metrics.max_force = max_fperp;
    metrics.replicas_converged = static_cast<double>(below) / (N - 2);
}

void internal::StringBand::prepare(const std::vector<Frame>& images, const cpu::internal::BandRows& rows,
                                   bool copy_interior)
{
    const int n = rows.size();
    const int count = static_cast<int>(images.size());
    // Redistribution needs only the evolved coordinates, never a second
    // copy of the topology and all other Frame columns.
    positions_.resize(count);
    forces_.resize(count);
    evolved_.resize(count);
    for (auto& xyz : evolved_)
        xyz.resize(size_t{3} * n);
    for (int i = 0; i < count; ++i)
    {
        if (!copy_interior && i > 0 && i < count - 1)
            continue;
        auto out = evolved_[i].begin();
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto values = images[i].span(key);
            for (int j = 0; j < n; ++j)
                *out++ = values[rows[j]];
        }
    }
    arc_.assign(count, 0.);
    projections_.resize(count - 2);
    for (auto& values : projections_)
        values.assign(size_t{3} * images.front().nlocal(), 0.);
}

BigInt StringMethod::run(const cpu::Frame& start, const cpu::Frame& end)
{
    ready_ = false;
    internal::validate_endpoints(start, end, true);
    rows_.build(start, end, has_neighbor_list());
    images_.assign(n_images_, start);
    images_.back() = end;
    for (int i = 1; i < n_images_ - 1; ++i)
        rows_.interpolate(images_[i], start, end, static_cast<double>(i) / (n_images_ - 1));
    band_.prepare(images_, rows_, false);
    Session session(*this, start);
    BigInt updates = 0;
    while (updates < max_iter_)
    {
        evaluate_band_();
        band_.project(images_, rows_, step_, f_tol_, metrics());
        band_.redistribute(images_, rows_);
        // Criteria that read a Frame see the highest image.
        const auto top = std::ranges::max_element(images_, {}, [](const Frame& f) { return f.meta.get(kEnergy); });
        metrics().energy = top->meta.get(kEnergy);
        if (judge(updates++, *top) != Verdict::Continue)
            break;
    }
    evaluate_band_();
    session.close();
    ready_ = true;
    return updates;
}

} // namespace ATV::cpu::path
