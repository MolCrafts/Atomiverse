#include "atomiverse/cpu/potentials/periodic_fmm.h"
#include "atomiverse/cpu/longrange/multipole_expansion.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <numbers>

namespace ATV::cpu {
namespace {
using C = std::complex<double>;
using Point = std::array<double, 3>;
using ATV::longrange::solid_index;
using ATV::longrange::solid_ncoef;
constexpr double pi = std::numbers::pi;
constexpr int a[] = {0, 1, 2, 0, 0, 1}, b[] = {0, 1, 2, 1, 2, 2};
double sign(int m) { return m % 2 ? -1. : 1.; }

// All factorial-scaled regular harmonics in one triangular recurrence.
void regular(int p, Point r, C* out) {
    const C xy(r[0], r[1]);
    double rr = std::norm(xy) + r[2] * r[2];
    out[0] = 1;
    for (int n = 1; n <= p; ++n) {
        for (int m = 0; m <= n; ++m) {
            C v;
            if (m == n)
                v = xy * out[solid_index(n - 1, m - 1)] / (2. * n);
            else {
                v = (2 * n - 1) * r[2] * out[solid_index(n - 1, m)];
                if (m < n - 1)
                    v -= rr * out[solid_index(n - 2, m)];
                v /= n * n - m * m;
            }
            out[solid_index(n, m)] = v;
            if (m)
                out[solid_index(n, -m)] = sign(m) * std::conj(v);
        }
    }
}

std::array<C, 3> gradient(const C* r, int n, int m) {
    auto get = [&](int k) {
        return std::abs(k) < n ? r[solid_index(n - 1, k)] : C{};
    };
    return {.5 * (get(m - 1) - get(m + 1)),
            C(0, .5) * (get(m - 1) + get(m + 1)), get(m)};
}

// Lower regularized gamma via its positive series when Q-1 loses digits.
double lower(double s, double x) {
    double term = 1, sum = 1;
    for (int i = 1; term > 1e-17 * sum; ++i) {
        term *= x / (s + i);
        sum += term;
    }
    return sum * std::exp(s * std::log(x) - x - std::lgamma(s + 1));
}
} // namespace

PeriodicFMM::PeriodicFMM(int order, int shells, Point special)
    : p_(order), shells_(shells) {
    if (p_ < 8 || p_ > 36 || shells_ < 2 || shells_ > 6)
        throw std::invalid_argument(
            "PeriodicFMM: use order 8..36 and shells 2..6");
    for (double s : special)
        if (!std::isfinite(s))
            throw std::invalid_argument(
                "PeriodicFMM: provide finite special scales");
    special_.s12 = special[0];
    special_.s13 = special[1];
    special_.s14 = special[2];
}

void PeriodicFMM::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    count_ = f.nlocal();
    if (ctx.runtime.mpi_size != 1 || !f.box.is_orthorhombic() || count_ < 1)
        throw std::invalid_argument(
            "PeriodicFMM: use one rank and a nonempty orthorhombic cell");
    for (int d = 0; d < 3; ++d) {
        box_[d] = f.box.cell()(d, d);
        if (!f.box.periodic()[d] || !(box_[d] > 0) || !std::isfinite(box_[d]))
            throw std::invalid_argument(
                "PeriodicFMM: set three finite periodic lengths");
    }
    const double length = *std::min_element(box_.begin(), box_.end());
    if (*std::max_element(box_.begin(), box_.end()) > 1.5 * length)
        throw std::invalid_argument(
            "PeriodicFMM: aspect ratio must be at most 1.5");
    special_.rebuild(f, count_);
    if (special_.active() && special_.tag_to_owner.size() != size_t(count_))
        throw std::invalid_argument("PeriodicFMM: provide unique tags");
    if (special_.active()) {
        const TagInt* tags = f.span(kAtom_tag);
        tags_.assign(tags, tags + count_);
    }
    positions_.resize(count_);
    forces_.resize(count_);
    const int size = solid_ncoef(p_);
    lattice_.assign(size, {});
    local_.resize(size);
    moments_.resize(size);
    basis_.resize(size);
    // Work in units of the shortest side. The split is held fixed under strain.
    const double alpha = 1.6,
                 vol = box_[0] * box_[1] * box_[2] / (length * length * length);
    for (bool reciprocal : {false, true}) {
        const int limit = reciprocal ? 9 : std::max(shells_, 6);
        for (int i = -limit; i <= limit; ++i)
            for (int j = -limit; j <= limit; ++j)
                for (int k = -limit; k <= limit; ++k) {
                    const int shell =
                        std::max({std::abs(i), std::abs(j), std::abs(k)});
                    if (!shell)
                        continue;
                    Point r{double(i), double(j), double(k)};
                    double rr = 0;
                    for (int d = 0; d < 3; ++d) {
                        r[d] *= reciprocal ? 2 * pi * length / box_[d]
                                           : box_[d] / length;
                        rr += r[d] * r[d];
                    }
                    const double x = reciprocal ? rr / (4 * alpha * alpha)
                                                : alpha * alpha * rr;
                    if (x > 100 && (reciprocal || shell > shells_))
                        continue;
                    regular(p_, r, basis_.data());
                    double odd = 1;
                    // Neutrality eliminates degree zero. Inversion eliminates odd degrees.
                    for (int n = 2; n <= p_; n += 2) {
                        odd *= (2 * n - 1) * (2 * n - 3);
                        double w, dw;
                        if (reciprocal) {
                            w = sign(n / 2) * 4 * pi * std::exp(-x)
                                / (vol * rr * odd);
                            dw = -2 * (1 + x) * w / rr;
                        } else {
                            double s = n + .5, inv = std::pow(rr, -s);
                            double q = std::erfc(std::sqrt(x)),
                                   term = 2 * std::sqrt(x / pi) * std::exp(-x);
                            for (int l = 0; l < n; ++l) {
                                q += term;
                                term *= x / (l + 1.5);
                            }
                            w = inv
                                * (shell > shells_
                                       ? q
                                       : (x < s ? -lower(s, x) : q - 1));
                            dw = -2 * s * (w + inv * term) / rr;
                        }
                        double factorial =
                            std::tgamma(n + 1) * std::tgamma(n + 1);
                        for (int m = 0; m <= n; ++m) {
                            if (m)
                                factorial *= double(n + m) / (n - m + 1);
                            int index = solid_index(n, m);
                            C v = basis_[index] * factorial;
                            auto grad = gradient(basis_.data(), n, m);
                            auto& entry = lattice_[index];
                            entry[0] += w * v;
                            for (int h = 0; h < 6; ++h) {
                                int u = reciprocal ? a[h] : b[h],
                                    t = reciprocal ? b[h] : a[h];
                                C derivative =
                                    (w * factorial * grad[u] + dw * r[u] * v)
                                    * r[t];
                                entry[h + 1] +=
                                    reciprocal
                                        ? -derivative - (h < 3 ? w * v : C{})
                                        : derivative;
                            }
                        }
                    }
                }
    }
    for (int n = 2; n <= p_; n += 2)
        for (int m = 1; m <= n; ++m)
            for (int h = 0; h < 7; ++h)
                lattice_[solid_index(n, -m)][h] =
                    sign(m) * std::conj(lattice_[solid_index(n, m)][h]);
}

void PeriodicFMM::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (f.nlocal() != count_ || !f.box.is_orthorhombic())
        throw std::runtime_error(
            "PeriodicFMM: rebuild after cell or count change");
    const double length = *std::min_element(box_.begin(), box_.end());
    Point side{}, dipole{};
    for (int d = 0; d < 3; ++d) {
        if (f.box.cell()(d, d) != box_[d] || !f.box.periodic()[d])
            throw std::runtime_error("PeriodicFMM: rebuild after cell change");
        side[d] = box_[d] / length;
    }
    const double ke = ctx.runtime.units.coulomb_constant() / length;
    const StorageReal* q = f.span(kAtom_charge);
    const StorageReal* xyz[] = {f.span(kAtom_x), f.span(kAtom_y),
                                f.span(kAtom_z)};
    double charge = 0, norm = 0;
    std::fill(moments_.begin(), moments_.end(), C{});
    for (int i = 0; i < count_; ++i) {
        charge += q[i];
        norm += std::abs(q[i]);
        auto& r = positions_[i];
        for (int d = 0; d < 3; ++d) {
            double s = xyz[d][i] / box_[d];
            if (!std::isfinite(s))
                throw std::invalid_argument(
                    "PeriodicFMM: provide finite positions");
            r[d] = (s - std::floor(s) - .5) * side[d];
            dipole[d] += q[i] * r[d];
        }
        regular(p_, r, basis_.data());
        for (int n = 1; n < p_; ++n)
            for (int m = -n; m <= n; ++m)
                moments_[solid_index(n, m)] +=
                    double(q[i]) * basis_[solid_index(n, -m)];
    }
    if (!std::isfinite(norm) || std::abs(charge) > 1e-13 * norm)
        throw std::invalid_argument(
            "PeriodicFMM: provide finite neutral charges");
    md::PairTotals totals;
    std::fill(local_.begin(), local_.end(), C{});
    for (int j = 1; j < p_; ++j)
        for (int k = -j; k <= j; ++k) {
            auto& l = local_[solid_index(j, k)];
            for (int n = 1; n + j <= p_; ++n) {
                if ((n + j) % 2)
                    continue;
                for (int m = -n; m <= n; ++m) {
                    const auto& kernel = lattice_[solid_index(n + j, m - k)];
                    C factor = sign(n + m + k) * moments_[solid_index(n, m)];
                    l += factor * kernel[0];
                    if (ctx.stress_requested) {
                        C pair =
                            .5 * ke * factor * moments_[solid_index(j, -k)];
                        for (int h = 0; h < 6; ++h)
                            totals.virial.v[h] -=
                                std::real(pair * kernel[h + 1]);
                    }
                }
            }
            totals.energy +=
                .5 * ke * std::real(l * moments_[solid_index(j, -k)]);
        }
    const double c = 2 * pi * ke / (3 * side[0] * side[1] * side[2]);
    for (double d : dipole) {
        totals.energy -= c * d * d;
        for (int h = 0; h < 3; ++h)
            totals.virial.v[h] -= c * d * d;
    }
    for (int i = 0; i < count_; ++i) {
        auto& force = forces_[i];
        auto r = positions_[i];
        regular(p_, r, basis_.data());
        for (int d = 0; d < 3; ++d)
            force[d] = 2 * c * q[i] * dipole[d];
        for (int n = 1; n < p_; ++n)
            for (int m = -n; m <= n; ++m) {
                auto g = gradient(basis_.data(), n, m);
                for (int d = 0; d < 3; ++d)
                    force[d] -=
                        ke * q[i] * std::real(local_[solid_index(n, m)] * g[d]);
            }
        totals.virial.add_pair(r[0], r[1], r[2], force[0], force[1], force[2]);
    }

    // Directed near-field sum, retaining self images.
    double energy = 0, w[6] = {};
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : energy, w[ : 6])
#endif
    for (int i = 0; i < count_; ++i) {
        auto& force = forces_[i];
        for (int u = -shells_; u <= shells_; ++u)
            for (int v = -shells_; v <= shells_; ++v)
                for (int t = -shells_; t <= shells_; ++t) {
                    const double x = positions_[i][0] + u * side[0],
                                 y = positions_[i][1] + v * side[1],
                                 z = positions_[i][2] + t * side[2];
                    for (int j = 0; j < count_; ++j) {
                        if (i == j && !u && !v && !t)
                            continue;
                        const double dx = x - positions_[j][0],
                                     dy = y - positions_[j][1],
                                     dz = z - positions_[j][2];
                        const double rr = dx * dx + dy * dy + dz * dz;
                        double e = ke * q[i] * q[j] / std::sqrt(rr), g = e / rr;
                        energy += .5 * e;
                        force[0] += g * dx;
                        force[1] += g * dy;
                        force[2] += g * dz;
                        w[0] += .5 * g * dx * dx;
                        w[1] += .5 * g * dy * dy;
                        w[2] += .5 * g * dz * dz;
                        w[3] += .5 * g * dx * dy;
                        w[4] += .5 * g * dx * dz;
                        w[5] += .5 * g * dy * dz;
                    }
                }
    }
    if (!std::isfinite(energy))
        throw std::invalid_argument("PeriodicFMM: separate coincident charges");
    totals.energy += energy;
    for (int h = 0; h < 6; ++h)
        totals.virial.v[h] += w[h];
    if (special_.active()) {
        const TagInt* tags = f.span(kAtom_tag);
        for (int i = 0; i < count_; ++i)
            special_.tag_to_owner.at(tags[i]) = i;
        for (int i = 0; i < count_; ++i)
            for (auto [tag, s] : special_.by_owner[i]) {
                if (tags_[i] >= tag)
                    continue;
                int row = special_.tag_to_owner.at(tags_[i]),
                    j = special_.tag_to_owner.at(tag);
                Point delta{};
                double rr = 0;
                for (int d = 0; d < 3; ++d) {
                    delta[d] = std::remainder(
                        positions_[row][d] - positions_[j][d], side[d]);
                    rr += delta[d] * delta[d];
                }
                double e = ke * (s - 1) * q[row] * q[j] / std::sqrt(rr);
                totals.energy += e;
                for (int d = 0; d < 3; ++d) {
                    forces_[row][d] += e * delta[d] / rr;
                    forces_[j][d] -= e * delta[d] / rr;
                }
                for (int h = 0; h < 6; ++h)
                    totals.virial.v[h] += e * delta[a[h]] * delta[b[h]] / rr;
            }
    }
    if (ctx.forces_requested) {
        AccReal* out[] = {f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
        for (int i = 0; i < count_; ++i)
            for (int d = 0; d < 3; ++d)
                out[d][i] += forces_[i][d] / length;
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
