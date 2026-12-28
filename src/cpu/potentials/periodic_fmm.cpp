#include "atomiverse/cpu/potentials/periodic_fmm.h"
#include "atomiverse/cpu/longrange/multipole_expansion.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <algorithm>
#include <limits>
#include <numbers>
#include <utility>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
using C = std::complex<double>;
using Point = std::array<double, 3>;
using ATV::longrange::solid_index;
using ATV::longrange::solid_ncoef;
constexpr double pi = std::numbers::pi;
/// Splits the lattice sum between real and reciprocal space [1 / shortest edge].
constexpr double alpha = 1.6;
constexpr int a[] = {0, 1, 2, 0, 0, 1}, b[] = {0, 1, 2, 1, 2, 2};
double sign(int m) { return m % 2 ? -1. : 1.; }

// All factorial-scaled regular harmonics in one triangular recurrence.
void regular(int p, Point r, C* out)
{
    const C xy(r[0], r[1]);
    double rr = std::norm(xy) + r[2] * r[2];
    out[0] = 1;
    for (int n = 1; n <= p; ++n)
    {
        for (int m = 0; m <= n; ++m)
        {
            C v;
            if (m == n)
            {
                v = xy * out[solid_index(n - 1, m - 1)] / (2. * n);
            }
            else
            {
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

std::array<C, 3> gradient(const C* r, int n, int m)
{
    auto get = [&](int k) { return std::abs(k) < n ? r[solid_index(n - 1, k)] : C{}; };
    return {.5 * (get(m - 1) - get(m + 1)), C(0, .5) * (get(m - 1) + get(m + 1)), get(m)};
}

// Lower regularized gamma via its positive series when Q-1 loses digits.
double lower(double s, double x)
{
    double term = 1;
    double sum = 1;
    for (int i = 1; term > 1e-17 * sum; ++i)
    {
        term *= x / (s + i);
        sum += term;
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): only signgam is shared, and nothing reads it
    return sum * std::exp(s * std::log(x) - x - std::lgamma(s + 1));
}
} // namespace

PeriodicFMM::PeriodicFMM(int order, int shells, Point special, int capacity)
    : p_(order), shells_(shells), capacity_(capacity)
{
    if (capacity < 1)
        throw std::invalid_argument("PeriodicFMM: positive leaf capacity required");
    if (p_ < 8 || p_ > 36 || shells_ < 2 || shells_ > 6)
        throw std::invalid_argument("PeriodicFMM: use order 8..36 and shells 2..6");
    for (double s : special)
    {
        if (!std::isfinite(s))
            throw std::invalid_argument("PeriodicFMM: provide finite special scales");
    }
    special_.set_weights(special);
}

// Radix-two butterflies across leaf boxes, with all harmonic channels
// contiguous. The same ordering applies to seven-channel strain panels.
void PeriodicFMM::transform(C* data, int width, bool inverse) const
{
    const int g = grid_;
    if (g == 1)
        return;
    for (int stride : {1, g, g * g})
    {
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int row = 0; row < g * g; ++row)
        {
            auto at = [&](int i) {
                return data + static_cast<size_t>((row / stride) * stride * g + row % stride + i * stride) * width;
            };
            for (int i = 1, j = 0; i < g; ++i)
            {
                int bit = g / 2;
                for (; j & bit; bit /= 2)
                    j ^= bit;
                j ^= bit;
                if (i < j)
                    std::swap_ranges(at(i), at(i) + width, at(j));
            }
            for (int half = 1; half < g; half *= 2)
            {
                for (int i = 0; i < g; i += 2 * half)
                {
                    for (int j = 0; j < half; ++j)
                    {
                        C w = roots_[std::ptrdiff_t{j} * (g / (2 * half))];
                        if (inverse)
                            w = std::conj(w);
                        C* left = at(i + j);
                        C* right = at(i + j + half);
                        for (int k = 0; k < width; ++k)
                        {
                            C z = right[k] * w;
                            right[k] = left[k] - z;
                            left[k] += z;
                        }
                    }
                }
            }
        }
    }
}

void PeriodicFMM::build_special_pairs_(const Frame& f)
{
    if (special_.active() && f.has_bonded())
    {
        const auto bonds = f.span(kAtom_num_bond);
        const auto counts = f.span(kAtom_nspecial);
        for (int i = 0; i < count_; ++i)
        {
            if (bonds[i] && !counts(i, 0))
            {
                throw std::invalid_argument("PeriodicFMM: call Frame::build_special_list() after "
                                            "adding bonds");
            }
        }
    }
    special_.rebuild(f, count_);
    if (special_.active() && special_.tag_count() != static_cast<size_t>(count_))
        throw std::invalid_argument("PeriodicFMM: provide unique tags");
    if (special_.active())
    {
        const TagInt* tags = std::as_const(f).span(kAtom_tag);
        tags_.assign(tags, tags + count_);
        for (int i = 0; i < count_; ++i)
        {
            for (auto [partner, scale] : special_.partners(i))
            {
                if (!special_.contains(partner) || special_.scale(partner, tags[i]) != scale)
                    throw std::invalid_argument("PeriodicFMM: provide symmetric owned special pairs");
            }
        }
    }
}

void PeriodicFMM::add_lattice_point_(const std::array<int, 3>& image, bool reciprocal, const std::array<int, 3>& shift,
                                     C* basis, C* kernel) const
{
    const int g = grid_;
    const double length = *std::ranges::min_element(box_);
    const double vol = box_[0] * box_[1] * box_[2] / (length * length * length);
    Point r{static_cast<double>(image[0]), static_cast<double>(image[1]), static_cast<double>(image[2])};
    double rr = 0;
    double phase = 0;
    bool near = true;
    for (int d = 0; d < 3; ++d)
    {
        phase += 2 * pi * r[d] * shift[d] / g;
        near = near && std::abs(r[d] * g + shift[d]) <= shells_;
        r[d] = reciprocal ? r[d] * 2 * pi * length / box_[d]
                          : (r[d] + static_cast<double>(shift[d]) / g) * box_[d] / length;
        rr += r[d] * r[d];
    }
    if (rr == 0)
        return;
    double x = reciprocal ? rr / (4 * alpha * alpha) : alpha * alpha * rr;
    if (x > 90 && (reciprocal || !near))
        return;
    regular(p_, r, basis);
    const double trig[] = {std::cos(phase), std::sin(phase)};
    double odd = 1;
    for (int n = 0; n <= p_; ++n)
    {
        if (n)
            odd *= 2 * n - 1;
        double w = 0;
        double dw = 0;
        if (reciprocal)
        {
            w = trig[n % 2] * sign(n / 2) * 4 * pi * std::exp(-x) / (vol * rr * odd);
            dw = -2 * (1 + x) * w / rr;
        }
        else
        {
            double s = n + .5;
            double inv = std::pow(rr, -s);
            double q = std::erfc(std::sqrt(x));
            double term = 2 * std::sqrt(x / pi) * std::exp(-x);
            for (int l = 0; l < n; ++l)
            {
                q += term;
                term *= x / (l + 1.5);
            }
            w = inv * (!near ? q : (x < s ? -lower(s, x) : q - 1));
            dw = -2 * s * (w + inv * term) / rr;
        }
        double factorial = std::tgamma(n + 1) * std::tgamma(n + 1);
        for (int m = 0; m <= n; ++m)
        {
            if (m)
                factorial *= static_cast<double>(n + m) / (n - m + 1);
            int index = solid_index(n, m);
            C v = basis[index] * factorial;
            auto grad = gradient(basis, n, m);
            auto* entry = kernel + 7 * std::ptrdiff_t{index};
            entry[0] += w * v;
            for (int h = 0; h < 6; ++h)
            {
                int u = reciprocal ? a[h] : b[h];
                int t = reciprocal ? b[h] : a[h];
                C derivative = (w * factorial * grad[u] + dw * r[u] * v) * r[t];
                entry[h + 1] += reciprocal ? -derivative - (h < 3 ? w * v : C{}) : derivative;
            }
        }
    }
}

void PeriodicFMM::add_lattice_sum_(const std::array<int, 3>& shift, C* basis, C* kernel) const
{
    for (bool reciprocal : {false, true})
    {
        const int limit = reciprocal ? 9 : std::max(shells_, 6);
        for (int i = -limit; i <= limit; ++i)
        {
            for (int j = -limit; j <= limit; ++j)
            {
                for (int k = -limit; k <= limit; ++k)
                {
                    add_lattice_point_({i, j, k}, reciprocal, shift, basis, kernel);
                }
            }
        }
    }
}

void PeriodicFMM::build(const BuildContext& ctx)
{
    const auto& f = ctx.frame;
    count_ = f.nlocal();
    if (ctx.runtime.mpi_size != 1 || !f.box.is_orthorhombic() || count_ < 1)
        throw std::invalid_argument("PeriodicFMM: use one rank and a nonempty orthorhombic cell");
    for (int d = 0; d < 3; ++d)
    {
        box_[d] = f.box.cell()(d, d);
        if (!f.box.periodic()[d] || !(box_[d] > 0) || !std::isfinite(box_[d]))
            throw std::invalid_argument("PeriodicFMM: set three finite periodic lengths");
    }
    const double length = *std::ranges::min_element(box_);
    if (*std::ranges::max_element(box_) > 1.5 * length)
        throw std::invalid_argument("PeriodicFMM: aspect ratio must be at most 1.5");
    build_special_pairs_(f);
    x_.resize(count_);
    y_.resize(count_);
    z_.resize(count_);
    forces_.resize(count_);
    const int size = solid_ncoef(p_);
    grid_ = 1;
    while (1LL * capacity_ * grid_ * grid_ * grid_ < count_)
        grid_ *= 2;
    if (1LL * grid_ * grid_ * grid_ * solid_ncoef(p_) > std::numeric_limits<int>::max())
        throw std::length_error("PeriodicFMM: increase leaf_capacity to reduce grid storage");
    const int g = grid_;
    const int cells = g * g * g;
    roots_.resize(g);
    for (int j = 0; j < g; ++j)
        roots_[j] = std::polar(1., -2 * pi * j / g);
    bin_.resize(count_);
    start_.resize(cells + 1);
    rows_.resize(count_);
    offsets_.resize(count_);
    charges_.resize(count_);
    lattice_.assign(static_cast<size_t>(cells) * size * 7, {});
    local_.resize(static_cast<size_t>(cells) * size);
    moments_.resize(local_.size());
    basis_.resize(local_.size());
    const double vol = box_[0] * box_[1] * box_[2] / (length * length * length);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int cell = 0; cell < cells; ++cell)
    {
        C* basis = basis_.data() + std::ptrdiff_t{size} * cell;
        C* kernel = lattice_.data() + static_cast<size_t>(cell) * 7 * size;
        const std::array<int, 3> shift = {cell % g, (cell / g) % g, cell / (g * g)};
        // Central self limit and zero-mean constant. The latter cancels
        // in a neutral system. Keep its strain derivative for completeness.
        kernel[0] = -pi / (alpha * alpha * vol) - (cell == 0 ? 2 * alpha / std::sqrt(pi) : 0);
        for (int h = 0; h < 3; ++h)
            kernel[1 + h] = pi / (alpha * alpha * vol);
        add_lattice_sum_(shift, basis, kernel);
        for (int n = 1; n <= p_; ++n)
        {
            for (int m = 1; m <= n; ++m)
            {
                for (int h = 0; h < 7; ++h)
                    kernel[7 * solid_index(n, -m) + h] = sign(m) * std::conj(kernel[7 * solid_index(n, m) + h]);
            }
        }
    }
    // Source minus target offsets require the positive-sign transform.
    transform(lattice_.data(), 7 * size, true);
}

void PeriodicFMM::bin_charges_(const StorageReal* q, const std::array<const StorageReal*, 3>& xyz, const Point& side,
                               Point& dipole)
{
    const int g = grid_;
    const int cells = grid_ * grid_ * grid_;
    std::ranges::fill(start_, 0);
    double charge = 0;
    double correction = 0;
    double norm = 0;
    for (int i = 0; i < count_; ++i)
    {
        // Neumaier compensation preserves cancellation across groups of like charges.
        const double qi = q[i];
        const double next = charge + qi;
        correction += std::abs(charge) >= std::abs(qi) ? (charge - next) + qi : (qi - next) + charge;
        charge = next;
        norm += std::abs(qi);
        Point r{};
        int bin = 0;
        int stride = 1;
        for (int d = 0; d < 3; ++d)
        {
            double s = xyz[d][i] / box_[d];
            if (!std::isfinite(s))
                throw std::invalid_argument("PeriodicFMM: provide finite positions");
            r[d] = (s - std::floor(s) - .5) * side[d];
            int idx = std::min(g - 1, static_cast<int>((s - std::floor(s)) * g));
            bin += stride * idx;
            stride *= g;
            offsets_[i][d] = r[d] - ((idx + .5) / g - .5) * side[d];
            dipole[d] += q[i] * offsets_[i][d];
        }
        bin_[i] = bin;
        ++start_[bin];
    }
    if (!std::isfinite(norm) || std::abs(charge + correction) > 1e-13 * norm)
        throw std::invalid_argument("PeriodicFMM: provide finite neutral charges");
    for (int h = 1; h <= cells; ++h)
        start_[h] += start_[h - 1];
    for (int i = count_ - 1; i >= 0; --i)
    {
        int row = --start_[bin_[i]];
        rows_[row] = i;
        charges_[row] = q[i];
        x_[row] = offsets_[i][0];
        y_[row] = offsets_[i][1];
        z_[row] = offsets_[i][2];
    }
}

void PeriodicFMM::sum_moments_()
{
    const int cells = grid_ * grid_ * grid_;
    const int size = solid_ncoef(p_);
    std::ranges::fill(moments_, C{});
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int cell = 0; cell < cells; ++cell)
    {
        C* basis = basis_.data() + std::ptrdiff_t{size} * cell;
        C* moment = moments_.data() + std::ptrdiff_t{size} * cell;
        for (int row = start_[cell]; row < start_[cell + 1]; ++row)
        {
            regular(p_, offsets_[rows_[row]], basis);
            for (int n = 0; n <= p_; ++n)
            {
                for (int m = -n; m <= n; ++m)
                    moment[solid_index(n, m)] += charges_[row] * basis[solid_index(n, -m)];
            }
        }
    }
}

void PeriodicFMM::translate_to_local_(double ke, bool with_stress, double& energy, double (&w)[6])
{
    const int cells = grid_ * grid_ * grid_;
    const int size = solid_ncoef(p_);
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : energy, w[ : 6])
#endif
    for (int cell = 0; cell < cells; ++cell)
    {
        const C* moment = moments_.data() + std::ptrdiff_t{size} * cell;
        const C* kernel = lattice_.data() + static_cast<size_t>(cell) * size * 7;
        C* local = local_.data() + std::ptrdiff_t{size} * cell;
        for (int j = 0; j <= p_; ++j)
        {
            for (int k = -j; k <= j; ++k)
            {
                C l{};
                C strain[6] = {};
                for (int n = 0; n + j <= p_; ++n)
                {
                    for (int m = -n; m <= n; ++m)
                    {
                        const C* entry = kernel + 7 * std::ptrdiff_t{solid_index(n + j, m - k)};
                        C factor = sign(n + m + k) * moment[solid_index(n, m)];
                        l += factor * entry[0];
                        if (with_stress)
                        {
                            for (int h = 0; h < 6; ++h)
                                strain[h] += factor * entry[1 + h];
                        }
                    }
                }
                local[solid_index(j, k)] = l / static_cast<double>(cells);
                C weight = .5 * ke * sign(k) * std::conj(moment[solid_index(j, k)]) / static_cast<double>(cells);
                energy += std::real(weight * l);
                for (int h = 0; h < 6; ++h)
                    w[h] -= std::real(weight * strain[h]);
            }
        }
    }
}

void PeriodicFMM::set_far_forces_(const StorageReal* q, double ke, double c, const Point& dipole, double (&w)[6])
{
    const int cells = grid_ * grid_ * grid_;
    const int size = solid_ncoef(p_);
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : w[ : 6])
#endif
    for (int cell = 0; cell < cells; ++cell)
    {
        C* basis = basis_.data() + std::ptrdiff_t{size} * cell;
        for (int row = start_[cell]; row < start_[cell + 1]; ++row)
        {
            int i = rows_[row];
            auto& force = forces_[i];
            auto r = offsets_[i];
            regular(p_, r, basis);
            for (int d = 0; d < 3; ++d)
                force[d] = 2 * c * q[i] * dipole[d];
            for (int n = 1; n <= p_; ++n)
            {
                for (int m = -n; m <= n; ++m)
                {
                    auto g = gradient(basis, n, m);
                    for (int d = 0; d < 3; ++d)
                        force[d] -= ke * q[i] * std::real(local_[size * cell + solid_index(n, m)] * g[d]);
                }
            }
            for (int h = 0; h < 6; ++h)
                w[h] += r[a[h]] * force[b[h]];
        }
    }
}

void PeriodicFMM::add_near_field_(const StorageReal* q, double ke, const Point& side, double& energy, double (&w)[6])
{
    const int g = grid_;
    // Directed near-field sum. Wrap bins, keeping each image displacement.
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : energy, w[ : 6])
#endif
    for (int row = 0; row < count_; ++row)
    {
        int i = rows_[row];
        int cell = bin_[i];
        auto& force = forces_[i];
        // Accumulate across image boxes and reduce each SIMD sum once per atom.
        using B = xsimd::batch<double>;
        B ax(0.);
        B ay(0.);
        B az(0.);
        B ae(0.);
        B axx(0.);
        B ayy(0.);
        B azz(0.);
        B axy(0.);
        B axz(0.);
        B ayz(0.);
        double fx = 0;
        double fy = 0;
        double fz = 0;
        double e = 0;
        double xx = 0;
        double yy = 0;
        double zz = 0;
        double xy = 0;
        double xz = 0;
        double yz = 0;
        for (int u = -shells_; u <= shells_; ++u)
        {
            for (int v = -shells_; v <= shells_; ++v)
            {
                for (int t = -shells_; t <= shells_; ++t)
                {
                    int other = ((cell + u) & (g - 1)) + g * ((cell / g + v) & (g - 1)) +
                                g * g * ((cell / (g * g) + t) & (g - 1));
                    double x = x_[row] - u * side[0] / g;
                    double y = y_[row] - v * side[1] / g;
                    double z = z_[row] - t * side[2] / g;
                    const bool central = (u == 0) && (v == 0) && (t == 0);
                    // Keep the self lane out of vector division. The scalar tail
                    // handles the rest of the central box and incomplete batches.
                    int j = start_[other];
                    int stop = central ? row : start_[other + 1];
                    for (; j + static_cast<int>(B::size) <= stop; j += B::size)
                    {
                        B dx = B(x) - B::load_unaligned(x_.data() + j);
                        B dy = B(y) - B::load_unaligned(y_.data() + j);
                        B dz = B(z) - B::load_unaligned(z_.data() + j);
                        B inv = B(1.) / xsimd::sqrt(dx * dx + dy * dy + dz * dz);
                        B pair = B(ke * q[i]) * B::load_unaligned(charges_.data() + j) * inv;
                        B h = pair * inv * inv;
                        ae += pair;
                        ax += h * dx;
                        ay += h * dy;
                        az += h * dz;
                        axx += h * dx * dx;
                        ayy += h * dy * dy;
                        azz += h * dz * dz;
                        axy += h * dx * dy;
                        axz += h * dx * dz;
                        ayz += h * dy * dz;
                    }
                    for (; j < start_[other + 1]; ++j)
                    {
                        if (central && row == j)
                            continue;
                        double dx = x - x_[j];
                        double dy = y - y_[j];
                        double dz = z - z_[j];
                        double rr = dx * dx + dy * dy + dz * dz;
                        double inv = 1 / std::sqrt(rr);
                        double pair = ke * q[i] * charges_[j] * inv;
                        double h = pair * inv * inv;
                        e += pair;
                        fx += h * dx;
                        fy += h * dy;
                        fz += h * dz;
                        xx += h * dx * dx;
                        yy += h * dy * dy;
                        zz += h * dz * dz;
                        xy += h * dx * dy;
                        xz += h * dx * dz;
                        yz += h * dy * dz;
                    }
                }
            }
        }
        fx += xsimd::reduce_add(ax);
        fy += xsimd::reduce_add(ay);
        fz += xsimd::reduce_add(az);
        e += xsimd::reduce_add(ae);
        xx += xsimd::reduce_add(axx);
        yy += xsimd::reduce_add(ayy);
        zz += xsimd::reduce_add(azz);
        xy += xsimd::reduce_add(axy);
        xz += xsimd::reduce_add(axz);
        yz += xsimd::reduce_add(ayz);
        force[0] += fx;
        force[1] += fy;
        force[2] += fz;
        energy += .5 * e;
        w[0] += .5 * xx;
        w[1] += .5 * yy;
        w[2] += .5 * zz;
        w[3] += .5 * xy;
        w[4] += .5 * xz;
        w[5] += .5 * yz;
    }
}

void PeriodicFMM::check_special_pairs_(const Frame& f)
{
    const TagInt* tags = f.span(kAtom_tag);
    if (!special_.follow_rows({tags, static_cast<std::size_t>(count_)}))
        throw std::invalid_argument("PeriodicFMM: rebuild after changing tags");
    const auto counts = f.span(kAtom_nspecial);
    const auto partners = f.span(kAtom_special);
    for (int i = 0; i < count_; ++i)
    {
        const int current = special_.row_of(tags_[i]);
        size_t matches = 0;
        for (int k = 0; k < counts(current, 2); ++k)
        {
            const int tier = k < counts(current, 0) ? 0 : k < counts(current, 1) ? 1 : 2;
            const double weight = special_.weights()[tier];
            if (weight != 1.)
            {
                if (special_.scale_owner(i, partners(current, k)) != weight)
                    throw std::runtime_error("PeriodicFMM: rebuild after topology change");
                ++matches;
            }
        }
        if (matches != special_.partners(i).size())
            throw std::runtime_error("PeriodicFMM: rebuild after topology change");
    }
}

void PeriodicFMM::add_special_pairs_(const StorageReal* q, const std::array<const StorageReal*, 3>& xyz, double ke,
                                     double length, const Point& side, md::PairTotals& totals)
{
    for (int i = 0; i < count_; ++i)
    {
        for (auto [tag, s] : special_.partners(i))
        {
            if (tags_[i] >= tag)
                continue;
            int row = special_.row_of(tags_[i]);
            int j = special_.row_of(tag);
            Point delta{};
            double rr = 0;
            for (int d = 0; d < 3; ++d)
            {
                delta[d] = std::remainder(static_cast<double>(xyz[d][row] - xyz[d][j]) / length, side[d]);
                rr += delta[d] * delta[d];
            }
            double e = ke * (s - 1) * q[row] * q[j] / std::sqrt(rr);
            totals.energy += e;
            for (int d = 0; d < 3; ++d)
            {
                forces_[row][d] += e * delta[d] / rr;
                forces_[j][d] -= e * delta[d] / rr;
            }
            for (int h = 0; h < 6; ++h)
                totals.virial.v[h] += e * delta[a[h]] * delta[b[h]] / rr;
        }
    }
}

void PeriodicFMM::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (f.nlocal() != count_ || !f.box.is_orthorhombic())
        throw std::runtime_error("PeriodicFMM: rebuild after cell or count change");
    const double length = *std::ranges::min_element(box_);
    Point side{};
    Point dipole{};
    for (int d = 0; d < 3; ++d)
    {
        if (f.box.cell()(d, d) != box_[d] || !f.box.periodic()[d])
            throw std::runtime_error("PeriodicFMM: rebuild after cell change");
        side[d] = box_[d] / length;
    }
    const double ke = ctx.runtime.units.coulomb_constant() / length;
    const StorageReal* q = std::as_const(f).span(kAtom_charge);
    const std::array<const StorageReal*, 3> xyz{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    const int size = solid_ncoef(p_);
    bin_charges_(q, xyz, side, dipole);
    sum_moments_();
    transform(moments_.data(), size, false);
    double energy = 0;
    double w[6] = {};
    translate_to_local_(ke, ctx.stress_requested, energy, w);
    transform(local_.data(), size, true);
    md::PairTotals totals;
    const double c = 2 * pi * ke / (3 * side[0] * side[1] * side[2]);
    for (double d : dipole)
    {
        totals.energy -= c * d * d;
        for (int h = 0; h < 3; ++h)
            totals.virial.v[h] -= c * d * d;
    }
    set_far_forces_(q, ke, c, dipole, w);
    add_near_field_(q, ke, side, energy, w);
    if (!std::isfinite(energy))
        throw std::invalid_argument("PeriodicFMM: separate coincident charges");
    totals.energy += energy;
    for (int h = 0; h < 6; ++h)
        totals.virial.v[h] += w[h];
    if (special_.active())
    {
        check_special_pairs_(std::as_const(f));
        add_special_pairs_(q, xyz, ke, length, side, totals);
    }
    if (ctx.forces_requested)
    {
        AccReal* out[] = {f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
        for (int i = 0; i < count_; ++i)
        {
            for (int d = 0; d < 3; ++d)
                out[d][i] += forces_[i][d] / length;
        }
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
