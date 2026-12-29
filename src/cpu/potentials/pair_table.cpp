/// @brief Tabulated pair: cubic spline of the numeric input columns, then
///        linear or cubic lookup on a uniform grid in r².
#include "atomiverse/cpu/potentials/pair_table.h"

#include "atomiverse/cpu/potentials/internal/clamped_spline.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace ATV::cpu
{
PairTable::PairTable(std::vector<double> radii, std::vector<double> energy, std::vector<double> force, int length,
                     std::optional<double> cutoff, std::optional<std::array<double, 2>> fprime, bool rsq,
                     std::array<double, 3> special, const std::string& interpolation)
    : PairTable({{{0, 0}, {std::move(radii), std::move(energy), std::move(force), cutoff, fprime, rsq}}}, length,
                special, interpolation)
{
    width_ = 0;
}

PairTable::PairTable(const std::map<std::pair<int, int>, Samples>& coeffs, int length, std::array<double, 3> special,
                     const std::string& interpolation)
    : spline_(interpolation == "spline"), weights_(special)
{
    if (!spline_ && interpolation != "linear")
        throw std::invalid_argument("PairTable interpolation must be linear or spline");
    const auto capacity = spline_ ? cubics_.max_size() : intervals_.max_size();
    if (length < 2 || coeffs.empty() || coeffs.size() > capacity / (length - 1))
        throw std::invalid_argument("PairTable requires tables with at least two internal nodes");
    bins_ = length - 1;
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("PairTable special weights must be in [0,1]");
    }
    for (const auto& [key, samples] : coeffs)
    {
        auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("PairTable requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
    }
    if (width_ * (width_ + 1) / 2 != coeffs.size())
        throw std::invalid_argument("PairTable needs every type pair starting from type 0");
    if (spline_)
    {
        cubics_.reserve(coeffs.size() * bins_);
    }
    else
    {
        intervals_.reserve(coeffs.size() * bins_);
    }
    grids_.resize(width_ * width_);
    for (const auto& [key, samples] : coeffs)
    {
        auto [i, j] = key;
        grids_[i * width_ + j] = grids_[j * width_ + i] = append(samples);
        const auto& grid = grids_[i * width_ + j];
        common_grid_ &= grid.inner == grids_.front().inner && grid.outer == grids_.front().outer;
    }
}

namespace
{
void check_samples(const PairTable::Samples& samples)
{
    const auto& [radii, e, f, cut, slope, rsq] = samples;
    const auto n = radii.size();
    if (n < 2 || e.size() != n || f.size() != n)
        throw std::invalid_argument("PairTable needs equal columns with at least two samples");
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!(radii[i] > (i ? radii[i - 1] : 0)) || !std::isfinite(radii[i]) || !std::isfinite(e[i]) ||
            !std::isfinite(f[i]))
            throw std::invalid_argument("PairTable needs increasing positive radii and finite samples");
    }
    if (slope && (!std::isfinite((*slope)[0]) || !std::isfinite((*slope)[1])))
        throw std::invalid_argument("PairTable requires finite endpoint slopes");
}

} // namespace

PairTable::Grid PairTable::append(const Samples& samples)
{
    const int length = bins_ + 1;
    const auto& [radii, e, f, cut, slope, rsq] = samples;
    const auto n = radii.size();
    check_samples(samples);
    const double rc = cut.value_or(radii.back());
    const double lo = radii.front() * radii.front();
    const double hi = rc * rc;
    const double end = radii.back() * radii.back();
    const double step = (hi - lo) / bins_;
    if (!(rc > radii.front() && rc <= radii.back() && lo > 0 && std::isfinite(end) && lo + step > lo &&
          hi - step < hi && std::isfinite(1 / step)))
    {
        throw std::invalid_argument("PairTable needs a representable grid with "
                                    "first radius < cutoff <= last radius");
    }
    cutoff_ = std::max(cutoff_, rc);
    const Grid grid{lo, hi, step, 1 / step, spline_ ? cubics_.size() : intervals_.size()};
    const bool matched = !spline_ && rsq && n == static_cast<std::size_t>(length) && rc == radii.back();
    auto x = radii;
    if (rsq)
    {
        for (std::size_t i = 1; i + 1 < n; ++i)
            x[i] = std::sqrt(lo + (end - lo) * (static_cast<double>(i) / (n - 1)));
        if (std::ranges::adjacent_find(x, std::greater_equal{}) != x.end())
            throw std::invalid_argument("PairTable RSQ radii must be distinct");
    }
    std::vector<double> de;
    std::vector<double> df;
    if (!matched)
    {
        const auto slopes =
            slope ? *slope : std::array{(f[1] - f[0]) / (x[1] - x[0]), (f.back() - f[n - 2]) / (x.back() - x[n - 2])};
        if (!std::isfinite(slopes[0]) || !std::isfinite(slopes[1]))
            throw std::invalid_argument("PairTable needs finite force secants");
        de = internal::curvature(x, e, -f.front(), -f.back());
        df = internal::curvature(x, f, slopes[0], slopes[1]);
    }

    // Resample in increasing radius. The force column is independent of energy.
    std::vector<double> q(length);
    std::vector<double> energy(length);
    std::vector<double> g(length);
    std::size_t j = 0;
    for (int k = 0; k < length; ++k)
    {
        q[k] = k == bins_ ? hi : lo + k * step;
        const double r = std::sqrt(q[k]);
        const auto [value, force] = matched ? std::pair{e[k], f[k]} : internal::sample_spline(x, e, f, de, df, r, j);
        energy[k] = value;
        g[k] = force / r;
        if (!std::isfinite(value) || !std::isfinite(g[k]) ||
            (k && (!(q[k] > q[k - 1]) || !std::isfinite(value - energy[k - 1]) || !std::isfinite(g[k] - g[k - 1]))))
            throw std::invalid_argument("PairTable cannot represent squared grid or interpolated values");
        if (!spline_ && k)
            intervals_.push_back({{g[k - 1], g[k] - g[k - 1]}, {energy[k - 1], value - energy[k - 1]}});
    }
    if (!spline_)
        return grid;

    // G = F/r, so dG/dq = (dF/dr - G)/(2q). A shortened table has
    // no prescribed outer slope. Probe the radial spline a tenth of a bin inward.
    std::size_t probe = 0;
    auto derivative = [&](int k, double delta) {
        if (slope && (k == 0 || rc == radii.back()))
            return ((*slope)[k == 0 ? 0 : 1] - g[k]) * 0.5 / q[k];
        const double at = q[k] + delta;
        if (!(at > lo && at < hi))
            throw std::invalid_argument("PairTable cannot resolve endpoint probe");
        const double r = std::sqrt(at);
        return (internal::sample_spline(x, e, f, de, df, r, probe).second / r - g[k]) / delta;
    };
    const double left = derivative(0, 0.1 * step);
    const double right = derivative(bins_, -0.1 * step);
    if (!std::isfinite(left) || !std::isfinite(right))
        throw std::invalid_argument("PairTable needs finite squared-distance slopes");
    de = internal::curvature(q, energy, -0.5 * g.front(), -0.5 * g.back());
    const auto dg = internal::curvature(q, g, left, right);
    for (int k = 0; k < bins_; ++k)
    {
        // Expand the clamped cubics in t = (q - q_k)/step for Horner lookup.
        auto coefficients = [&](const auto& y, const auto& d) {
            const double l = d[k] * step * step / 6;
            const double r = d[k + 1] * step * step / 6;
            std::array c{y[k], y[k + 1] - y[k] - 2 * l - r, 3 * l, r - l};
            if (!std::ranges::all_of(c, [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("PairTable cannot represent spline coefficients");
            return c;
        };
        cubics_.push_back({coefficients(g, dg), coefficients(energy, de)});
    }
    return grid;
}

std::span<const GhostField> PairTable::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairTable")};
    if (width_)
        return fields;
    return {};
}

void PairTable::build(const BuildContext& ctx)
{
    loop_.reset();
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairTable::launch(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("PairTable requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("PairTable needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = cutoff_ * cutoff_;
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "PairTable");
    const auto view = special_.rows(f, list);
    std::atomic<bool> invalid{false};
    // Equal endpoints give every table the same squared grid. Keep its
    // arithmetic independent of the partner type lookup in that case.
    auto walk = [&]<bool Common, std::size_t N>(const Interval<N>* data) {
        struct Kernel
        {
            Grid shared;
            const Grid* grids;
            const Interval<N>* data;
            std::size_t width;
            const int* type;
            int bins;
            double outer;
            const double* scales;
            std::atomic<bool>& invalid;
            [[nodiscard]] double cutoff_sq() const { return outer; }
            [[nodiscard]] const Grid* row(int i) const { return type ? grids + width * type[i] : grids; }
            [[nodiscard]] bool singular_at_zero(int /*unused*/, int /*unused*/) const { return true; }
            md::PairTerm term(const Grid* row, int j, double w, double q) const
            {
                const auto& pair = row[type ? type[j] : 0];
                const auto& grid = Common ? shared : pair;
                if (!Common && q >= grid.outer)
                    return {};
                if (!(q >= grid.inner))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    return {};
                }
                // Inside the cutoff, rounding can still put u on the last node.
                const double u = (q - grid.inner) * grid.inverse;
                const int k = std::min(static_cast<int>(u), bins - 1);
                const double t = (q - (grid.inner + k * grid.step)) * grid.inverse;
                const auto& v = data[pair.offset + k];
                auto value = [t](const auto& c) {
                    if constexpr (N == 4)
                    {
                        return ((c[3] * t + c[2]) * t + c[1]) * t + c[0];
                    }
                    else
                    {
                        return c[0] + t * c[1];
                    }
                };
                return {w * value(v.g), w * value(v.energy)};
            }
            md::PairTerm operator()(const Grid* row, const md::PairSite& p, const md::PairChunk& /*unused*/) const
            {
                return term(row, p.j, scales ? scales[p.entry] : 1, p.r2);
            }
        };
        const Kernel kernel{grids_.front(), grids_.data(), data, width_, types, bins_, rc2, view.scales, invalid};
        return view.direct ? loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)})
                           : loop_.run(ctx, view.rows, kernel);
    };
    auto evaluate = [&](const auto& buffer) {
        return common_grid_ ? walk.template operator()<true>(buffer.data())
                            : walk.template operator()<false>(buffer.data());
    };
    auto totals = spline_ ? evaluate(cubics_) : evaluate(intervals_);
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("PairTable distance outside interpolation intervals");
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
