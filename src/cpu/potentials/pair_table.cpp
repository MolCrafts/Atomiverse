/// @brief Tabulated pair: cubic spline of the numeric input columns, then
///        linear lookup on a uniform grid in r².
#include "atomiverse/cpu/potentials/pair_table.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu
{
PairTable::PairTable(std::vector<double> radii, std::vector<double> energy, std::vector<double> force, int length,
                     std::optional<double> cutoff, std::optional<std::array<double, 2>> fprime, bool rsq,
                     std::array<double, 3> special)
    : PairTable({{{0, 0}, {std::move(radii), std::move(energy), std::move(force), cutoff, fprime, rsq}}}, length,
                special)
{
    width_ = 0;
}

PairTable::PairTable(const std::map<std::pair<int, int>, Samples>& coeffs, int length, std::array<double, 3> special)
    : weights_(special)
{
    if (length < 2 || coeffs.empty() || coeffs.size() > intervals_.max_size() / (length - 1))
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

using Values = std::array<double, 2>;

/// Second derivatives of the energy and the force at the knots.
/// @param slope End slopes of the force; unset, those of the end intervals.
std::vector<Values> second_derivatives(const std::vector<double>& x, const std::vector<double>& e,
                                       const std::vector<double>& f, const std::optional<Values>& slope)
{
    // Clamped cubic spline equations for second derivatives. Eliminate
    // the common tridiagonal matrix once for both right-hand sides.
    const auto n = x.size();
    std::vector<Values> second(n);
    std::vector<double> upper(n);
    Values left{-f.front(), slope ? (*slope)[0] : (f[1] - f[0]) / (x[1] - x[0])};
    for (std::size_t i = 0; i < n; ++i)
    {
        const double a = i ? x[i] - x[i - 1] : 0;
        const double b = i + 1 < n ? x[i + 1] - x[i] : 0;
        if (i + 1 < n && !(b > 0))
            throw std::invalid_argument("PairTable RSQ radii must be distinct");
        const Values right = i + 1 < n ? Values{(e[i + 1] - e[i]) / b, (f[i + 1] - f[i]) / b}
                                       : Values{-f.back(), slope ? (*slope)[1] : left[1]};
        const double pivot = 2 * (a + b) - (i ? a * upper[i - 1] : 0);
        upper[i] = b / pivot;
        for (int c = 0; c < 2; ++c)
            second[i][c] = (6 * (right[c] - left[c]) - (i ? a * second[i - 1][c] : 0)) / pivot;
        left = right;
    }
    for (std::size_t i = n - 1; i > 0; --i)
    {
        for (int c = 0; c < 2; ++c)
            second[i - 1][c] -= upper[i - 1] * second[i][c];
    }
    return second;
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
    const Grid grid{lo, hi, step, 1 / step, intervals_.size()};
    const bool matched = rsq && n == static_cast<std::size_t>(length) && rc == radii.back();
    std::vector<Values> second;
    std::vector<double> x;
    if (!matched)
    {
        x = radii;
        if (rsq)
        {
            for (std::size_t i = 1; i + 1 < n; ++i)
                x[i] = std::sqrt(lo + (end - lo) * (static_cast<double>(i) / (n - 1)));
        }
        second = second_derivatives(x, e, f, slope);
    }
    std::size_t j = 0;
    double prev_e = 0;
    double prev_g = 0;
    double prev_q = 0;
    for (int k = 0; k < length; ++k)
    {
        const double q = lo + k * step;
        const double r = std::sqrt(q);
        double energy = 0;
        double force = 0;
        if (matched)
        {
            energy = e[k];
            force = f[k];
        }
        else
        {
            while (j + 2 < n && x[j + 1] < r)
                ++j;
            const double h = x[j + 1] - x[j];
            const double a = (x[j + 1] - r) / h;
            const double b = (r - x[j]) / h;
            const auto sample = [&](const auto& y, int c) {
                return a * y[j] + b * y[j + 1] +
                       ((a * a * a - a) * second[j][c] + (b * b * b - b) * second[j + 1][c]) * h * h / 6;
            };
            energy = sample(e, 0);
            force = sample(f, 1);
        }
        const double g = force / r;
        if (!(q > prev_q && std::isfinite(q) && std::isfinite(energy - prev_e) && std::isfinite(g - prev_g)))
        {
            throw std::invalid_argument("PairTable cannot represent squared "
                                        "grid or interpolated values");
        }
        if (k)
            intervals_.push_back({prev_e, energy - prev_e, prev_g, g - prev_g});
        prev_e = energy;
        prev_g = g;
        prev_q = q;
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
    const auto* list = md::PairLoop::covering_list(ctx, rc2);
    if (!list)
        throw std::runtime_error("PairTable requires a NeighborList covering every pair cutoff");
    const auto view = special_.rows(f, *list);
    std::atomic<bool> invalid{false};
    // Equal endpoints give every table the same squared grid. Keep its
    // arithmetic independent of the partner type lookup in that case.
    auto walk = [&]<bool Common> {
        struct Kernel
        {
            Grid shared;
            const Grid* grids;
            const Interval* data;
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
                return {w * (v.g + t * v.dg), w * (v.energy + t * v.de)};
            }
            md::PairTerm operator()(const Grid* row, const md::PairSite& p, const md::PairChunk& /*unused*/) const
            {
                return term(row, p.j, scales ? scales[p.entry] : 1, p.r2);
            }
        };
        const Kernel kernel{grids_.front(), grids_.data(), intervals_.data(), width_, types,
                            bins_,          rc2,           view.scales,       invalid};
        return view.direct ? loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)})
                           : loop_.run(ctx, view.rows, kernel);
    };
    auto totals = common_grid_ ? walk.template operator()<true>() : walk.template operator()<false>();
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("PairTable distance outside interpolation intervals");
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
