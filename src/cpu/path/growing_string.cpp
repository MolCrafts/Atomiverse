#include "atomiverse/cpu/path/growing_string.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/driver/criteria.h"

namespace ATV::cpu::path
{
GrowingString::GrowingString(double spacing, double step, BigInt max_iter, double f_tol)
    : spacing_(spacing), step_(step), max_iter_(max_iter), f_tol_(f_tol)
{
    internal::validate_string(3, step, max_iter, f_tol);
    if (!std::isfinite(spacing) || spacing <= 0)
        throw std::invalid_argument("GrowingString requires finite spacing > 0");
}

void GrowingString::install_defaults()
{
    StaticForces::install_defaults();
    if (!has_convergence_criterion())
        add_criterion(AllReplicasConverged{});
}

void GrowingString::clear_results()
{
    images_.clear();
    joined_ = false;
}

void GrowingString::image(int i, Frame& out) const
{
    if (images_.empty())
        throw std::runtime_error("GrowingString: run first");
    out = images_.at(static_cast<size_t>(i));
}

double GrowingString::energy(int i) const
{
    if (images_.empty())
        throw std::runtime_error("GrowingString: run first");
    return images_.at(static_cast<size_t>(i)).meta.get(kEnergy);
}

double GrowingString::max_energy() const
{
    if (images_.empty())
        throw std::runtime_error("GrowingString: run first");
    return std::ranges::max_element(images_, {}, [](const Frame& f) { return f.meta.get(kEnergy); })->meta.get(kEnergy);
}

std::vector<double> GrowingString::projected_force(int i) const
{
    if (!joined_)
        throw std::runtime_error("GrowingString: run to a joined band first");
    return band_.projected_force(i);
}

BigInt GrowingString::run(const Frame& start, const Frame& end)
{
    clear_results();
    internal::validate_endpoints(start, end, true);
    cpu::internal::BandRows rows;
    rows.build(start, end, has_neighbor_list());
    std::vector<Frame> left;
    std::vector<Frame> right;
    left.push_back(start);
    right.push_back(end);
    std::vector<double> chord(size_t{3} * start.nlocal());
    std::vector<double> normal(chord.size());
    const auto positions = [](const Frame& f) -> internal::Positions {
        return {f.span(kAtom_x).data(), f.span(kAtom_y).data(), f.span(kAtom_z).data()};
    };
    auto gap_squared = [&] {
        return internal::string_chord(rows, positions(left.back()), positions(right.back()), chord);
    };
    double gap2 = gap_squared();
    // Each pair closes at least h of the gap even with two h/2 relaxations.
    if (!(gap2 > 0) || !std::isfinite(gap2) || std::sqrt(gap2) / spacing_ > (std::numeric_limits<int>::max() - 3) / 2.0)
        throw std::invalid_argument("GrowingString needs distinct endpoints and a representable image count");

    Session session(*this, start);
    BigInt sweeps = 0;
    while (sweeps < max_iter_)
    {
        const double gap = std::sqrt(gap2);
        // Allow accumulated rounding of the two fronts at the last full interval.
        if (gap * 0.5 <= spacing_ * (1 + 8 * std::numeric_limits<double>::epsilon() * (1 + sweeps)))
            break;
        auto insert = [&](const Frame& from, const Frame& to) {
            Frame tip(from);
            rows.interpolate(tip, from, to, spacing_ / gap);
            evaluate(tip);
            normal = chord;
            const internal::Forces force{tip.span(kAtom_fx).data(), tip.span(kAtom_fy).data(),
                                         tip.span(kAtom_fz).data()};
            const double norm = internal::project_normal(rows, force, gap2, normal);
            if (!std::isfinite(norm))
                throw std::domain_error("GrowingString: nonfinite tip projection");
            if (norm > 0)
            {
                const double scale = std::min(step_, 0.5 * spacing_ / norm);
                for (int d = 0; d < 3; ++d)
                {
                    auto x = tip.span(internal::kPosition[d]);
                    for (int j = 0; j < rows.size(); ++j)
                    {
                        const int a = rows[j];
                        x[a] = std::fma(scale, normal[3 * a + d], x[a]);
                    }
                }
            }
            return tip;
        };
        // Both insertions use the same unrelaxed chord.
        auto next_left = insert(left.back(), right.back());
        right.push_back(insert(right.back(), left.back()));
        left.push_back(std::move(next_left));
        ++sweeps;
        const double next = gap_squared();
        if (!std::isfinite(next) || next >= gap2)
            throw std::domain_error("GrowingString: spacing cannot advance the fronts at this precision");
        gap2 = next;
    }

    const bool joined = sweeps < max_iter_;
    left.reserve(left.size() + right.size() + static_cast<size_t>(joined));
    if (joined)
    {
        Frame middle(left.back());
        rows.interpolate(middle, left.back(), right.back(), 0.5);
        left.push_back(std::move(middle));
    }
    for (auto& image : std::views::reverse(right))
        left.push_back(std::move(image));

    auto evaluate_band = [&] {
        for (auto& image : left)
            evaluate(image);
    };
    if (!joined)
    {
        evaluate_band();
    }
    else
    {
        band_.prepare(left, rows, true);
        // Projection also prepares the next simultaneous trial step in scratch.
        auto check = [&] {
            band_.redistribute(left, rows);
            evaluate_band();
            band_.project(left, rows, step_, f_tol_, metrics());
            const auto top = std::ranges::max_element(left, {}, [](const Frame& f) { return f.meta.get(kEnergy); });
            metrics().energy = top->meta.get(kEnergy);
            return judge(sweeps, *top);
        };
        // The initial check and, if needed, one update share the joining sweep.
        if (check() == Verdict::Continue)
        {
            do
            {
                const auto verdict = check();
                ++sweeps;
                if (verdict != Verdict::Continue)
                    break;
            } while (sweeps < max_iter_);
        }
        else
        {
            ++sweeps;
        }
    }
    session.close();
    images_ = std::move(left);
    joined_ = joined;
    return sweeps;
}
} // namespace ATV::cpu::path
