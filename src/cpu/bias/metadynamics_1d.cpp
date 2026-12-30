/// @file src/cpu/bias/metadynamics_1d.cpp
#include "atomiverse/cpu/bias/metadynamics_1d.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"
#include "torsion_difference.h"

namespace ATV::cpu::bias
{

namespace
{
void validate_parameters(double height, double sigma, double temperature, double gamma, int pace)
{
    if (!std::isfinite(height) || !std::isfinite(sigma) || !std::isfinite(temperature) || !std::isfinite(gamma) ||
        height <= 0 || sigma <= 0 || temperature <= 0 || gamma < 1 || pace < 1)
        throw std::invalid_argument("Metadynamics1D: invalid parameters");
}

const char* kind(std::size_t count)
{
    switch (count)
    {
    case 2:
        return "distance";
    case 3:
        return "angle";
    case 4:
        return "dihedral";
    default:
        throw std::invalid_argument("MetadynamicsHistory1D: invalid tag count");
    }
}

std::span<const TagInt> history_tags(const CollectiveVariable& cv)
{
    std::span<const TagInt> tags;
    if (!internal::BuiltinCV::visit(cv, [&tags](const auto& ids, auto) { tags = ids; }))
        throw std::invalid_argument("Metadynamics1D: history requires a built-in distance, angle or dihedral");
    return tags;
}
} // namespace

MetadynamicsHistory1D::MetadynamicsHistory1D(std::vector<double> centers, std::vector<double> heights, double sigma,
                                             double height, double temperature, double bias_factor, int pace,
                                             BigInt production_calls, std::string cv_kind, std::vector<TagInt> tags,
                                             std::string units_style, std::optional<units::ReducedReference> reference,
                                             bool periodic)
    : centers_(std::move(centers)), heights_(std::move(heights)), sigma_(sigma), height_(height),
      temperature_(temperature), bias_factor_(bias_factor), pace_(pace), production_calls_(production_calls),
      cv_kind_(std::move(cv_kind)), tags_(std::move(tags)), units_style_(std::move(units_style)),
      reference_(std::move(reference)), periodic_(periodic)
{
    validate_parameters(height, sigma, temperature, bias_factor, pace);
    if (cv_kind_ != kind(tags_.size()))
        throw std::invalid_argument("MetadynamicsHistory1D: CV kind and tag count disagree");
    if (periodic_ && cv_kind_ != "dihedral")
        throw std::invalid_argument("MetadynamicsHistory1D: periodic hills require a dihedral");
    for (const auto tag : tags_)
    {
        if (std::count(tags_.begin(), tags_.end(), tag) != 1)
            throw std::invalid_argument("MetadynamicsHistory1D: tags must be distinct");
    }
    if (units_style_ != "electronic")
        (void)units::parse_style(units_style_);
    if (reference_)
    {
        if (units_style_ != "lj")
            throw std::invalid_argument("MetadynamicsHistory1D: only LJ has reference scales");
        reference_->validate();
    }
    // At call p, count the positive integers k with 1 + k * pace <= p.
    if (production_calls < 0 || centers_.size() != heights_.size() ||
        !std::cmp_equal(centers_.size(), production_calls == 0 ? 0 : (production_calls - 1) / pace))
        throw std::invalid_argument("MetadynamicsHistory1D: inconsistent hill count or production clock");
    for (std::size_t i = 0; i < centers_.size(); ++i)
    {
        if (periodic_ && std::abs(centers_[i]) > units::pi)
            throw std::invalid_argument("MetadynamicsHistory1D: periodic centers must lie in [-pi, pi]");
        if (!std::isfinite(centers_[i]) || !std::isfinite(heights_[i]) || heights_[i] < 0 || heights_[i] > height)
            throw std::invalid_argument("MetadynamicsHistory1D: invalid hill");
    }
}

Metadynamics1D::Metadynamics1D(std::unique_ptr<CollectiveVariable> cv, double height, double sigma, double temperature,
                               double bias_factor, int pace, bool periodic)
    : cv_(std::move(cv)), h0_(height), sigma_(sigma), temperature_(temperature), gamma_(bias_factor), pace_(pace),
      periodic_(periodic)
{
    if (!cv_)
        throw std::invalid_argument("Metadynamics1D: null CV");
    if (periodic_)
        internal::require_dihedral(*cv_);
    validate_parameters(h0_, sigma_, temperature_, gamma_, pace_);
}

MetadynamicsHistory1D Metadynamics1D::history() const
{
    if (!built_)
        throw std::logic_error("Metadynamics1D: run MD before exporting history");
    const auto tags = history_tags(*cv_);
    return {centers_,
            heights_,
            sigma_,
            h0_,
            temperature_,
            gamma_,
            pace_,
            step_,
            kind(tags.size()),
            {tags.begin(), tags.end()},
            units_style_,
            reference_,
            periodic_};
}

void Metadynamics1D::set_history(const MetadynamicsHistory1D& history)
{
    if (built_ || restart_pending_)
        throw std::logic_error("Metadynamics1D: set history once on a fresh bias");
    if (!std::ranges::equal(history.tags(), history_tags(*cv_)) || history.height() != h0_ ||
        history.sigma() != sigma_ || history.temperature() != temperature_ || history.bias_factor() != gamma_ ||
        history.pace() != pace_ || history.periodic() != periodic_)
        throw std::invalid_argument("Metadynamics1D: history CV or bias parameters differ");
    centers_.reserve(history.centers().size());
    heights_.reserve(history.heights().size());
    units_style_ = history.units_style();
    reference_ = history.reference();
    centers_ = history.centers();
    heights_ = history.heights();
    step_ = history.production_calls();
    restart_pending_ = true;
}

void Metadynamics1D::build(const BuildContext& ctx)
{
    if (ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("Metadynamics1D: use a single rank");
    const auto& run_units = ctx.runtime.units;
    if (restart_pending_ && (units_style_ != run_units.name() || reference_ != run_units.reference()))
        throw std::invalid_argument("Metadynamics1D: history units or LJ reference differ");
    rmsd_ = dynamic_cast<const RmsdCV*>(cv_.get());
    if (rmsd_ && (ctx.runtime.units.style == units::Style::lj || ctx.runtime.units.length_from_angstrom.scale() != 1.))
        throw std::invalid_argument("Metadynamics1D: use angstrom run units such as metal for RMSD");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(*cv_, [this]<class CV>(const auto&, std::type_identity<CV>) {
            compact_ = [](const CollectiveVariable& cv, const Frame& f, bool force) {
                return internal::BuiltinCV::evaluate<CV>(cv, f, force, f.block(kAtom_x.block));
            };
        }))
        grad_.resize(3ULL * (rmsd_ ? rmsd_->rows_.size() : ctx.frame.capacity()));
    if (!restart_pending_)
    {
        units_style_ = run_units.name();
        reference_ = run_units.reference();
        centers_.clear();
        heights_.clear();
        step_ = 0;
    }
    built_ = true;
    last_u_ = last_cv_ = 0;
}

void Metadynamics1D::reserve_history(BigInt launches)
{
    if (launches < 0 || launches > std::numeric_limits<BigInt>::max() - step_)
        throw std::overflow_error("Metadynamics1D: production clock overflow");
    // At most ceil(launches / pace) deposits regardless of the starting phase.
    const BigInt extra = launches / pace_ + static_cast<BigInt>(launches % pace_ != 0);
    if (std::cmp_greater(extra, centers_.max_size() - n_hills()))
        throw std::length_error("Metadynamics1D: history too large");
    const auto needed = n_hills() + static_cast<std::size_t>(extra);
    if (needed > std::min(centers_.capacity(), heights_.capacity()))
    {
        const auto capacity = std::max(needed, std::min(centers_.max_size(), 2 * n_hills()));
        centers_.reserve(capacity);
        heights_.reserve(capacity);
    }
}

void Metadynamics1D::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx)
{
    if (!compact_ && !rmsd_)
        grad_.resize(3ULL * ctx.frame.capacity());
}

void Metadynamics1D::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const bool stress = (compact_ != nullptr || rmsd_ != nullptr) && ctx.stress_requested;
    const bool need_gradient = ctx.forces_requested || stress;
    internal::Tuple tuple{};
    if (compact_)
    {
        tuple = compact_(*cv_, f, need_gradient);
        // MD can rebuild after an undefined initial coordinate. Keep the import until evaluation succeeds.
        restart_pending_ = false;
        last_cv_ = tuple.geometry.value;
    }
    else if (rmsd_)
    {
        last_cv_ = rmsd_->residuals(f, need_gradient ? grad_.data() : nullptr, true);
    }
    else
    {
        if (need_gradient && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error("Metadynamics1D: rebuild after Frame capacity growth");
        last_cv_ = cv_->evaluate(f, need_gradient ? grad_.data() : nullptr);
    }

    last_u_ = 0;
    double scale = 0;
    auto sum = [&]<bool periodic> {
        for (std::size_t i = 0; i < n_hills(); ++i)
        {
            // Normalize first so even a width whose square underflows is valid.
            const double d = periodic ? internal::torsion_difference(last_cv_, centers_[i]) : last_cv_ - centers_[i];
            const double z = d / sigma_;
            const double g = heights_[i] * std::exp(-0.5 * z * z);
            last_u_ += g;
            // In the far tail z can be infinite while the Gaussian is zero.
            if (need_gradient && g != 0)
                scale += z * g;
        }
    };
    if (periodic_)
    {
        sum.template operator()<true>();
    }
    else
    {
        sum.template operator()<false>();
    }

    const bool production = !ctx.runtime.exec.initializing_forces && !ctx.runtime.exec.trial_evaluation;
    if (production && step_ > 0 && step_ % pace_ == 0)
    {
        double h = h0_;
        if (gamma_ > 1.0)
        {
            const double kT = ctx.runtime.units.boltzmann_constant() * temperature_;
            h *= std::exp(-last_u_ / ((gamma_ - 1.0) * kT));
        }
        centers_.push_back(last_cv_);
        heights_.push_back(h);
        last_u_ += h; // A hill at its own center has zero slope.
    }
    if (production)
        ++step_;
    f.meta.get(kEnergy) += last_u_;
    if (scale == 0)
        return;
    scale /= sigma_;
    if (rmsd_)
    {
        md::ForceRows out{};
        if (ctx.forces_requested)
            out = {f.span(kAtom_fx).data(), f.span(kAtom_fy).data(), f.span(kAtom_fz).data()};
        rmsd_->add_bias(f, grad_.data(), last_cv_, scale, out, stress ? &f.meta.get(kStress) : nullptr);
        return;
    }
    if (stress)
    {
        md::Voigt6 virial;
        tuple.geometry.virial(tuple.count, scale, virial.v);
        virial.flush_to(f.meta.get(kStress));
    }
    if (!ctx.forces_requested)
        return;
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    const int n = compact_ ? tuple.count : f.nlocal();
    for (int i = 0; i < n; ++i)
    {
        const auto* g = compact_ ? tuple.geometry.gradient[i] : grad_.data() + 3 * static_cast<std::ptrdiff_t>(i);
        const int row = compact_ ? tuple.rows[i] : i;
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}

} // namespace ATV::cpu::bias
