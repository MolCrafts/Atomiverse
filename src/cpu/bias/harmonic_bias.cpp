/// @file src/cpu/bias/harmonic_bias.cpp
#include "atomiverse/cpu/bias/harmonic_bias.h"

#include <cmath>
#include <stdexcept>
#include <typeinfo>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"
#include "torsion_difference.h"

namespace ATV::cpu::bias
{

// Only a bool selects periodic mode. A numeric fourth argument is an upper bound.
template <std::same_as<bool> Periodic>
HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center, Periodic periodic)
    : HarmonicBias(std::move(cv), k, center, std::nullopt)
{
    if (periodic)
    {
        internal::require_dihedral(*std::get<OwnedCV>(cv_));
        // Reduce with the same turn as torsion_difference. A sin/cos round trip
        // can move an exact antipode across the cut and reverse the force.
        lower_ = std::remainder(center, 2 * units::pi);
        periodic_ = true;
    }
    upper_ = lower_;
}

template HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable>, double, double, bool);

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, std::optional<double> lower,
                           std::optional<double> upper)
    : cv_(std::move(cv)), k_(k), lower_(lower), upper_(upper)
{
    if (!std::get<OwnedCV>(cv_))
        throw std::invalid_argument("HarmonicBias: null CV");
    if (!(k_ > 0.0) || !std::isfinite(k_))
        throw std::invalid_argument("HarmonicBias: k must be finite and > 0");
    if (!lower && !upper)
        throw std::invalid_argument("HarmonicBias: provide a center, lower or upper bound");
    if ((lower && !std::isfinite(*lower)) || (upper && !std::isfinite(*upper)))
        throw std::invalid_argument("HarmonicBias: center and bounds must be finite");
    if (lower && upper && *lower >= *upper)
        throw std::invalid_argument("HarmonicBias: require lower < upper, use center for a point");
}

HarmonicBias::HarmonicBias(CoordinationCV cv, double k, double center)
    : cv_(std::move(cv)), k_(k), lower_(center), upper_(center)
{
    if (!(k > 0) || !std::isfinite(k) || !std::isfinite(center))
        throw std::invalid_argument("HarmonicBias: use finite positive k and a finite center for coordination");
}

double HarmonicBias::center() const
{
    if (!lower_ || lower_ != upper_)
        throw std::domain_error("HarmonicBias: use lower and upper for a bounded interval or wall");
    return *lower_;
}

std::span<const GhostField> HarmonicBias::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "CoordinationCV"),
                                         GhostField::read_each_step(kAtom_y, "CoordinationCV"),
                                         GhostField::read_each_step(kAtom_z, "CoordinationCV")};
    return fields;
}

void HarmonicBias::build(const BuildContext& ctx)
{
    if (auto* contacts = std::get_if<CoordinationCV>(&cv_))
    {
        if (ctx.runtime.mpi_size > 1)
            throw std::invalid_argument("CoordinationCV: use a single rank with all atoms");
        contacts->prepare(ctx.frame, grad_);
        compact_ = &HarmonicBias::launch_impl<CoordinationCV>;
        return;
    }
    auto& cv = std::get<OwnedCV>(cv_);
    rmsd_ = dynamic_cast<const RmsdCV*>(cv.get());
    if (rmsd_ && ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("HarmonicBias: use a single rank and whole coordinates for RMSD");
    cv->build(ctx.frame);
    if (!internal::BuiltinCV::visit(
            *cv, [this]<class CV>(const auto&, std::type_identity<CV>) { compact_ = &HarmonicBias::launch_impl<CV>; }))
        grad_.resize(3ULL * (rmsd_ ? rmsd_->rows_.size() : ctx.frame.capacity()));
}

void HarmonicBias::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx)
{
    if (auto* contacts = std::get_if<CoordinationCV>(&cv_))
    {
        contacts->prepare(ctx.frame, grad_);
    }
    else if (!compact_ && !rmsd_)
    {
        grad_.resize(3ULL * ctx.frame.capacity());
    }
}

namespace
{
// Share output handles across windows on this thread. Resolve optional
// fields only on demand, including when the request changes mid-run.
struct Outputs
{
    std::uint64_t revision{};
    MetaRef<double> energy;
    MetaRef<MetaF64x6> stress;
    const Block* owner = nullptr;
    // All three force columns share the Block generation. Check it once
    // before using any pointer, just as for the tuple coordinates.
    std::uint64_t generation = 0;
    double *fx = nullptr, *fy = nullptr, *fz = nullptr;
};
thread_local Outputs out{};

// Resolve once for the first active restraint. A group does not change
// the Frame layout or the requested quantities between tuples.
void resolve_outputs(Frame& f, Block* block, bool force, bool stress)
{
    if (out.revision != f.row_revision() || out.energy.stale())
        out = {f.row_revision(), f.meta.ref(kEnergy), {}};
    if (force)
    {
        auto& atoms = block ? *block : f.block(kAtom_fx.block);
        if (out.owner != &atoms || out.generation != atoms.generation())
        {
            out.owner = nullptr;
            out.fx = atoms.span(kAtom_fx).data();
            out.fy = atoms.span(kAtom_fy).data();
            out.fz = atoms.span(kAtom_fz).data();
            out.generation = atoms.generation();
            out.owner = &atoms;
        }
    }
    if (stress && !out.stress.data())
        out.stress = f.meta.ref(kStress);
}

template <int N>
void scatter(const internal::Tuple& tuple, double scale, bool force, bool stress)
{
    if (stress)
    {
        md::Voigt6 virial;
        tuple.geometry.virial(N, scale, virial.v);
        virial.flush_to(out.stress.get());
    }
    if (!force)
        return;
    auto* fx = out.fx;
    auto* fy = out.fy;
    auto* fz = out.fz;
    for (int i = 0; i < N; ++i)
    {
        const auto* g = tuple.geometry.gradient[i];
        const int row = tuple.rows[i];
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}
} // namespace

double HarmonicBias::displacement(double value)
{
    last_cv_ = value;
    if (!std::isfinite(last_cv_))
        throw std::runtime_error("HarmonicBias: nonfinite collective variable");
    // Signed distance to the allowed interval. At most one wall acts.
    double d = 0.0;
    if (periodic_ && lower_)
    {
        d = internal::torsion_difference(last_cv_, *lower_);
    }
    else if (lower_ && last_cv_ < *lower_)
    {
        d = last_cv_ - *lower_;
    }
    else if (upper_ && last_cv_ > *upper_)
    {
        d = last_cv_ - *upper_;
    }
    last_u_ = 0.5 * k_ * d * d;
    return d;
}

void HarmonicBias::launch(const LaunchContext& ctx)
{
    if (compact_)
    {
        (this->*compact_)(ctx);
    }
    else
    {
        launch_impl<CollectiveVariable>(ctx);
    }
}

// Keep the tuple extent visible through the virial and force contractions.
// Custom and coordination CVs use a dense gradient in Frame row order.
template <class CV>
void HarmonicBias::launch_impl(const LaunchContext& ctx)
{
    constexpr bool contacts = std::is_same_v<CV, CoordinationCV>;
    constexpr bool dense = contacts || std::is_same_v<CV, CollectiveVariable>;
    auto& f = ctx.frame;
    const bool force = ctx.forces_requested;
    const bool stress = (!dense || contacts || rmsd_) && ctx.stress_requested;
    const bool need_gradient = force || stress;
    Block* block = nullptr;
    internal::Tuple tuple{};
    md::Voigt6 strain;
    double value = 0.0;
    if constexpr (!dense)
    {
        block = &f.block(kAtom_x.block);
        tuple = internal::BuiltinCV::evaluate<CV>(*std::get<OwnedCV>(cv_), f, need_gradient, *block);
        value = tuple.geometry.value;
    }
    else
    {
        const auto chunks = contacts ? std::get<CoordinationCV>(cv_).partials_.size() : 1;
        if (!rmsd_ && need_gradient && grad_.size() < 3ULL * f.nlocal() * chunks)
            throw std::runtime_error("HarmonicBias: rebuild after Frame capacity growth");
        auto* output = need_gradient ? grad_.data() : nullptr;
        if constexpr (contacts)
        {
            value = std::get<CoordinationCV>(cv_).evaluate(ctx, force ? output : nullptr, stress ? &strain : nullptr);
        }
        else
        {
            value = rmsd_ ? rmsd_->residuals(f, output, true) : std::get<OwnedCV>(cv_)->evaluate(f, output);
        }
    }
    const double d = displacement(value);
    if (d == 0.0)
        return;
    resolve_outputs(f, block, force, stress);
    out.energy.get() += last_u_;
    const double scale = -k_ * d;
    if constexpr (contacts)
    {
        if (stress)
        {
            for (double& v : strain.v)
                v *= scale;
            strain.flush_to(out.stress.get());
        }
    }
    if constexpr (!dense)
    {
        scatter<internal::BuiltinCV::count<CV>>(tuple, scale, force, stress);
    }
    else if (rmsd_ && need_gradient)
    {
        rmsd_->add_bias(f, grad_.data(), last_cv_, scale,
                        force ? md::ForceRows{out.fx, out.fy, out.fz} : md::ForceRows{},
                        stress ? &out.stress.get() : nullptr);
    }
    else if (force)
    {
        const int n = f.nlocal();
        for (int i = 0; i < n; ++i)
        {
            const auto* g = grad_.data() + 3 * static_cast<std::ptrdiff_t>(i);
            out.fx[i] += scale * g[0];
            out.fy[i] += scale * g[1];
            out.fz[i] += scale * g[2];
        }
    }
}

HarmonicWindows::HarmonicWindows(std::vector<std::shared_ptr<HarmonicBias>> windows) : windows_(std::move(windows))
{
    if (windows_.empty())
        throw std::invalid_argument("HarmonicWindows: provide at least one window");
    entries_.reserve(windows_.size());
    for (const auto& window : windows_)
    {
        // Grouped dispatch calls the compact kernel directly, bypassing virtual build and launch.
        auto* bias = window.get();
        if (!bias || typeid(*bias) != typeid(HarmonicBias))
            throw std::invalid_argument("HarmonicWindows: provide built-in HarmonicBias objects");
        const auto* cv = std::get_if<HarmonicBias::OwnedCV>(&bias->cv_);
        if (!cv || !internal::BuiltinCV::visit(**cv, [this, bias](const auto& tags, auto) {
                entries_.push_back({bias, static_cast<int>(std::size(tags))});
                for (auto tag : tags)
                    rows_.try_emplace(tag, -1);
            }))
            throw std::invalid_argument("HarmonicWindows: use distance, angle or dihedral windows");
    }
}

void HarmonicWindows::build(const BuildContext& ctx)
{
    // An independent evaluation imports a fresh Frame. Reuse the plan
    // only after comparing its entire owned tag sequence.
    internal::owned_tags.tags.reserve(ctx.frame.nlocal());
    resolve(ctx.frame);
}

void HarmonicWindows::resolve(const Frame& frame)
{
    if (internal::owned_tags.unchanged(frame, revision_))
    {
        revision_ = frame.row_revision();
        return;
    }
    // O(atoms + windows), including uniqueness checks for selected tags only.
    // The map owns all its entries before the first launch, even after sorting.
    for (auto& entry : rows_)
        entry.second = -1;
    const auto* tags = internal::columns.tags(frame);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto it = rows_.find(tags[i]);
        if (it == rows_.end())
            continue;
        if (it->second >= 0)
            throw std::runtime_error("HarmonicWindows: ambiguous local atom tag");
        it->second = i;
    }
    if (std::ranges::any_of(rows_, [](const auto& entry) { return entry.second < 0; }))
        throw std::runtime_error("HarmonicWindows: missing tag, provide all selected atoms locally");
    for (auto& entry : entries_)
    {
        internal::BuiltinCV::visit(*std::get<HarmonicBias::OwnedCV>(entry.window->cv_), [&](const auto& ids, auto) {
            for (int i = 0; i < entry.count; ++i)
                entry.rows[i] = rows_.at(ids[i]);
        });
    }
    revision_ = frame.row_revision();
}

void HarmonicWindows::launch(const LaunchContext& ctx)
{
    if (revision_ != ctx.frame.row_revision())
        resolve(ctx.frame);
    auto& frame = ctx.frame;
    auto& atoms = frame.block(kAtom_x.block);
    const auto positions = internal::columns.positions(frame, &atoms);
    const bool force = ctx.forces_requested;
    const bool stress = ctx.stress_requested;
    bool resolved = false;
    const auto apply = [&]<int N>(const Entry& entry) {
        const auto tuple = internal::compact<N>(frame, positions, entry.rows, force || stress);
        auto& window = *entry.window;
        const double d = window.displacement(tuple.geometry.value);
        if (d == 0.0)
            return;
        if (!resolved)
        {
            resolve_outputs(frame, &atoms, force, stress);
            resolved = true;
        }
        out.energy.get() += window.last_u_;
        scatter<N>(tuple, -window.k_ * d, force, stress);
    };
    for (const auto& entry : entries_)
    {
        if (entry.count == 2)
        {
            apply.template operator()<2>(entry);
        }
        else if (entry.count == 3)
        {
            apply.template operator()<3>(entry);
        }
        else
        {
            apply.template operator()<4>(entry);
        }
    }
}

} // namespace ATV::cpu::bias
