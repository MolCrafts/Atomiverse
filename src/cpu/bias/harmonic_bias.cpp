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

namespace ATV::cpu::bias
{

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center)
    : HarmonicBias(std::move(cv), k, center, std::nullopt)
{
    upper_ = center;
}

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, std::optional<double> lower,
                           std::optional<double> upper)
    : cv_(std::move(cv)), k_(k), lower_(lower), upper_(upper)
{
    if (!cv_)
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

void HarmonicBias::build(const BuildContext& ctx)
{
    rmsd_ = dynamic_cast<const RmsdCV*>(cv_.get());
    if (rmsd_ && ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("HarmonicBias: use a single rank and whole coordinates for RMSD");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(
            *cv_, [this]<class CV>(const auto&, std::type_identity<CV>) { compact_ = &HarmonicBias::launch_impl<CV>; }))
        grad_.resize(3ULL * (rmsd_ ? rmsd_->rows_.size() : ctx.frame.capacity()));
}

void HarmonicBias::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx)
{
    if (!compact_ && !rmsd_)
        grad_.resize(3ULL * ctx.frame.capacity());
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
} // namespace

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
// Only custom CVs need a dense gradient in Frame row order.
template <class CV>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel; each CV compiles only its own branches
void HarmonicBias::launch_impl(const LaunchContext& ctx)
{
    constexpr bool dense = std::is_same_v<CV, CollectiveVariable>;
    auto& f = ctx.frame;
    const bool force = ctx.forces_requested;
    const bool stress = (!dense || rmsd_) && ctx.stress_requested;
    const bool need_gradient = force || stress;
    Block* block = nullptr;
    internal::Tuple tuple{};
    if constexpr (!dense)
    {
        block = &f.block(kAtom_x.block);
        tuple = internal::BuiltinCV::evaluate<CV>(*cv_, f, need_gradient, *block);
        last_cv_ = tuple.geometry.value;
    }
    else
    {
        if (!rmsd_ && need_gradient && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error("HarmonicBias: rebuild after Frame capacity growth");
        auto* output = need_gradient ? grad_.data() : nullptr;
        last_cv_ = rmsd_ ? rmsd_->residuals(f, output, true) : cv_->evaluate(f, output);
    }
    if (!std::isfinite(last_cv_))
        throw std::runtime_error("HarmonicBias: nonfinite collective variable");
    // Signed distance to the allowed interval. At most one wall acts.
    double d = 0.0;
    if (lower_ && last_cv_ < *lower_)
    {
        d = last_cv_ - *lower_;
    }
    else if (upper_ && last_cv_ > *upper_)
    {
        d = last_cv_ - *upper_;
    }
    last_u_ = 0.5 * k_ * d * d;
    if (d == 0.0)
        return;
    if (out.revision != f.row_revision() || out.energy.stale())
        out = {f.row_revision(), f.meta.ref(kEnergy), {}};
    out.energy.get() += last_u_;
    const double scale = -k_ * d;
    if (!need_gradient)
        return;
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
    if constexpr (dense)
    {
        if (rmsd_)
        {
            rmsd_->add_bias(f, grad_.data(), last_cv_, scale,
                            force ? md::ForceRows{out.fx, out.fy, out.fz} : md::ForceRows{},
                            stress ? &out.stress.get() : nullptr);
            return;
        }
    }
    else if (stress)
    {
        md::Voigt6 virial;
        tuple.geometry.virial(internal::BuiltinCV::count<CV>, scale, virial.v);
        virial.flush_to(out.stress.get());
    }
    if (!force)
        return;
    auto* fx = out.fx;
    auto* fy = out.fy;
    auto* fz = out.fz;
    int n = 0;
    if constexpr (dense)
    {
        n = f.nlocal();
    }
    else
    {
        n = internal::BuiltinCV::count<CV>;
    }
    for (int i = 0; i < n; ++i)
    {
        const auto* g = !dense ? tuple.geometry.gradient[i] : grad_.data() + 3 * static_cast<std::ptrdiff_t>(i);
        const int row = !dense ? tuple.rows[i] : i;
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}

HarmonicWindows::HarmonicWindows(std::vector<std::shared_ptr<HarmonicBias>> windows) : windows_(std::move(windows))
{
    if (windows_.empty())
        throw std::invalid_argument("HarmonicWindows: provide at least one window");
    for (const auto& window : windows_)
    {
        // Grouped dispatch calls the compact kernel directly, bypassing virtual build and launch.
        const auto* bias = window.get();
        if (!bias || typeid(*bias) != typeid(HarmonicBias))
            throw std::invalid_argument("HarmonicWindows: provide built-in HarmonicBias objects");
        if (!internal::BuiltinCV::visit(*bias->cv_, [this](const auto& tags, auto) {
                for (auto tag : tags)
                    rows_.try_emplace(tag, -1);
            }))
            throw std::invalid_argument("HarmonicWindows: use distance, angle or dihedral windows");
    }
}

void HarmonicWindows::build(const BuildContext& ctx)
{
    revision_ = 0;
    resolve(ctx.frame);
}

void HarmonicWindows::resolve(const Frame& frame)
{
    // Halo refreshes advance the revision even when every owned tag stayed
    // in place. The individual tuples consume the same checked predecessor.
    if (internal::owned_tags.unchanged(frame, revision_))
    {
        revision_ = frame.row_revision();
        return;
    }
    // O(atoms + windows), including uniqueness checks for selected tags only.
    // The map owns all its entries before the first launch, even after sorting.
    for (auto& entry : rows_)
        entry.second = -1;
    const auto tags = frame.span(kAtom_tag);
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
    for (const auto& window : windows_)
    {
        internal::BuiltinCV::visit(*window->cv_, [&]<class CV>(const auto&, std::type_identity<CV>) {
            internal::BuiltinCV::bind<CV>(*window->cv_, rows_, frame.row_revision());
            window->compact_ = &HarmonicBias::launch_impl<CV>;
        });
    }
    revision_ = frame.row_revision();
}

void HarmonicWindows::launch(const LaunchContext& ctx)
{
    if (revision_ != ctx.frame.row_revision())
        resolve(ctx.frame);
    for (const auto& window : windows_)
        (window.get()->*window->compact_)(ctx);
}

} // namespace ATV::cpu::bias
