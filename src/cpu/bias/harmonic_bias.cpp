/// @file src/cpu/bias/harmonic_bias.cpp
#include "atomiverse/cpu/bias/harmonic_bias.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV::cpu::bias
{

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center)
    : cv_(std::move(cv)), k_(k), center_(center)
{
    if (!std::get<OwnedCV>(cv_))
        throw std::invalid_argument("HarmonicBias: null CV");
    if (!(k_ > 0.0))
        throw std::invalid_argument("HarmonicBias: k must be > 0");
}

HarmonicBias::HarmonicBias(CoordinationCV cv, double k, double center) : cv_(std::move(cv)), k_(k), center_(center)
{
    if (!(k > 0) || !std::isfinite(k) || !std::isfinite(center))
        throw std::invalid_argument("HarmonicBias: use finite positive k and a finite center for coordination");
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
// Custom and coordination CVs use a dense gradient in Frame row order.
template <class CV>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel; each CV compiles only its own branches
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
    if constexpr (!dense)
    {
        block = &f.block(kAtom_x.block);
        tuple = internal::BuiltinCV::evaluate<CV>(*std::get<OwnedCV>(cv_), f, need_gradient, *block);
        last_cv_ = tuple.geometry.value;
    }
    else
    {
        const auto chunks = contacts ? std::get<CoordinationCV>(cv_).partials_.size() : 1;
        if (!rmsd_ && need_gradient && grad_.size() < 3ULL * f.nlocal() * chunks)
            throw std::runtime_error("HarmonicBias: rebuild after Frame capacity growth");
        auto* output = need_gradient ? grad_.data() : nullptr;
        if constexpr (contacts)
        {
            last_cv_ =
                std::get<CoordinationCV>(cv_).evaluate(ctx, force ? output : nullptr, stress ? &strain : nullptr);
        }
        else
        {
            last_cv_ = rmsd_ ? rmsd_->residuals(f, output, true) : std::get<OwnedCV>(cv_)->evaluate(f, output);
        }
    }
    const double d = last_cv_ - center_;
    last_u_ = 0.5 * k_ * d * d;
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
        if constexpr (contacts)
        {
            if (stress)
            {
                for (double& v : strain.v)
                    v *= scale;
                strain.flush_to(out.stress.get());
            }
        }
        else if (rmsd_)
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

} // namespace ATV::cpu::bias
