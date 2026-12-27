/// @file src/cpu/bias/harmonic_bias.cpp
#include "atomiverse/cpu/bias/harmonic_bias.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k,
                           double center)
    : cv_(std::move(cv)), k_(k), center_(center) {
    if (!cv_)
        throw std::invalid_argument("HarmonicBias: null CV");
    if (!(k_ > 0.0))
        throw std::invalid_argument("HarmonicBias: k must be > 0");
}

void HarmonicBias::build(const BuildContext& ctx) {
    rmsd_ = dynamic_cast<const RmsdCV*>(cv_.get());
    if (rmsd_ && ctx.runtime.mpi_size > 1)
        throw std::invalid_argument(
            "HarmonicBias: use a single rank and whole coordinates for RMSD");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(
            *cv_, [this]<class CV>(const auto&, std::type_identity<CV>) {
                compact_ = &HarmonicBias::launch_impl<CV>;
            }))
        grad_.resize(3ULL * ctx.frame.capacity());
}

void HarmonicBias::invalidate_inputs(InputChange, const BuildContext& ctx) {
    if (!compact_)
        grad_.resize(3ULL * ctx.frame.capacity());
}

namespace {
// Share output handles across windows on this thread. Resolve optional
// fields only on demand, including when the request changes mid-run.
struct Outputs {
    std::uint64_t revision;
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

void HarmonicBias::launch(const LaunchContext& ctx) {
    if (compact_)
        (this->*compact_)(ctx);
    else
        launch_impl<CollectiveVariable>(ctx);
}

// Keep the tuple extent visible through the virial and force contractions.
// Custom CVs and RMSD retain the dense gradient protocol.
template <class CV>
void HarmonicBias::launch_impl(const LaunchContext& ctx) {
    constexpr bool dense = std::is_same_v<CV, CollectiveVariable>;
    auto& f = ctx.frame;
    const bool force = ctx.forces_requested;
    const bool stress = (!dense || rmsd_) && ctx.stress_requested;
    const bool need_gradient = force || stress;
    Block* block = nullptr;
    internal::Tuple tuple{};
    if constexpr (!dense) {
        block = &f.block(kAtom_x.block);
        tuple =
            internal::BuiltinCV::evaluate<CV>(*cv_, f, need_gradient, *block);
        last_cv_ = tuple.geometry.value;
    } else {
        if (need_gradient && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error(
                "HarmonicBias: rebuild after Frame capacity growth");
        last_cv_ = cv_->evaluate(f, need_gradient ? grad_.data() : nullptr);
    }
    const double d = last_cv_ - center_;
    last_u_ = 0.5 * k_ * d * d;
    if (out.revision != f.row_revision() || out.energy.stale())
        out = {f.row_revision(), f.meta.ref(kEnergy), {}};
    out.energy.get() += last_u_;
    const double scale = -k_ * d;
    if (stress) {
        md::Voigt6 virial;
        if constexpr (dense) {
            // The fit is stationary and net force vanishes. Use a nearby
            // origin and only this restraint's contribution to each force.
            const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                       z = f.span(kAtom_z);
            const int first = rmsd_->rows_.front();
            for (int i : rmsd_->rows_) {
                const auto* g = grad_.data() + 3 * i;
                virial.add_pair(x[i] - x[first], y[i] - y[first],
                                z[i] - z[first], scale * g[0], scale * g[1],
                                scale * g[2]);
            }
        } else {
            tuple.geometry.virial(internal::BuiltinCV::count<CV>, scale,
                                  virial.v);
        }
        if (!out.stress.data())
            out.stress = f.meta.ref(kStress);
        virial.flush_to(out.stress.get());
    }
    if (!force)
        return;
    auto& atoms = block ? *block : f.block(kAtom_fx.block);
    if (out.owner != &atoms || out.generation != atoms.generation()) {
        out.owner = nullptr;
        out.fx = atoms.span(kAtom_fx).data();
        out.fy = atoms.span(kAtom_fy).data();
        out.fz = atoms.span(kAtom_fz).data();
        out.generation = atoms.generation();
        out.owner = &atoms;
    }
    auto* fx = out.fx;
    auto* fy = out.fy;
    auto* fz = out.fz;
    int n;
    if constexpr (dense)
        n = f.nlocal();
    else
        n = internal::BuiltinCV::count<CV>;
    for (int i = 0; i < n; ++i) {
        const auto* g =
            !dense ? tuple.geometry.gradient[i] : grad_.data() + 3 * i;
        const int row = !dense ? tuple.rows[i] : i;
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}

} // namespace bias
} // namespace cpu
} // namespace ATV
