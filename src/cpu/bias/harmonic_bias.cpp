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
        auto* output = need_gradient ? grad_.data() : nullptr;
        last_cv_ = rmsd_ ? rmsd_->residuals(f, output, true)
                         : cv_->evaluate(f, output);
    }
    const double d = last_cv_ - center_;
    last_u_ = 0.5 * k_ * d * d;
    if (out.revision != f.row_revision() || out.energy.stale())
        out = {f.row_revision(), f.meta.ref(kEnergy), {}};
    out.energy.get() += last_u_;
    const double scale = -k_ * d;
    if (!need_gradient)
        return;
    if (force) {
        auto& atoms = block ? *block : f.block(kAtom_fx.block);
        if (out.owner != &atoms || out.generation != atoms.generation()) {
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
    if constexpr (dense) {
        if (rmsd_) {
            // Fold normalization into the one selected-row traversal shared
            // by forces and virial. A rigid fit has zero force even at a
            // nonzero restraint center.
            const auto& rows = rmsd_->rows_;
            const double factor =
                last_cv_ == 0 ? 0 : scale / (rows.size() * last_cv_);
            const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                       z = f.span(kAtom_z);
            const int first = rows.front();
            md::Voigt6 virial;
            for (std::size_t a = 0; a < rows.size(); ++a) {
                const int i = rows[a];
                const double fx = factor * grad_[a],
                             fy = factor * grad_[rows.size() + a],
                             fz = factor * grad_[2 * rows.size() + a];
                if (stress)
                    virial.add_pair(x[i] - x[first], y[i] - y[first],
                                    z[i] - z[first], fx, fy, fz);
                if (force) {
                    out.fx[i] += fx;
                    out.fy[i] += fy;
                    out.fz[i] += fz;
                }
            }
            if (stress)
                virial.flush_to(out.stress.get());
            return;
        }
    } else if (stress) {
        md::Voigt6 virial;
        tuple.geometry.virial(internal::BuiltinCV::count<CV>, scale, virial.v);
        virial.flush_to(out.stress.get());
    }
    if (!force)
        return;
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
