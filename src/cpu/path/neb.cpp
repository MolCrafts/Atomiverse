/// @file cpu/path/neb.cpp
/// @brief CI-NEB coupling + band L-BFGS.

#include "atomiverse/cpu/path/neb.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu::path
{

namespace
{

/// The band this component is coupling. Throws rather than returning null: a coupling
/// component registered on anything but a PathDriver has no replicas to couple, and the
/// alternative to throwing is silently computing a tangent from one image and itself.
template <class Context>
cpu::ReplicaSet& band_of(const Context& ctx, const char* who)
{
    cpu::ReplicaSet* b = ctx.runtime.path.replicas;
    if (!b)
    {
        throw std::runtime_error(std::string(who) + ": no replica band on the context — this component only works "
                                                    "inside a "
                                                    "PathDriver, which is what publishes ctx.path.replicas");
    }
    return *b;
}

} // namespace

void NebCoupling::build(const cpu::BuildContext& ctx)
{
    rows_.build(band_of(ctx, "NebCoupling"));
    tangent_.resize(std::size_t{3} * rows_.size());
}

void NebCoupling::launch(const cpu::LaunchContext& ctx)
{
    cpu::ReplicaSet& band = band_of(ctx, "NebCoupling");
    const int n_img = band.size();
    const int n = band.frame(0).nlocal();

    // The climbing image is the highest-energy one — but only once the band has had a
    // few iterations to relax. See the ctor doc: climbing from a raw interpolation sends
    // the wrong image uphill in the wrong direction.
    undefined_tangent_ = false;
    climb_idx_ = -1;
    if (climbing_ && ctx.step >= climb_after_)
    {
        int hi = 1;
        for (int i = 2; i < n_img - 1; ++i)
        {
            if (band.frame(i).meta.get(kEnergy) > band.frame(hi).meta.get(kEnergy))
                hi = i;
        }
        if (n_img > 2)
            climb_idx_ = hi;
    }

    // Endpoints are the given reactant and product: frozen.
    for (const int e : {0, n_img - 1})
    {
        auto& f = band.frame(e);
        AccReal* __restrict sp_fx = f.span(kAtom_fx);
        AccReal* __restrict sp_fy = f.span(kAtom_fy);
        AccReal* __restrict sp_fz = f.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            sp_fx[i] = 0.0;
            sp_fy[i] = 0.0;
            sp_fz[i] = 0.0;
        }
    }

    for (int im = 1; im < n_img - 1; ++im)
    {
        // Three DISTINCT frames this iteration — each gets its own uniquely-named
        // span pointers below. Never share a pointer name across prev/cur/next: doing
        // so would silently turn e.g. `next.x[i] - cur.x[i]` into `p[i] - p[i]` == 0.
        auto& prev = band.frame(im - 1);
        auto& cur = band.frame(im);
        auto& next = band.frame(im + 1);

        // Clear reactions even if the improved tangent is undefined.
        rows_.clear_reactions(cur);

        // Hoisted once per image iteration (this loop's launch boundary — the frame
        // identity changes every iteration).
        const StorageReal* __restrict prev_x = prev.span(kAtom_x);
        const StorageReal* __restrict prev_y = prev.span(kAtom_y);
        const StorageReal* __restrict prev_z = prev.span(kAtom_z);
        const StorageReal* __restrict cur_x = cur.span(kAtom_x);
        const StorageReal* __restrict cur_y = cur.span(kAtom_y);
        const StorageReal* __restrict cur_z = cur.span(kAtom_z);
        AccReal* __restrict cur_fx = cur.span(kAtom_fx);
        AccReal* __restrict cur_fy = cur.span(kAtom_fy);
        AccReal* __restrict cur_fz = cur.span(kAtom_fz);
        const StorageReal* __restrict next_x = next.span(kAtom_x);
        const StorageReal* __restrict next_y = next.span(kAtom_y);
        const StorageReal* __restrict next_z = next.span(kAtom_z);

        const double v_prev = prev.meta.get(kEnergy);
        const double v_cur = cur.meta.get(kEnergy);
        const double v_next = next.meta.get(kEnergy);

        // ── Improved tangent (Henkelman & Jónsson 2000, JCP 113, 9978) ──────────
        //
        // The obvious tangent — the normalized (R_{i+1} - R_{i-1}) bisector — develops
        // kinks wherever the band is stiff, and the kinks then get amplified by the
        // spring force. The improved estimate simply picks the neighbour that is UPHILL
        // in energy, so the tangent always leans toward the barrier.
        double w_next = 1.0;
        double w_prev = 1.0;
        if (v_next > v_cur && v_cur > v_prev)
        {
            w_prev = 0.0;
        }
        else if (v_next < v_cur && v_cur < v_prev)
        {
            w_next = 0.0;
        }
        else
        {
            // Only the ratio matters for the direction. A flat triplet has
            // no energy weights and therefore no improved tangent.
            const double dv_next = std::abs(v_next - v_cur);
            const double dv_prev = std::abs(v_prev - v_cur);
            const double dv_max = std::max(dv_next, dv_prev);
            if (dv_max == 0.0 || !std::isfinite(dv_max))
            {
                undefined_tangent_ = true;
                continue;
            }
            const double ratio = std::min(dv_next, dv_prev) / dv_max;
            if (v_next > v_prev)
            {
                w_prev = ratio;
            }
            else
            {
                w_next = ratio;
            }
        }

        double d_next = 0.0;
        double d_prev = 0.0;
        for (int j = 0; j < rows_.size(); ++j)
        {
            const int i = rows_[j];
            const double ax = next_x[i] - cur_x[i];
            const double ay = next_y[i] - cur_y[i];
            const double az = next_z[i] - cur_z[i];
            d_next += ax * ax + ay * ay + az * az;
            const double bx = cur_x[i] - prev_x[i];
            const double by = cur_y[i] - prev_y[i];
            const double bz = cur_z[i] - prev_z[i];
            d_prev += bx * bx + by * by + bz * bz;
            tangent_[j * 3 + 0] = w_next * ax + w_prev * bx;
            tangent_[j * 3 + 1] = w_next * ay + w_prev * by;
            tangent_[j * 3 + 2] = w_next * az + w_prev * bz;
        }
        d_next = std::sqrt(d_next);
        d_prev = std::sqrt(d_prev);
        double norm = 0.0;
        for (const double t : tangent_)
            norm += t * t;
        norm = std::sqrt(norm);
        // Detect cancellation relative to the lengths of the weighted steps.
        const double scale = w_next * d_next + w_prev * d_prev;
        if (norm <= 1e-12 * scale || !std::isfinite(norm))
        {
            undefined_tangent_ = true;
            continue; // Preserve the native coincident-image convention.
        }
        for (double& t : tangent_)
            t /= norm;

        // ── Project the true force ──────────────────────────────────────────────
        double f_dot_tau = 0.0;
        for (int j = 0; j < rows_.size(); ++j)
        {
            const int i = rows_[j];
            f_dot_tau +=
                cur_fx[i] * tangent_[j * 3 + 0] + cur_fy[i] * tangent_[j * 3 + 1] + cur_fz[i] * tangent_[j * 3 + 2];
        }

        // Replace the parallel force with the spring force, or reverse it
        // without a spring on the climbing image.
        const double correction = im == climb_idx_ ? -2.0 * f_dot_tau : k_ * (d_next - d_prev) - f_dot_tau;
        for (int j = 0; j < rows_.size(); ++j)
        {
            const int i = rows_[j];
            cur_fx[i] += correction * tangent_[j * 3 + 0];
            cur_fy[i] += correction * tangent_[j * 3 + 1];
            cur_fz[i] += correction * tangent_[j * 3 + 2];
        }
    }
}

void BandLBFGS::build(const cpu::BuildContext& ctx)
{
    auto& band = band_of(ctx, "BandLBFGS");
    rows_.build(band);
    if (rows_.size() > std::numeric_limits<int>::max() / 3 / band.size())
        throw std::invalid_argument("Band exceeds L-BFGS capacity");
    const int stride = 3 * rows_.size();
    const int dim = band.size() * stride;
    // Keep the full evaluated snapshot for export. Frozen endpoints have zero
    // gradient and displacement, so their entries vanish from every L-BFGS
    // dot product. Only the contiguous interior needs history and a direction.
    const int active = dim - 2 * stride;
    // Each rank has the complete band, so the reduction is the identity.
    hist_.reset();
    if (active > 0)
        hist_ = std::make_unique<cpu::minimizer::LbfgsHistory>(memory_, active, [](double v) { return v; });
    x_.resize(dim);
    g_.resize(dim);
    dir_.resize(active);
    image_max_force_.resize(band.size());
    max_force_ = 0.0;
}

void BandLBFGS::launch(const cpu::LaunchContext& ctx)
{
    auto& band = band_of(ctx, "BandLBFGS");
    const int n_img = band.size();
    const int n = rows_.size();

    if (ctx.at(ATV::path::Phase::convergence_check))
    {
        // Judged on the forces of this iteration, i.e. on the geometry before search_direction
        // moved it.
        // The endpoints are frozen and count as converged.
        band.set_converged(0, true);
        band.set_converged(n_img - 1, true);
        for (int im = 1; im < n_img - 1; ++im)
            band.set_converged(im, image_max_force_[im] < ftol_);
        return;
    }

    // ── search_direction ───────────────────────────────────────────────────────
    max_force_ = 0.0;
    for (int im = 0; im < n_img; ++im)
    {
        auto& f = band.frame(im);
        // Hoisted once per image iteration (the frame identity changes every im).
        const StorageReal* __restrict f_x = f.span(kAtom_x);
        const StorageReal* __restrict f_y = f.span(kAtom_y);
        const StorageReal* __restrict f_z = f.span(kAtom_z);
        const AccReal* __restrict f_fx = f.span(kAtom_fx);
        const AccReal* __restrict f_fy = f.span(kAtom_fy);
        const AccReal* __restrict f_fz = f.span(kAtom_fz);
        double im_max = 0.0;
        for (int j = 0; j < rows_.size(); ++j)
        {
            const int i = rows_[j];
            const int b = (im * n + j) * 3;
            x_[b + 0] = f_x[i];
            x_[b + 1] = f_y[i];
            x_[b + 2] = f_z[i];
            // Gradient = -force. The "force" here is the NEB force the coupling
            // component wrote, not the gradient of any energy — which is why there is no
            // line search below: there is no phi(alpha) to search on.
            g_[b + 0] = -f_fx[i];
            g_[b + 1] = -f_fy[i];
            g_[b + 2] = -f_fz[i];
            const double fm = std::sqrt(f_fx[i] * f_fx[i] + f_fy[i] * f_fy[i] + f_fz[i] * f_fz[i]);
            im_max = std::isfinite(fm) ? std::max(im_max, fm) : std::numeric_limits<double>::infinity();
        }
        image_max_force_[im] = im_max;
        if (im > 0 && im < n_img - 1)
            max_force_ = std::max(max_force_, im_max);
    }

    if (!hist_)
        return; // No interior in a two-replica set.
    const int dim = static_cast<int>(dir_.size());
    const auto offset = std::size_t{3} * n;
    const auto* x = x_.data() + offset;
    const auto* g = g_.data() + offset;
    hist_->push(x, g, dim);
    hist_->direction(g, dir_.data(), dim);
    hist_->save(x, g, dim);

    // Trust radius: scale the whole step so no coordinate moves more than max_step_.
    // Uniform scaling, not per-coordinate clipping — clipping changes the direction,
    // and a quasi-Newton direction that has been bent is no longer a descent direction.
    double dmax = 0.0;
    for (int j = 0; j < dim; ++j)
        dmax = std::max(dmax, std::abs(dir_[j]));
    const double scale = (dmax > max_step_) ? (max_step_ / dmax) : 1.0;

    for (int im = 1; im < n_img - 1; ++im)
    { // endpoints stay put
        auto& f = band.frame(im);
        StorageReal* __restrict f_x = f.span(kAtom_x);
        StorageReal* __restrict f_y = f.span(kAtom_y);
        StorageReal* __restrict f_z = f.span(kAtom_z);
        for (int j = 0; j < rows_.size(); ++j)
        {
            const int i = rows_[j];
            const int b = ((im - 1) * n + j) * 3;
            f_x[i] = x[b + 0] + scale * dir_[b + 0];
            f_y[i] = x[b + 1] + scale * dir_[b + 1];
            f_z[i] = x[b + 2] + scale * dir_[b + 2];
        }
    }
}

} // namespace ATV::cpu::path
