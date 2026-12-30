#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu
{
namespace
{
// Topology belongs to J even though I is the physical centre.
std::string_view resolve_impropers(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types)
{
    const md::ResolveView view(ctx);
    const auto count = ctx.frame.span(kAtom_num_improper);
    const auto partner = ctx.frame.span(kAtom_improper_atom);
    const auto kind = ctx.frame.span(kAtom_improper_type);
    const auto slots = ctx.frame.meta.get(kImproperPerAtom);
    cache.flat.clear();
    cache.dropped_at_build = 0;
    for (int j = 0; j < view.n_local(); ++j)
    {
        if (count[j] < 0 || count[j] > slots)
            return "invalid improper count, check the Frame topology";
        for (int m = 0; m < count[j]; ++m)
        {
            const int type = kind(j, m);
            if (type < 0 || static_cast<std::size_t>(type) >= types)
                return "supply coefficients for every zero-based improper type";
            const int i = view.resolve(partner(j, 3 * m));
            const int k = view.resolve(partner(j, 3 * m + 1));
            const int l = view.resolve(partner(j, 3 * m + 2));
            if (i < 0 || k < 0 || l < 0)
            {
                ++cache.dropped_at_build;
                continue;
            }
            if (cache.flat.size() + 5 > cache.flat.capacity())
                return "restart the run after expanding the Frame topology";
            cache.flat.insert(cache.flat.end(), {i, j, k, l, type});
        }
    }
    return {};
}

using Legs = std::array<Vec3, 3>;

// Wilson–Decius elevations share T = r0 · (r1 × r2). For cyclic i,j,k,
// n_i = r_j × r_k, A_i = |r_i|², B_i = |n_i|², P_i = |r_i × n_i|.
// P_i² + T² = A_i B_i, so atan2(|T|,P_i) avoids cancellation at either pole.
// P_i dω_i = sign(T) dT − |T|/2 (dA_i/A_i + dB_i/B_i).
// Accumulate the common dT only once and differentiate B_i = A_j A_k − (r_j · r_k)².
// This takes constant work and storage per tuple, with one scatter per atom.
template <bool Gradient>
bool inversion(const Legs& r, double k, double target, double& energy, Legs& force)
{
    const Legs n{r[1].cross(r[2]), r[2].cross(r[0]), r[0].cross(r[1])};
    const double triple = r[0].dot(n[0]);
    const double s = std::abs(triple);
    std::array<double, 3> q{};
    std::array<double, 3> a{};
    std::array<double, 3> b{};
    double squared = 0;
    for (int i = 0; i < 3; ++i)
    {
        a[i] = r[i].norm_squared();
        b[i] = n[i].norm_squared();
        const double p = r[i].cross(n[i]).norm();
        if (!(a[i] > 0 && b[i] > 0) || !std::isfinite(p) || !std::isfinite(s) || (Gradient && p == 0))
            return false;
        const double angle = std::atan2(s, p);
        const double delta = angle - target;
        squared += delta * delta;
        if constexpr (Gradient)
            q[i] = angle <= 1e-12 ? 0 : 2 * k * delta / p;
    }
    energy += k * squared;
    if constexpr (Gradient)
    {
        const double common = std::copysign(1., triple) * (q[0] + q[1] + q[2]);
        for (int i = 0; i < 3; ++i)
            force[i] = r[i] * (s * q[i] / a[i]) - n[i] * common;
        for (int i = 0; i < 3; ++i)
        {
            const int j = (i + 1) % 3;
            const int l = (i + 2) % 3;
            const double dot = r[j].dot(r[l]);
            const double scale = s * q[i] / b[i];
            force[j] = force[j] + (r[j] * a[l] - r[l] * dot) * scale;
            force[l] = force[l] + (r[l] * a[j] - r[j] * dot) * scale;
        }
    }
    return true;
}

template <bool Force, bool Stress>
void scatter(const int* tuple, const Legs& r, const Legs& force, md::ForceRows rows, md::Voigt6& virial)
{
    for (int i = 0; i < 3; ++i)
    {
        const auto& f = force[i];
        if constexpr (Force)
        {
            const int atom = tuple[i + 1];
            rows.fx[atom] += f.x();
            rows.fy[atom] += f.y();
            rows.fz[atom] += f.z();
        }
        if constexpr (Stress)
            virial.add_pair(r[i].x(), r[i].y(), r[i].z(), f.x(), f.y(), f.z());
    }
    if constexpr (Force)
    {
        const auto total = force[0] + force[1] + force[2];
        const int centre = tuple[0];
        rows.fx[centre] -= total.x();
        rows.fy[centre] -= total.y();
        rows.fz[centre] -= total.z();
    }
}
} // namespace

ImproperInversionHarmonic::ImproperInversionHarmonic(std::vector<double> K, std::vector<double> omega0)
    : k_(std::move(K)), omega0_(std::move(omega0))
{
    if (k_.empty() || k_.size() != omega0_.size())
        throw std::invalid_argument("ImproperInversionHarmonic: supply nonempty K and omega0 tables of equal length");
    for (std::size_t i = 0; i < k_.size(); ++i)
    {
        if (!std::isfinite(k_[i]) || !std::isfinite(omega0_[i]))
            throw std::invalid_argument("ImproperInversionHarmonic: supply finite coefficients");
    }
}

void ImproperInversionHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void ImproperInversionHarmonic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }

void ImproperInversionHarmonic::compute(const LaunchContext& ctx)
{
    const bool stale = cache_.stale(ctx);
    const auto error = stale ? resolve_impropers(ctx, cache_, k_.size()) : std::string_view{};
    cache_.require_complete(ctx, "ImproperInversionHarmonic", error);
    if (stale)
        cache_.mark_built(ctx);
    if (cache_.flat.empty() && !multi_rank_dd(ctx.runtime))
        return;

    auto& frame = ctx.frame;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    md::ForcePass pass(ctx);
    auto evaluate = [&]<bool Force, bool Stress> {
        constexpr bool gradient = Force || Stress;
        pass.for_each_chunk(
            static_cast<int>(cache_.flat.size() / 5), [&](int chunk, int begin, int end, md::ForceRows rows) {
                double energy = 0;
                md::Voigt6 virial;
                for (int t = begin; t < end; ++t)
                {
                    const auto* tuple = cache_.flat.data() + 5ULL * t;
                    const int centre = tuple[0];
                    const int type = tuple[4];
                    Legs r;
                    Legs force;
                    for (int i = 0; i < 3; ++i)
                    {
                        const int atom = tuple[i + 1];
                        r[i] = Vec3{static_cast<double>(x[atom]) - x[centre], static_cast<double>(y[atom]) - y[centre],
                                    static_cast<double>(z[atom]) - z[centre]};
                        frame.box.min_image(r[i].x(), r[i].y(), r[i].z());
                    }
                    if (!inversion<gradient>(r, k_[type] / 3., omega0_[type], energy, force))
                    {
                        pass.store(chunk, energy, virial, 1);
                        return;
                    }
                    if constexpr (gradient)
                        scatter<Force, Stress>(tuple, r, force, rows, virial);
                }
                pass.store(chunk, energy, virial);
            });
    };
    if (ctx.forces_requested && ctx.stress_requested)
    {
        evaluate.template operator()<true, true>();
    }
    else if (ctx.forces_requested)
    {
        evaluate.template operator()<true, false>();
    }
    else if (ctx.stress_requested)
    {
        evaluate.template operator()<false, true>();
    }
    else
    {
        evaluate.template operator()<false, false>();
    }
    // Empty owners must also report before the driver's energy reduction.
    int invalid = static_cast<int>(pass.extra() != 0);
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid)
    {
        throw std::runtime_error(
            "ImproperInversionHarmonic: check for invalid legs, collinear pairs or a perpendicular leg");
    }
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyImproper) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}
} // namespace ATV::cpu
