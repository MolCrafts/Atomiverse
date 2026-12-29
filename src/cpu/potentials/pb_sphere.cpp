#include "atomiverse/cpu/potentials/pb_sphere.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
static constexpr int kChargesPerThread = 16;

PbSphere::PbSphere(std::array<double, 3> center, double radius, double solute_dielectric, double solvent_dielectric,
                   double kappa, int order)
    : center_(center), radius_(radius), inside_(solute_dielectric), outside_(solvent_dielectric), kappa_(kappa),
      order_(order)
{
    for (double c : center)
    {
        if (!std::isfinite(c))
            throw std::invalid_argument("PbSphere: supply a finite center");
    }
    for (double v : {radius_, inside_, outside_})
    {
        if (!(v > 0 && std::isfinite(v)))
            throw std::invalid_argument("PbSphere: supply finite positive radius and permittivities");
    }
    if (!(kappa >= 0 && std::isfinite(kappa * radius)) || order < 0)
    {
        throw std::invalid_argument("PbSphere: supply nonnegative order and "
                                    "finite nonnegative kappa times radius");
    }
}

void PbSphere::build(const BuildContext& ctx)
{
    if (!ctx.frame.has("atoms", kAtom_charge.key))
        throw std::invalid_argument("PbSphere: supply atoms.charge");
    if (ctx.runtime.units.dielectric != 1)
        throw std::invalid_argument("PbSphere: set global dielectric to one");
    scale_ = ctx.runtime.units.coulomb_constant() / inside_ / radius_;
    auto* arena = ctx.runtime.md.chunk_forces;
    const int threads = arena ? device::team_for(ctx.frame.capacity(), kChargesPerThread) : 1;
    const size_t side = static_cast<size_t>(order_) + 1;
    if (side > modes_.max_size() / (side + 1) * 2)
        throw std::length_error("PbSphere: order too large");
    const size_t count = side * (side + 1) / 2;
    if (count > moments_.max_size() / threads)
        throw std::length_error("PbSphere: moment workspace too large");
    modes_.resize(count);
    moments_.resize(count * threads);
    if (arena)
        arena->reserve(threads, ctx.frame.nlocal());

    // x k'_l(x)/k_l(x) = -(l+1)-t_l for the decaying exterior solution.
    const long double x = kappa_ * radius_;
    const long double ei = inside_;
    const long double eo = outside_;
    long double t = x;
    std::vector<double> b(side);
    for (int l = 0; l <= order_; ++l)
    {
        if (l)
            t = x * (x / (2.L * l - 1 + t));
        b[l] = static_cast<double>(((ei - eo) * (l + 1) - eo * t) / (ei * l + eo * (l + 1 + t)));
    }
    // Pack each fixed-m recurrence contiguously. The conjugate negative
    // orders give the same real contraction, hence the factor two.
    size_t k = 0;
    for (int m = 0; m <= order_; ++m)
    {
        const double mm = static_cast<double>(m) * m;
        // On the diagonal the first factor multiplies x+iy instead of z.
        const double diagonal = m ? std::sqrt((2. * m - 1) / (2. * m)) : 1;
        for (int l = m; l <= order_; ++l)
        {
            const double inv = l == m ? 0 : 1 / std::sqrt(static_cast<double>(l) * l - mm);
            modes_[k++] = {l == m ? diagonal : (2. * l - 1) * inv,
                           l == m ? 0 : std::sqrt(static_cast<double>(l - 1) * (l - 1) - mm) * inv, (m ? 2 : 1) * b[l]};
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the passes of one solve, which share its scratch arrays
void PbSphere::launch(const LaunchContext& ctx)
{
    const cpu::internal::OpenPositions open(ctx.frame);
    auto& f = ctx.frame;
    const int n = f.nlocal();
    const auto* q = std::as_const(f).span(kAtom_charge).data();
    const auto* x = f.span(kAtom_x).data();
    const auto* y = f.span(kAtom_y).data();
    const auto* z = f.span(kAtom_z).data();
    // Normalizing first can round a boundary point into the interior.
    const long double radius = radius_;
    for (int i = 0; i < n; ++i)
    {
        const long double dx = static_cast<long double>(x[i]) - center_[0];
        const long double dy = static_cast<long double>(y[i]) - center_[1];
        const long double dz = static_cast<long double>(z[i]) - center_[2];
        if (!std::isfinite(q[i]) || !(dx * dx + dy * dy + dz * dz < radius * radius))
        {
            throw std::invalid_argument("PbSphere: supply finite charges and "
                                        "positions strictly inside the sphere");
        }
    }

    md::ForcePass pass(ctx);
    const int team = pass.team(n, kChargesPerThread);
    const size_t count = modes_.size();
    if (moments_.size() / count < static_cast<size_t>(team))
        throw std::runtime_error("PbSphere: rebuild after increasing thread count");
    pass.open(team, team, n);
#pragma omp parallel num_threads(team) if (team > 1)
    {
        double partial = 0;
        int tid = 0;
        int workers = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        workers = omp_get_num_threads();
#endif
        using Complex = std::complex<double>;
        Complex* local = moments_.data() + tid * count;
        std::fill_n(local, count, Complex{});
        // Normalized regular solid harmonics. Carry the three Cartesian
        // derivatives only when contracting the finished moments.
        auto sweep = [&]<bool gradient>(int i) {
            const std::array u{(x[i] - center_[0]) / radius_, (y[i] - center_[1]) / radius_,
                               (z[i] - center_[2]) / radius_};
            const Complex xy(u[0], u[1]);
            const double r2 = std::norm(xy) + u[2] * u[2];
            std::array<double, 3> force{};
            using Harmonic = std::array<Complex, gradient ? 4 : 1>;
            Harmonic diagonal{};
            diagonal[0] = 1;
            size_t k = 0;
            for (int m = 0; m <= order_; ++m)
            {
                if (m)
                {
                    const double s = modes_[k].linear;
                    const Complex prev = diagonal[0];
                    for (auto& h : diagonal)
                        h *= s * xy;
                    if constexpr (gradient)
                    {
                        diagonal[1] += s * prev;
                        diagonal[2] += Complex(0, s) * prev;
                    }
                }
                Harmonic older{};
                Harmonic last = diagonal;
                for (int l = m; l <= order_; ++l, ++k)
                {
                    if (l > m)
                    {
                        const auto& mode = modes_[k];
                        Harmonic next;
                        for (size_t d = 0; d < next.size(); ++d)
                            next[d] = mode.linear * u[2] * last[d] - mode.radial * r2 * older[d];
                        if constexpr (gradient)
                        {
                            for (int d = 0; d < 3; ++d)
                                next[d + 1] -= 2 * mode.radial * u[d] * older[0];
                            next[3] += mode.linear * last[0];
                        }
                        older = last;
                        last = next;
                    }
                    if constexpr (gradient)
                    {
                        for (int d = 0; d < 3; ++d)
                            force[d] += std::real(moments_[k] * last[d + 1]);
                    }
                    else
                    {
                        local[k] += static_cast<double>(q[i]) * last[0];
                    }
                }
            }
            for (auto& v : force)
                v *= -scale_ * q[i] / radius_;
            return force;
        };
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i)
            sweep.template operator()<false>(i);
#pragma omp for schedule(static)
        for (size_t k = 0; k < count; ++k)
        {
            Complex sum = moments_[k];
            for (int t = 1; t < workers; ++t)
                sum += moments_[t * count + k];
            partial += modes_[k].weight * std::norm(sum);
            moments_[k] = modes_[k].weight * std::conj(sum);
        }
        md::Voigt6 virial;
        if (ctx.forces_requested || ctx.stress_requested)
        {
            const auto rows = pass.rows(tid);
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i)
            {
                auto [fx, fy, fz] = sweep.template operator()<true>(i);
                if (ctx.forces_requested)
                {
                    rows.fx[i] += fx;
                    rows.fy[i] += fy;
                    rows.fz[i] += fz;
                }
                if (ctx.stress_requested)
                    virial.add_pair(x[i] - center_[0], y[i] - center_[1], z[i] - center_[2], fx, fy, fz);
            }
        }
        pass.store(tid, partial, virial);
    }
    const double energy = 0.5 * scale_ * pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu
