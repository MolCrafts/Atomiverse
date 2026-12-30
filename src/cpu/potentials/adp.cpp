/// @file cpu/potentials/adp.cpp
/// @brief Site gradients of the angular-dependent potential, Phys. Rev. B 83, 054116 (2011).
#include "atomiverse/cpu/potentials/adp.h"

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <array>
#include <atomic>
#include <string_view>

namespace ATV::cpu
{
ADP::ADP(const std::string& text, const std::map<int, std::string>& mapping) : ADP(std::istringstream(text), mapping) {}

ADP::ADP(std::istringstream stream, const std::map<int, std::string>& mapping)
    : tables_(stream, mapping), dipole_(tables_.read_triangle(stream)), quadrupole_(tables_.read_triangle(stream))
{
    if (!(stream >> std::ws).eof())
    {
        throw std::invalid_argument("ADP: unexpected data after the quadrupole tables");
    }
}

void ADP::build(const BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
    {
        throw std::invalid_argument("ADP: use metal units (eV and angstrom)");
    }
    if (auto* arena = ctx.runtime.md.chunk_forces)
    {
        arena->reserve(device::max_team(), ctx.frame.capacity());
    }
}

void ADP::launch(const LaunchContext& ctx)
{
    if (!ctx.runtime.md.full_pair_list)
    {
        throw std::runtime_error("ADP: register a full neighbor list covering the file cutoff");
    }
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtom_atomic_number.key))
    {
        throw std::invalid_argument("ADP: supply atomic_number on every atom");
    }
    const auto species = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.n_total(); ++i)
    {
        if (tables_.element(species[i]) < 0)
        {
            throw std::invalid_argument("ADP: map every atomic_number to a file label");
        }
    }
    if (ctx.forces_requested)
    {
        if (ctx.stress_requested)
        {
            evaluate<true, true>(ctx);
        }
        else
        {
            evaluate<true, false>(ctx);
        }
    }
    else if (ctx.stress_requested)
    {
        evaluate<false, true>(ctx);
    }
    else
    {
        evaluate<false, false>(ctx);
    }
}

namespace
{
struct Bond
{
    int j;
    double dx, dy, dz;
    double density, half_phi, density_gradient, pair_gradient;
    internal::SetflTable::Sample u, w;
};

// The angular energy is (mu.mu + Q:Q)/2 with Q the traceless
// part of Lambda. Since Q:I = 0, its differential uses Q:dLambda.
struct Site
{
    double rho{};
    double mx{}, my{}, mz{};
    md::Voigt6 tensor;

    void add(const Bond& b)
    {
        rho += b.density;
        mx += b.dx * b.u.value;
        my += b.dy * b.u.value;
        mz += b.dz * b.u.value;
        const double w = b.w.value;
        tensor.add_pair(b.dx, b.dy, b.dz, w * b.dx, w * b.dy, w * b.dz);
    }

    double project()
    {
        auto& q = tensor.v;
        const double mean = (q[0] + q[1] + q[2]) / 3;
        q[0] -= mean;
        q[1] -= mean;
        q[2] -= mean;
        return 0.5 * (mx * mx + my * my + mz * mz + q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) + q[3] * q[3] +
               q[4] * q[4] + q[5] * q[5];
    }

    [[nodiscard]] std::array<double, 3> force(const Bond& b, double slope) const
    {
        const auto& q = tensor.v;
        const double hx = q[0] * b.dx + q[3] * b.dy + q[4] * b.dz;
        const double hy = q[3] * b.dx + q[1] * b.dy + q[5] * b.dz;
        const double hz = q[4] * b.dx + q[5] * b.dy + q[2] * b.dz;
        const double radial = b.pair_gradient + slope * b.density_gradient +
                              b.u.derivative * (mx * b.dx + my * b.dy + mz * b.dz) +
                              b.w.derivative * (b.dx * hx + b.dy * hy + b.dz * hz);
        const double w = 2 * b.w.value;
        return {-radial * b.dx - mx * b.u.value - w * hx, -radial * b.dy - my * b.u.value - w * hy,
                -radial * b.dz - mz * b.u.value - w * hz};
    }
};
} // namespace

// Each full row differentiates one site's energy, so only phi is halved.
// Scatter both ends and let the regular ghost return combine the two
// orientations. This costs O(neighbors) per site without exchanging moments.
template <bool Forces, bool Stress>
void ADP::evaluate(const LaunchContext& ctx) const
{
    auto& f = ctx.frame;
    const auto& pl = *ctx.runtime.md.full_pair_list;
    const auto* x = f.span(kAtom_x).data();
    const auto* y = f.span(kAtom_y).data();
    const auto* z = f.span(kAtom_z).data();
    const auto* species = f.span(kAtom_atomic_number).data();
    const double limit = tables_.cutoff() * tables_.cutoff();
    std::atomic<bool> invalid{false};
    auto read = [&](int i, int a, int k, Bond& b) {
        const int j = pl.neighbors[k];
        const double dx = x[i] - x[j];
        const double dy = y[i] - y[j];
        const double dz = z[i] - z[j];
        const double sq = dx * dx + dy * dy + dz * dz;
        if (sq >= limit)
        {
            return false;
        }
        if (!(sq > 0))
        {
            invalid.store(true, std::memory_order_relaxed);
            return false;
        }
        const double r = std::sqrt(sq);
        const double inv = 1 / r;
        const int donor = tables_.element(species[j]);
        const int pair = internal::Setfl::pair_index(a, donor);
        const auto p = tables_.radius(r);
        const auto density = tables_.density(donor).sample(p);
        const auto radial = tables_.pair(pair).sample(p);
        const double phi = radial.value * inv;
        auto u = dipole_[pair].sample(p);
        auto w = quadrupole_[pair].sample(p);
        // Cache radial derivatives divided by r for the Cartesian gradient.
        u.derivative *= inv;
        w.derivative *= inv;
        b = {j,
             dx,
             dy,
             dz,
             density.value,
             0.5 * phi,
             density.derivative * inv,
             0.5 * (radial.derivative - phi) * inv * inv,
             u,
             w};
        return true;
    };
    md::ForcePass pass(ctx);
    pass.for_each_chunk(pl.inum, [&](int chunk, int begin, int end, md::ForceRows rows) {
        md::Voigt6 virial;
        double energy = 0;
        constexpr int capacity = 96;
        // Compact accepted bonds from the first block. The spare slot
        // holds the current bond once the entire block is full.
        Bond cache[capacity + 1];
        for (int ii = begin; ii < end; ++ii)
        {
            const int i = pl.ilist[ii];
            const int a = tables_.element(species[i]);
            const int first = pl.firstneigh[i];
            const int last = first + pl.numneigh[i];
            Site site;
            int size = 0;
            const int replay = first + std::min(capacity, pl.numneigh[i]);
            for (int k = first; k < last; ++k)
            {
                Bond& b = cache[size];
                if (!read(i, a, k, b))
                {
                    continue;
                }
                energy += b.half_phi;
                site.add(b);
                size += static_cast<int>(k < replay);
            }
            const auto embedding = tables_.embedding(a, site.rho);
            energy += embedding.value + site.project();
            if constexpr (Forces || Stress)
            {
                double fx = 0;
                double fy = 0;
                double fz = 0;
                auto scatter = [&](const Bond& b) {
                    const auto [gx, gy, gz] = site.force(b, embedding.derivative);
                    if constexpr (Forces)
                    {
                        fx += gx;
                        fy += gy;
                        fz += gz;
                        rows.fx[b.j] -= gx;
                        rows.fy[b.j] -= gy;
                        rows.fz[b.j] -= gz;
                    }
                    if constexpr (Stress)
                    {
                        virial.add_pair(b.dx, b.dy, b.dz, gx, gy, gz);
                    }
                };
                for (int k = 0; k < size; ++k)
                {
                    scatter(cache[k]);
                }
                Bond& extra = cache[capacity];
                for (int k = replay; k < last; ++k)
                {
                    if (read(i, a, k, extra))
                    {
                        scatter(extra);
                    }
                }
                if constexpr (Forces)
                {
                    rows.fx[i] += fx;
                    rows.fy[i] += fy;
                    rows.fz[i] += fz;
                }
            }
        }
        pass.store(chunk, energy, virial);
    });
    if (invalid)
    {
        throw std::invalid_argument("ADP: supply positive interatomic distances");
    }
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
    if constexpr (Stress)
    {
        pass.virial().flush_to(f.meta.get(kStress));
    }
}
} // namespace ATV::cpu
