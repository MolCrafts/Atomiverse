#include "atomiverse/cpu/potentials/ewald_2d.h"

#include "atomiverse/core/longrange_math.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"

#include <algorithm>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu
{
namespace
{
struct SlabReal
{
    const StorageReal* q;
    const double* z;
    const int* owner;
    double rc2, alpha, ke, height;

    [[nodiscard]] double cutoff_sq() const { return rc2; }
    [[nodiscard]] int row(int i) const { return i; }
    void prepare(int /*unused*/, const double* r2, int n, md::PairChunk& chunk) const
    {
        md::ewald_pair_factors(r2, n, alpha, chunk.a, chunk.b);
    }
    md::PairTerm operator()(int i, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        // The half list can hold several periodic copies. Only the one
        // whose displacement matches the open separation is physical.
        const int j = owner ? owner[p.j] : p.j;
        if (std::abs(p.dz - (z[i] - z[j])) > .5 * height)
            return {};
        const double qq = ke * q[i] * q[p.j];
        return {qq * chunk.b[p.k], qq * chunk.a[p.k]};
    }
};

double occupied_span(const Frame& f, double* z)
{
    const auto image = std::as_const(f).span(kAtom_image);
    const auto wrapped = f.span(kAtom_z);
    for (int i = 0; i < f.nlocal(); ++i)
        z[i] = wrapped[i] + f.box.cell()(2, 2) * image(i, 2);
    return ATV::longrange::internal::occupied_span(f.nlocal(), f.span(kAtom_x), f.span(kAtom_y), z,
                                                   std::as_const(f).span(kAtom_charge));
}
} // namespace

Ewald2D::Ewald2D(double alpha, double cutoff, double accuracy) : alpha_(alpha), cutoff_(cutoff), accuracy_(accuracy)
{
    ATV::longrange::internal::validate_split(alpha, cutoff, accuracy);
}

void Ewald2D::build(const BuildContext& ctx)
{
    const auto& f = ctx.frame;
    const auto& h = f.box.cell();
    lx_ = h(0, 0);
    ly_ = h(1, 1);
    count_ = f.nlocal();
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("Ewald2D: require one rank");
    if (!f.box.periodic()[0] || !f.box.periodic()[1])
    {
        throw std::invalid_argument("Ewald2D: make x and y periodic and place "
                                    "reflecting walls only on z");
    }
    ATV::longrange::internal::validate_slab(f.box.is_orthorhombic(), count_, lx_, ly_, h(2, 2), cutoff_);
    open_z_.resize(count_);
    span_ = occupied_span(f, open_z_.data()) + 1 / alpha_;
    grid_.emplace(lx_, ly_, span_, alpha_, accuracy_);
    loop_.reset();
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, f.capacity());
    normal_.resize(grid_->nodes.size() * count_);
    partials_.resize(std::min<std::size_t>(threads, grid_->modes.size()));
    for (auto& p : partials_)
    {
        p.planar.resize(count_);
        p.phase.resize(count_);
        p.force.resize(count_);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the mode loops of one sum, which share the phase tables
void Ewald2D::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const auto& mdctx = ctx.runtime.md;
    if (!mdctx.pair_list || mdctx.pair_list->inum != f.nlocal())
        throw std::runtime_error("Ewald2D: add a half-list NeighborList before this evaluator");
    const int* owner = mdctx.image_owner_rows == f.n_total() ? mdctx.image_owner : nullptr;
    if (f.n_total() > f.nlocal() && !owner)
        throw std::runtime_error("Ewald2D: single-rank image owners required");
    if (!grid_ || f.nlocal() != count_ || !f.box.is_orthorhombic() || f.box.cell()(0, 0) != lx_ ||
        f.box.cell()(1, 1) != ly_ || occupied_span(f, open_z_.data()) > span_)
    {
        throw std::runtime_error("Ewald2D: rebuild after changing the planar cell, atom count or "
                                 "increasing the occupied span");
    }
    const double ke = ctx.runtime.units.coulomb_constant();
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* q = std::as_const(f).span(kAtom_charge);
    const double* z = open_z_.data();
    const SlabReal kernel{q, z, owner, cutoff_ * cutoff_, alpha_, ke, f.box.cell()(2, 2)};
    auto totals = loop_.run(ctx, md::PairRows::of(*mdctx.pair_list), kernel);
    const auto& grid = *grid_;
    const int blocks = static_cast<int>(partials_.size());
    const double origin = z[0];
    double q2 = 0;
    for (int i = 0; i < count_; ++i)
        q2 += static_cast<double>(q[i]) * q[i];

    // Cache the normal phases once for all planar modes. The zero mode
    // uses exp(iu)-1, so it needs its own cancellation-free real part.
#ifdef _OPENMP
#pragma omp parallel for num_threads(blocks)
#endif
    for (std::size_t j = 0; j < grid.nodes.size(); ++j)
    {
        for (int i = 0; i < count_; ++i)
            normal_[j * count_ + i] = std::polar(1., grid.nodes[j].t * (z[i] - origin));
    }

#ifdef _OPENMP
#pragma omp parallel for num_threads(blocks)
#endif
    for (int b = 0; b < blocks; ++b)
    {
        auto& p = partials_[b];
        p.energy = p.xx = p.yy = p.xy = 0;
        std::ranges::fill(p.force, std::array<double, 3>{});
        for (std::size_t m = b; m < grid.modes.size(); m += blocks)
        {
            const auto& g = grid.modes[m];
            for (int i = 0; i < count_; ++i)
                p.planar[i] = static_cast<double>(q[i]) * std::polar(1., g.x * x[i] + g.y * y[i]);
            for (std::size_t j = 0; j < grid.nodes.size(); ++j)
            {
                const auto [t, weight] = grid.nodes[j];
                const double inv = 1 / (g.square + t * t);
                const double scale = ke * weight * g.gaussian * inv;
                Phase sum{};
                for (int i = 0; i < count_; ++i)
                {
                    const auto phase = p.planar[i] * normal_[j * count_ + i];
                    p.phase[i] = phase;
                    if (g.square == 0)
                    {
                        const double s = std::sin(.5 * t * (z[i] - origin));
                        sum += Phase(-2 * q[i] * s * s, phase.imag());
                    }
                    else
                    {
                        sum += phase;
                    }
                }
                const double energy = scale * std::norm(sum);
                p.energy += energy;
                if (ctx.stress_requested)
                {
                    const double factor = ATV::longrange::PlanarMode::strain_factor(inv, grid.beta);
                    p.xx += energy * (1 - g.x * g.x * factor);
                    p.yy += energy * (1 - g.y * g.y * factor);
                    p.xy -= energy * g.x * g.y * factor;
                }
                if (ctx.forces_requested || ctx.stress_requested)
                {
                    for (int i = 0; i < count_; ++i)
                    {
                        const double d = 2 * scale * std::imag(std::conj(sum) * p.phase[i]);
                        p.force[i][0] += d * g.x;
                        p.force[i][1] += d * g.y;
                        p.force[i][2] += d * t;
                    }
                }
            }
        }
    }
    totals.energy += ATV::longrange::self_energy_prefactor(alpha_, ke) * q2;
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
    for (const auto& p : partials_)
    {
        totals.energy += p.energy;
        if (ctx.stress_requested)
        {
            auto& w = totals.virial.v;
            w[0] += p.xx;
            w[1] += p.yy;
            w[3] += p.xy;
            for (int i = 0; i < count_; ++i)
            {
                const double dz = z[i] - origin;
                w[2] += dz * p.force[i][2];
                w[4] += dz * p.force[i][0];
                w[5] += dz * p.force[i][1];
            }
        }
        if (ctx.forces_requested)
        {
            for (int i = 0; i < count_; ++i)
            {
                fx[i] += p.force[i][0];
                fy[i] += p.force[i][1];
                fz[i] += p.force[i][2];
            }
        }
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
