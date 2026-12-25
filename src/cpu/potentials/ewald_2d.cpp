#include "atomiverse/cpu/potentials/ewald_2d.h"

#include "atomiverse/core/longrange_math.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu {
namespace {
struct SlabReal {
    const StorageReal *q, *z;
    const int* owner;
    double rc2, alpha, ke;

    double cutoff_sq() const { return rc2; }
    double row(int i) const { return ke * q[i]; }
    void prepare(double, const double* r2, int n, md::PairChunk& chunk) const {
        md::ewald_pair_factors(r2, n, alpha, chunk.a, chunk.b);
    }
    md::PairTerm operator()(double qi, const md::PairSite& p,
                            const md::PairChunk& chunk) const {
        // A shifted ghost retains its owner's z exactly for every xy image.
        if (owner && z[p.j] != z[owner[p.j]])
            return {};
        const double qq = qi * q[p.j];
        return {qq * chunk.b[p.k], qq * chunk.a[p.k]};
    }
};

double occupied_span(const Frame& f) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    long double net = 0, magnitude = 0;
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z),
               q = f.span(kAtom_charge);
    for (int i = 0; i < f.nlocal(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i])
            || !std::isfinite(q[i]))
            throw std::invalid_argument(
                "Ewald2D: positions and charges must be finite");
        if (z[i] < 0 || z[i] >= f.box.cell()(2, 2))
            throw std::invalid_argument(
                "Ewald2D: keep the occupied slab inside [0,Lz)");
        low = std::min(low, double(z[i]));
        high = std::max(high, double(z[i]));
        net += q[i];
        magnitude += std::abs(q[i]);
    }
    if (std::abs(net) > 16 * std::numeric_limits<double>::epsilon() * magnitude)
        throw std::invalid_argument("Ewald2D: neutral charges required");
    return high - low;
}
} // namespace

Ewald2D::Ewald2D(double alpha, double cutoff, double accuracy)
    : alpha_(alpha), cutoff_(cutoff), accuracy_(accuracy) {
    if (!(alpha > 0 && std::isfinite(alpha) && cutoff > 0
          && std::isfinite(cutoff * cutoff) && accuracy > 0 && accuracy < 1))
        throw std::invalid_argument("Ewald2D: require positive finite alpha "
                                    "and cutoff, 0 < accuracy < 1");
}

void Ewald2D::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    const auto& h = f.box.cell();
    lx_ = h(0, 0);
    ly_ = h(1, 1);
    count_ = f.nlocal();
    if (ctx.runtime.mpi_size != 1 || !f.box.is_orthorhombic() || count_ <= 0
        || !(lx_ > 2 * cutoff_ && ly_ > 2 * cutoff_ && h(2, 2) > 0
             && std::isfinite(lx_ + ly_ + h(2, 2))))
        throw std::invalid_argument(
            "Ewald2D: require one rank, occupied orthorhombic cell and planar "
            "periods > 2*cutoff");
    span_ = occupied_span(f);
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
    for (auto& p : partials_) {
        p.planar.resize(count_);
        p.phase.resize(count_);
        p.force.resize(count_);
    }
}

void Ewald2D::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto& mdctx = ctx.runtime.md;
    if (!mdctx.pair_list || mdctx.pair_list->inum != f.nlocal())
        throw std::runtime_error(
            "Ewald2D: add a half-list NeighborList before this evaluator");
    const int* owner =
        mdctx.image_owner_rows == f.n_total() ? mdctx.image_owner : nullptr;
    if (f.n_total() > f.nlocal() && !owner)
        throw std::runtime_error("Ewald2D: single-rank image owners required");
    if (!grid_ || f.nlocal() != count_ || !f.box.is_orthorhombic()
        || f.box.cell()(0, 0) != lx_ || f.box.cell()(1, 1) != ly_
        || occupied_span(f) > span_)
        throw std::runtime_error(
            "Ewald2D: rebuild after changing the planar cell, atom count or "
            "increasing the occupied span");
    const double ke = ctx.runtime.units.coulomb_constant();
    const StorageReal *x = f.span(kAtom_x), *y = f.span(kAtom_y),
                      *z = f.span(kAtom_z), *q = f.span(kAtom_charge);
    const SlabReal kernel{q, z, owner, cutoff_ * cutoff_, alpha_, ke};
    auto totals = loop_.run(ctx, md::PairRows::of(*mdctx.pair_list), kernel);
    const auto& grid = *grid_;
    const int blocks = static_cast<int>(partials_.size());
    const double origin = z[0];
    double q2 = 0;
    for (int i = 0; i < count_; ++i)
        q2 += double(q[i]) * q[i];

    // Cache the normal phases once for all planar modes. The zero mode
    // uses exp(iu)-1, so it needs its own cancellation-free real part.
#ifdef _OPENMP
#pragma omp parallel for num_threads(blocks)
#endif
    for (std::size_t j = 0; j < grid.nodes.size(); ++j)
        for (int i = 0; i < count_; ++i)
            normal_[j * count_ + i] =
                std::polar(1., grid.nodes[j].t * (z[i] - origin));

#ifdef _OPENMP
#pragma omp parallel for num_threads(blocks)
#endif
    for (int b = 0; b < blocks; ++b) {
        auto& p = partials_[b];
        p.energy = p.xx = p.yy = p.xy = 0;
        std::fill(p.force.begin(), p.force.end(), std::array<double, 3>{});
        for (std::size_t m = b; m < grid.modes.size(); m += blocks) {
            const auto& g = grid.modes[m];
            for (int i = 0; i < count_; ++i)
                p.planar[i] =
                    double(q[i]) * std::polar(1., g.x * x[i] + g.y * y[i]);
            for (std::size_t j = 0; j < grid.nodes.size(); ++j) {
                const auto [t, weight] = grid.nodes[j];
                const double inv = 1 / (g.square + t * t);
                const double scale = ke * weight * g.gaussian * inv;
                Phase sum{};
                for (int i = 0; i < count_; ++i) {
                    const auto phase = p.planar[i] * normal_[j * count_ + i];
                    p.phase[i] = phase;
                    if (g.square == 0) {
                        const double s = std::sin(.5 * t * (z[i] - origin));
                        sum += Phase(-2 * q[i] * s * s, phase.imag());
                    } else
                        sum += phase;
                }
                const double energy = scale * std::norm(sum);
                p.energy += energy;
                if (ctx.stress_requested) {
                    const double factor = g.strain_factor(inv, grid.beta);
                    p.xx += energy * (1 - g.x * g.x * factor);
                    p.yy += energy * (1 - g.y * g.y * factor);
                    p.xy -= energy * g.x * g.y * factor;
                }
                if (ctx.forces_requested || ctx.stress_requested)
                    for (int i = 0; i < count_; ++i) {
                        const double d =
                            2 * scale * std::imag(std::conj(sum) * p.phase[i]);
                        p.force[i][0] += d * g.x;
                        p.force[i][1] += d * g.y;
                        p.force[i][2] += d * t;
                    }
            }
        }
    }
    totals.energy += ATV::longrange::self_energy_prefactor(alpha_, ke) * q2;
    AccReal *fx = f.span(kAtom_fx), *fy = f.span(kAtom_fy),
            *fz = f.span(kAtom_fz);
    for (const auto& p : partials_) {
        totals.energy += p.energy;
        if (ctx.stress_requested) {
            auto& w = totals.virial.v;
            w[0] += p.xx;
            w[1] += p.yy;
            w[3] += p.xy;
            for (int i = 0; i < count_; ++i) {
                const double dz = z[i] - origin;
                w[2] += dz * p.force[i][2];
                w[4] += dz * p.force[i][0];
                w[5] += dz * p.force[i][1];
            }
        }
        if (ctx.forces_requested)
            for (int i = 0; i < count_; ++i) {
                fx[i] += p.force[i][0];
                fy[i] += p.force[i][1];
                fz[i] += p.force[i][2];
            }
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
