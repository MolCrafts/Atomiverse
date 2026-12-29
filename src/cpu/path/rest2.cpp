#include "atomiverse/cpu/path/rest2.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/cpu/units/frame.h"
#include <atomic>
#include <mutex>
#include <set>
#include <span>
#include <utility>

namespace ATV::cpu::path
{
namespace
{
using Channels = std::array<double, 3>;
Channels weights(double l)
{
    if (!(l > 0 && std::isfinite(l)))
        throw std::invalid_argument("Rest2 requires positive finite lambda");
    return {1, std::sqrt(l), l};
}
// PairLoop scatters the current slot. Accumulate the other slot in
// thread-private rows so accepting never rebuilds either neighbor list.
struct alignas(64) Trial
{
    std::vector<std::array<double, 3>> forces;
    md::Voigt6 virial;
    void add(int i, int j, double x, double y, double z, double factor) noexcept
    {
        double fx = x * factor;
        double fy = y * factor;
        double fz = z * factor;
        virial.add_pair(x, y, z, fx, fy, fz);
        forces[i][0] += fx;
        forces[i][1] += fy;
        forces[i][2] += fz;
        forces[j][0] -= fx;
        forces[j][1] -= fy;
        forces[j][2] -= fz;
    }
    static void reduce(const std::vector<Trial>& trials, Frame& out, const TagIndex* rows = nullptr)
    {
        auto fx = out.span(kAtom_fx);
        auto fy = out.span(kAtom_fy);
        auto fz = out.span(kAtom_fz);
        auto& stress = out.meta.get(kStress);
        stress = {};
        for (const auto& t : trials)
            t.virial.flush_to(stress);
        const auto tags = std::as_const(out).span(kAtom_tag);
        const int n = out.nlocal();
        for (int i = 0; i < n; ++i)
        {
            const int j = rows ? rows->at(tags[i]) : i;
            std::array<double, 3> sum{};
            for (const auto& t : trials)
            {
                for (int d = 0; d < 3; ++d)
                    sum[d] += t.forces[j][d];
            }
            fx[i] = sum[0];
            fy[i] = sum[1];
            fz[i] = sum[2];
        }
    }
};
// Visit the second configuration without a physical time step. The normal
// Verlet displacement check decides whether the half list is still valid.
struct NextReplica final : Integrator
{
    Frame* next;
    explicit NextReplica(Frame* replica) : next(replica) {}
    [[nodiscard]] std::string name() const override { return "rest2_next_replica"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0)};
    }
    void launch(const LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        const int n = f.nlocal();
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::swap_ranges(f.span(key).data(), f.span(key).data() + n, next->span(key).data());
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::copy_n(f.span(key).data(), n, next->span(key).data());
        next->meta.get(kStress) = f.meta.get(kStress);
    }
};
} // namespace

struct Rest2::LastNeighborhood
{
    [[nodiscard]] std::shared_ptr<const Neighborhood> load() const
    {
        const std::scoped_lock lock(guard_);
        return kept_;
    }
    void store(std::shared_ptr<const Neighborhood> next)
    {
        const std::scoped_lock lock(guard_);
        kept_ = std::move(next);
    }

  private:
    mutable std::mutex guard_;
    std::shared_ptr<const Neighborhood> kept_;
};

Rest2::Rest2(double temperature, double epsilon, double sigma, double cutoff, double coulomb, double spring,
             double length)
    : Rest2(temperature, {{0, 0, epsilon, sigma}}, cutoff, coulomb, {{1, {spring, length}}})
{
    type_ids_.clear();
}

Rest2::Rest2(double temperature, std::vector<LJTypeCoeff> coeffs, double cutoff, double coulomb,
             std::map<int, std::pair<double, double>> bond_coeffs)
    : beta_(1 / (units::from_style("metal").boltzmann_constant() * temperature)), cutoff_(cutoff), coulomb_(coulomb),
      bond_coeffs_(std::move(bond_coeffs)), neighborhood_(std::make_shared<LastNeighborhood>()), coeffs_(coeffs)
{
    if (!std::isfinite(beta_) || beta_ <= 0 || !std::isfinite(coulomb) || coulomb < 0)
        throw std::invalid_argument("Rest2 requires positive finite temperature and finite nonnegative coulomb");
    for (const auto& [id, bond] : bond_coeffs_)
    {
        const auto [spring, length] = bond;
        if (id < 0 || !std::isfinite(spring) || spring < 0 || !std::isfinite(length) || length < 0)
            throw std::invalid_argument("Rest2 requires nonnegative bond IDs and finite nonnegative spring and length");
    }

    // Compact external IDs before allocating the dense table. Unique unordered
    // rows and the triangular count guarantee that no pair is implicitly mixed.
    std::set<std::pair<int, int>> seen;
    for (auto& c : coeffs)
    {
        if (c.cutoff && *c.cutoff != cutoff)
            throw std::invalid_argument("Rest2 requires a common cutoff");
        if (!seen.insert(std::minmax(c.type_i, c.type_j)).second)
            throw std::invalid_argument("Rest2 duplicate LJ pair");
        for (int* id : {&c.type_i, &c.type_j})
        {
            if (*id < 0)
                throw std::invalid_argument("Rest2 requires nonnegative atom types");
            *id = type_ids_.try_emplace(*id, static_cast<int>(type_ids_.size())).first->second;
        }
    }
    const auto n = type_ids_.size();
    if (seen.size() != n * (n + 1) / 2)
        throw std::invalid_argument("Rest2 requires every diagonal and cross LJ pair");
    LJTypeTable table(std::move(coeffs), cutoff);
    table.build(0, false);
    lj_ = table.pairs();
}

// Save geometry only. With reach below half the shortest side each
// candidate has a unique image, so we can discard transient halo indices.
struct Rest2::Neighborhood
{
    PairList list;
    Channels lengths{};
    std::vector<Channels> reference;
    [[nodiscard]] bool covers(const Frame& f, double skin) const
    {
        if (f.nlocal() != list.inum)
            return false;
        for (int d = 0; d < 3; ++d)
        {
            if (lengths[d] != f.box.length(d))
                return false;
        }
        auto x = f.span(kAtom_x);
        auto y = f.span(kAtom_y);
        auto z = f.span(kAtom_z);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            double dx = x[i] - reference[i][0];
            double dy = y[i] - reference[i][1];
            double dz = z[i] - reference[i][2];
            if (dx * dx + dy * dy + dz * dz >= 0.25 * skin * skin)
                return false;
        }
        return true;
    }
};

struct Rest2::Pairs final : PairPotential
{
    const Rest2& h;
    struct Buffers
    {
        Channels w{}, other{};
        std::vector<int> images;
        std::vector<int> types;
        std::vector<Channels> sums;
        std::vector<Trial> trial;
        void resolve_types(const Frame& f, const Rest2& hamiltonian)
        {
            const int nlocal = f.nlocal();
            // Only geometry survives a call. Resolve the current owned rows even
            // on a cache hit, and use the image owner for periodic partners.
            types.resize(nlocal);
            if (!hamiltonian.type_ids_.empty())
            {
                const auto ids = f.span(kAtom_type);
                for (int i = 0; i < nlocal; ++i)
                {
                    auto it = hamiltonian.type_ids_.find(ids[i]);
                    if (it == hamiltonian.type_ids_.end())
                        throw std::invalid_argument("Rest2 missing LJ coefficients for atom type");
                    types[i] = it->second;
                }
            }
        }
        void prepare(int n, Channels current, Channels proposed)
        {
            w = current;
            other = proposed;
            sums.resize(n);
            if (proposed[0] != 0.0)
            {
                trial.resize(device::max_team());
                for (auto& t : trial)
                    t.forces.resize(n);
            }
        }
    };
    Buffers& first;
    Buffers* second;
    Pairs(const Rest2& hamiltonian, Buffers& current, Buffers* replica)
        : PairPotential(hamiltonian.cutoff_), h(hamiltonian), first(current), second(replica)
    {
    }
    [[nodiscard]] std::string name() const override { return "rest2"; }
    // The bond and exchange passes use the owned index after MD.run.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "Rest2")};
        return fields;
    }
    // REST2 (Wang, Friesner & Berne, J. Phys. Chem. B 115, 9431, 2011).
    // For n solute endpoints accumulate the unweighted channel U_n once,
    // scattering lambda^(n/2) times the same derivative into each slot.
    struct Kernel
    {
        const Rest2& h;
        Buffers& p;
        const int* owner;
        const int* mask;
        const StorageReal* q;
        const TagInt* tags;
        const int* counts;
        const TagInt* partners;
        std::size_t stride;
        Kernel(const Rest2& hamiltonian, Buffers& buffers, const Frame& f, const int* image_owner)
            : h(hamiltonian), p(buffers), owner(image_owner), mask(f.span(kAtomSolute)), q(f.span(kAtom_charge)),
              tags(f.span(kAtom_tag)), counts(f.span(kAtom_nspecial)), partners(f.span(kAtom_special)),
              stride(f.span(kAtom_special).cols())
        {
        }
        [[nodiscard]] double cutoff_sq() const noexcept { return h.cutoff_ * h.cutoff_; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const noexcept
        {
            const int local = owner ? owner[j] : j;
            return row(i).coeffs[p.types[local]].epsilon != 0 || (h.coulomb_ != 0 && q[i] != 0 && q[local] != 0);
        }
        struct Row
        {
            int i;
            int solute;
            double coulomb_charge;
            std::span<const TagInt> excluded;
            const LJPairCoeff* coeffs;
            Channels& sums;
            Trial* trial;
        };
        [[nodiscard]] Row row(int i) const noexcept
        {
            int rank = 0;
#ifdef _OPENMP
            rank = omp_get_thread_num();
#endif
            const auto count = static_cast<std::size_t>(counts[3ULL * i]);
            return {i,
                    mask[i],
                    h.coulomb_ * q[i],
                    {count ? partners + stride * i : nullptr, count},
                    h.lj_.data() + p.types[i] * h.type_ids_.size(),
                    p.sums[i],
                    p.trial.empty() ? nullptr : &p.trial[rank]};
        }
        md::PairTerm operator()(const Row& row, const md::PairSite& site,
                                const md::PairChunk& /*unused*/) const noexcept
        {
            for (const auto tag : row.excluded)
            {
                if (tag == tags[site.j])
                    return {};
            }
            const int j = owner ? owner[site.j] : site.j;
            const int channel = row.solute + mask[j];
            if (site.r2 == 0)
                return {}; // Only noninteracting overlaps reach the kernel.
            const double inv = 1 / site.r2;
            const auto& c = row.coeffs[p.types[j]];
            const double inv6 = inv * inv * inv;
            const double coul = row.coulomb_charge * q[j] * std::sqrt(inv);
            const double u = inv6 * (c.lj3 * inv6 - c.lj4) + coul;
            // A centre row belongs to one PairLoop chunk, even under dynamic scheduling.
            row.sums[channel] += u;
            const double factor = (inv6 * (c.lj1 * inv6 - c.lj2) + coul) * inv;
            if (row.trial)
                row.trial->add(row.i, j, site.dx, site.dy, site.dz, p.other[channel] * factor);
            return {p.w[channel] * factor, p.w[channel] * u};
        }
    };
    void compute(const LaunchContext& ctx) override
    {
        const auto& f = ctx.frame;
        const int* owner = ctx.runtime.md.image_owner;
        if (f.n_total() > f.nlocal() && (!owner || ctx.runtime.md.image_owner_rows != f.n_total()))
            throw std::runtime_error("Rest2 requires a local image map");
        if (ctx.runtime.exec.initializing_forces && !first.images.empty())
        {
            if (f.n_total() > static_cast<int>(first.images.size()))
            {
                first.images.clear();
            }
            else
            {
                for (int i = 0; i < f.n_total(); ++i)
                    first.images[i] = owner ? owner[i] : i;
            }
        }
        Kernel kernel{h, second && !ctx.runtime.exec.initializing_forces ? *second : first, f, owner};
        md::PairLoop loop;
        loop.run(ctx, kernel, "Rest2").flush_to(ctx);
    }
};

struct Rest2::State
{
    Frame f;
    std::map<std::pair<TagInt, TagInt>, int> bonds;
    Channels energy{};
    Pairs::Buffers pairs;
    double other_pair = 0, other_bond = 0;
    State(Frame source, const Rest2& h) : f(std::move(source))
    {
        if (!f.has("atoms", "solute") || f.span(kAtomSolute).cols() != 1)
            throw std::invalid_argument("Rest2 requires binary atoms.solute");
        if (units::has_frame_units(f) && units::frame_profile(f) != "metal")
            throw std::invalid_argument("Rest2 requires metal units");
        if (f.nlocal() < 1 || f.n_total() != f.nlocal() || !f.box.is_orthorhombic())
            throw std::invalid_argument("Rest2 requires local atoms and an orthorhombic cell");
        for (int d = 0; d < 3; ++d)
        {
            if (!f.box.periodic()[d] || !(f.box.length(d) > 2 * h.cutoff_))
                throw std::invalid_argument("Rest2 requires periodic lengths above twice cutoff");
        }
        auto tags = f.span(kAtom_tag);
        const int nlocal = f.nlocal();
        // The copied index may be stale after raw tag edits. Checking every
        // row also proves uniqueness before reuse.
        const auto& rows = f.meta.get(kTagIndex);
        bool valid = rows.size() == static_cast<std::size_t>(nlocal);
        for (int i = 0; valid && i < nlocal; ++i)
        {
            auto it = rows.find(tags[i]);
            valid = it != rows.end() && it->second == i;
        }
        if (!valid)
        {
            f.clear_tag_index();
            f.rebuild_tag_index(0, nlocal);
            if (rows.size() != static_cast<std::size_t>(nlocal))
                throw std::invalid_argument("Rest2 requires unique tags");
        }
        auto mask = f.span(kAtomSolute);
        pairs.resolve_types(f, h);
        auto masses = f.span(kAtom_mass);
        for (int i = 0; i < nlocal; ++i)
        {
            if (mask[i] != 0 && mask[i] != 1)
                throw std::invalid_argument("Rest2 requires binary atoms.solute");
            if (!(masses[i] > 0))
                throw std::invalid_argument("Rest2 requires positive masses");
        }
        for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz, kAtom_charge, kAtom_mass})
        {
            auto v = f.span(key);
            for (int i = 0; i < nlocal; ++i)
            {
                if (!std::isfinite(v[i]))
                    throw std::invalid_argument("Rest2 requires finite atom data");
            }
        }
        for (auto key : {kAtom_num_angle, kAtom_num_dihedral, kAtom_num_improper})
        {
            auto v = f.span(key);
            for (int i = 0; i < nlocal; ++i)
            {
                if (v[i])
                    throw std::invalid_argument("Rest2 supports bonds only");
            }
        }
        auto counts = f.span(kAtom_num_bond);
        auto partners = f.span(kAtom_bond_atom);
        auto kinds = f.span(kAtom_bond_type);
        for (int i = 0; i < nlocal; ++i)
        {
            int n = counts[i];
            if (n < 0 || n > partners.cols())
                throw std::invalid_argument("Rest2 invalid bond count");
            for (int b = 0; b < n; ++b)
            {
                auto j = partners(i, b);
                const int type = kinds(i, b);
                if (!h.bond_coeffs_.contains(type))
                    throw std::invalid_argument("Rest2 missing coefficients for bond type");
                if (!rows.contains(j) || tags[i] == j || !bonds.emplace(std::minmax(tags[i], j), type).second)
                    throw std::invalid_argument("Rest2 requires unique bonds between distinct tags");
            }
        }
        if (!bonds.empty())
            f.ensure_bonded_storage();
        f.build_special_list();
    }
    [[nodiscard]] bool match(const State& other) const
    {
        for (int d = 0; d < 3; ++d)
        {
            if (f.box.length(d) != other.f.box.length(d))
                throw std::invalid_argument("Rest2 boxes differ");
        }
        const auto& rows = f.meta.get(kTagIndex);
        const auto& other_rows = other.f.meta.get(kTagIndex);
        if (rows.size() != other_rows.size() || bonds != other.bonds)
            throw std::invalid_argument("Rest2 topology differs");
        const auto mask = f.span(kAtomSolute);
        const auto omask = other.f.span(kAtomSolute);
        const auto q = std::as_const(f).span(kAtom_charge);
        const auto oq = std::as_const(other.f).span(kAtom_charge);
        const auto m = f.span(kAtom_mass);
        const auto om = other.f.span(kAtom_mass);
        bool aligned = true;
        for (auto [tag, i] : rows)
        {
            auto it = other_rows.find(tag);
            if (it == other_rows.end() || mask[i] != omask[it->second] || q[i] != oq[it->second] ||
                m[i] != om[it->second] || pairs.types[i] != other.pairs.types[it->second])
            {
                throw std::invalid_argument("Rest2 requires matching tags, "
                                            "membership, charge, mass and atom type");
            }
            aligned &= i == it->second;
        }
        return aligned;
    }
    [[nodiscard]] double value(Channels w) const { return energy[0] + w[1] * energy[1] + w[2] * energy[2]; }
    void reuse(const Rest2& h, const Neighborhood& neighborhood, Channels w, Channels other)
    {
        const int n = f.nlocal();
        Pairs::Kernel kernel{h, pairs, f, nullptr};
        const auto* x = f.span(kAtom_x).data();
        const auto* y = f.span(kAtom_y).data();
        const auto* z = f.span(kAtom_z).data();
        std::vector<Trial> current(device::max_team());
        for (auto& t : current)
            t.forces.resize(n);
        md::PairChunk scratch; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
        std::atomic<bool> singular{false};
        const auto& list = neighborhood.list;
#pragma omp parallel for schedule(static)
        for (int ii = 0; ii < list.inum; ++ii)
        {
            const int i = list.ilist[ii];
            const auto row = kernel.row(i);
            const double xi = x[i];
            const double yi = y[i];
            const double zi = z[i];
            int rank = 0;
#ifdef _OPENMP
            rank = omp_get_thread_num();
#endif
            for (int k = 0; k < list.numneigh[i]; ++k)
            {
                const int j = list.neighbors[list.firstneigh[i] + k];
                double dx = xi - x[j];
                double dy = yi - y[j];
                double dz = zi - z[j];
                f.box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= kernel.cutoff_sq())
                    continue;
                if (r2 == 0 && kernel.singular_at_zero(i, j))
                {
                    singular = true;
                    continue;
                }
                auto term = kernel(row, {j, -1, 0, r2, dx, dy, dz}, scratch);
                current[rank].add(i, j, dx, dy, dz, term.fpair);
            }
        }
        if (singular)
            throw std::runtime_error("singular pair interaction at coincident sites");
        Trial::reduce(current, f);
        finish(h, w, other);
    }
    void run(const Rest2& h, Channels w, Channels other = {}, State* next = nullptr)
    {
        pairs.prepare(f.nlocal(), w, other);
        if (next)
            next->pairs.prepare(f.nlocal(), other, w);
        const double skin = 0.05 * h.cutoff_;
        auto saved = h.neighborhood_->load();
        if (saved && saved->covers(f, skin) && (!next || saved->covers(next->f, skin)))
        {
            reuse(h, *saved, w, other);
            if (next)
                next->reuse(h, *saved, other, w);
            return;
        }
        {
            bool unique = true;
            for (int d = 0; d < 3; ++d)
                unique &= f.box.length(d) > 2 * (h.cutoff_ + skin);
            if (unique)
                pairs.images.resize(8ULL * f.nlocal());
            NeighborList<> neighbors{h.cutoff_, skin};
            neighbors.set_atom_sort(1, std::nullopt, false);
            md::MD md;
            md.set_units("metal");
            md.set_neighbor_ref(neighbors);
            md.set_evaluator(Pairs(h, pairs, next ? &next->pairs : nullptr));
            md.set_integrator(NextReplica(next ? &next->f : nullptr));
            md.enable_profiling(ProfileLevel::off);
            md.build();
            md.run(f, next ? 1 : 0);
            if (!pairs.images.empty() && neighbors.n_rebuilds() == 1)
            {
                auto cache = std::make_shared<Neighborhood>();
                cache->list = neighbors.pairs();
                cache->list.for_each_pair([&](int, int j, int slot) { cache->list.neighbors[slot] = pairs.images[j]; });
                const auto& initial = next ? next->f : f;
                for (int d = 0; d < 3; ++d)
                    cache->lengths[d] = initial.box.length(d);
                auto x = initial.span(kAtom_x);
                auto y = initial.span(kAtom_y);
                auto z = initial.span(kAtom_z);
                cache->reference.resize(initial.nlocal());
                for (int i = 0; i < initial.nlocal(); ++i)
                    cache->reference[i] = {x[i], y[i], z[i]};
                h.neighborhood_->store(std::move(cache));
            }
        }
        if (next)
        {
            // The working Frame now holds the second configuration.
            std::swap(f, next->f);
            next->finish(h, other, w);
        }
        finish(h, w, other);
    }
    void finish(const Rest2& h, Channels w, Channels other)
    {
        energy = {};
        for (auto& s : pairs.sums)
        {
            for (int c = 0; c < 3; ++c)
                energy[c] += s[c];
        }
        f.meta.get(kEnergyPair) = value(w);
        other_pair = value(other);
        md::Voigt6 vir;
        double bond_energy = 0;
        auto mask = f.span(kAtomSolute);
        const auto pos = std::array{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
        auto force = std::array{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
        const auto& rows = f.meta.get(kTagIndex);
        for (const auto& [tags, type] : bonds)
        {
            const auto [a, b] = tags;
            const auto [spring, length] = h.bond_coeffs_.at(type);
            const int i = rows.at(a);
            const int j = rows.at(b);
            const int channel = mask[i] + mask[j];
            auto delta = [&](int k) { return static_cast<double>(pos[k][i]) - pos[k][j]; };
            double x = delta(0);
            double y = delta(1);
            double z = delta(2);
            f.box.min_image(x, y, z);
            double r = std::sqrt(x * x + y * y + z * z);
            double dr = r - length;
            if (r == 0)
                throw std::invalid_argument("Rest2 coincident bond endpoints");
            double u = 0.5 * spring * dr * dr;
            energy[channel] += u;
            bond_energy += w[channel] * u;
            other_bond += other[channel] * u;
            double raw = -spring * dr / r;
            if (!pairs.trial.empty())
                pairs.trial[0].add(i, j, x, y, z, other[channel] * raw);
            double factor = w[channel] * raw;
            vir.add_pair(x, y, z, x * factor, y * factor, z * factor);
            const double displacement[] = {x, y, z};
            for (int k = 0; k < 3; ++k)
            {
                force[k][i] += factor * displacement[k];
                force[k][j] -= factor * displacement[k];
            }
        }
        vir.flush_to(f.meta.get(kStress));
        auto u = value(w);
        if (!std::isfinite(u))
            throw std::invalid_argument("Rest2 nonfinite energy");
        f.meta.get(kEnergy) = u;
        f.meta.get(kEnergyBond) = bond_energy;
    }
    void receive(Frame& out, double u) const
    {
        Trial::reduce(pairs.trial, out, &f.meta.get(kTagIndex));
        out.meta.get(kEnergy) = u;
        out.meta.get(kEnergyPair) = other_pair;
        out.meta.get(kEnergyBond) = other_bond;
    }
    void publish(Frame& out) const
    {
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::copy_n(f.span(key).data(), f.nlocal(), out.span(key).data());
        for (auto key : {kEnergy, kEnergyPair, kEnergyBond})
            out.meta.get(key) = f.meta.get(key);
        out.meta.get(kStress) = f.meta.get(kStress);
    }
};

double Rest2::evaluate(Frame& f, double l) const
{
    State s(f, *this);
    s.run(*this, weights(l));
    s.publish(f);
    return f.meta.get(kEnergy);
}
Rest2::Decision Rest2::attempt(Frame& x, Frame& y, double li, double lj, double draw) const
{
    if (&x == &y || !(draw >= 0 && draw < 1))
        throw std::invalid_argument("Rest2 requires distinct frames and draw in [0,1)");
    auto wi = weights(li);
    auto wj = weights(lj);
    State a(x, *this);
    State b(y, *this);
    if (a.match(b))
    {
        a.run(*this, wi, wj, &b);
    }
    else
    {
        a.run(*this, wi, wj);
        b.run(*this, wj, wi);
    }
    Decision d{a.value(wi),
               b.value(wj),
               b.value(wi),
               a.value(wj),
               0,
               false,
               {a.energy[2], a.energy[1], a.energy[0]},
               {b.energy[2], b.energy[1], b.energy[0]}};
    if (!std::isfinite(d.ui_y) || !std::isfinite(d.uj_x))
        throw std::invalid_argument("Rest2 nonfinite trial energy");
    // Cancel the solvent channel before rounding the exchange difference.
    const double delta = (wi[1] - wj[1]) * (b.energy[1] - a.energy[1]) + (wi[2] - wj[2]) * (b.energy[2] - a.energy[2]);
    d.probability = internal::exchange_probability(beta_, delta);
    d.accepted = draw < d.probability;
    if (d.accepted)
    {
        const auto& rows = b.f.meta.get(kTagIndex);
        internal::swap_configurations(x, y, rows);
        auto ix = x.span(kAtom_image);
        auto iy = y.span(kAtom_image);
        for (auto [tag, i] : a.f.meta.get(kTagIndex))
        {
            int j = rows.at(tag);
            for (int k = 0; k < 3; ++k)
                std::swap(ix(i, k), iy(j, k));
        }
        b.receive(x, d.ui_y);
        a.receive(y, d.uj_x);
    }
    else
    {
        a.publish(x);
        b.publish(y);
    }
    return d;
}
} // namespace ATV::cpu::path
