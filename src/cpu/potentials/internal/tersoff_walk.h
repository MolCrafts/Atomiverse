/// @brief Ordered parameter tables and full-list Newton traversal for directed Tersoff bonds.
#pragma once

#include <format>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu::internal
{
// Line breaks need not coincide with record boundaries. Check the entire
// stream for each candidate width so even numeric labels are unambiguous.
inline bool fits_tersoff_table(std::stringstream& records, int width)
{
    records.clear();
    records.seekg(0);
    std::string label;
    while (records >> label)
    {
        if (!(records >> label >> label))
            return false;
        for (int field = 0; field < width; ++field)
        {
            double value = 0;
            if (!(records >> value) || !std::isfinite(value) || (!records.eof() && !std::isspace(records.peek())))
                return false;
        }
    }
    return true;
}

template <int Width, int MinWidth = Width, class Triple, class Parse>
void read_tersoff(const std::string& text, const std::map<int, std::string>& mapping, double shift,
                  std::array<int, 119>& index, int& count, std::vector<Triple>& table, double& cutoff, Parse parse)
{
    index.fill(-1);
    std::map<std::string, int> labels;
    for (const auto& [z, label] : mapping)
    {
        if (z < 1 || z >= static_cast<int>(index.size()) || label.empty() || !labels.emplace(label, count).second)
            throw std::invalid_argument("Tersoff: map atomic numbers 1..118 to distinct labels");
        index[z] = count++;
    }
    if (!count || !std::isfinite(shift))
        throw std::invalid_argument("Tersoff: supply species and a finite shift in angstrom");
    table.resize(static_cast<std::size_t>(count) * count * count);
    std::istringstream lines(text);
    std::stringstream records;
    std::string line;
    std::string i;
    std::string j;
    std::string k;
    while (std::getline(lines, line))
    {
        const auto comment = line.find('#');
        if (comment != std::string::npos)
        {
            std::istringstream header(line.substr(comment + 1));
            std::string token;
            while (header >> token)
            {
                if (token == "UNITS:" && (!(header >> token) || token != "metal"))
                {
                    throw std::invalid_argument("Tersoff: supply a metal parameter file (UNITS: metal, "
                                                "eV and angstrom)");
                }
            }
            line.resize(comment);
        }
        records << line << '\n';
    }
    int width = Width;
    if constexpr (MinWidth != Width)
    {
        const bool shorter = fits_tersoff_table(records, MinWidth);
        if (shorter == fits_tersoff_table(records, Width))
        {
            throw std::invalid_argument(
                std::format("Tersoff: use a uniform table of {} or {} finite values per triple", MinWidth, Width));
        }
        width = shorter ? MinWidth : Width;
        records.clear();
        records.seekg(0);
    }
    while (records >> i)
    {
        double a[Width]{};
        if (!(records >> j >> k))
            throw std::invalid_argument("Tersoff: expected three labels");
        for (int field = 0; field < width; ++field)
        {
            if (!(records >> a[field]) || !std::isfinite(a[field]))
                throw std::invalid_argument(std::format("Tersoff: expected {} finite values per triple", width));
        }
        if (!labels.contains(i) || !labels.contains(j) || !labels.contains(k))
            continue;
        auto& p = table[(labels.at(i) * count + labels.at(j)) * count + labels.at(k)];
        if (p.cut != 0.0)
            throw std::invalid_argument(std::format("Tersoff: duplicate triple {} {} {}", i, j, k));
        parse(p, a, i, j, k);
        cutoff = std::max(cutoff, p.cut - shift);
    }
    for (const auto& p : table)
    {
        if (p.cut == 0.0)
            throw std::invalid_argument("Tersoff: provide each ordered species triple exactly once");
    }
    if (!(cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("Tersoff: shift must leave a finite positive range");
}

inline void prepare_tersoff(const BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
        throw std::invalid_argument("Tersoff: set units to metal");
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
}

// Non-owning view of the selected triples, valid for one launch.
template <class Triple>
struct TersoffWalk
{
    const std::array<int, 119>& index;
    int count;
    const std::vector<Triple>& table;
    double shift, cutoff;
    void launch(const LaunchContext& ctx) const
    {
        const auto& f = ctx.frame;
        if (!ctx.runtime.md.full_pair_list)
            throw std::runtime_error("Tersoff: install a full neighbor list");
        if (!f.has("atoms", kAtom_atomic_number.key))
            throw std::invalid_argument("Tersoff: set atomic_number on every atom");
        const auto species = f.span(kAtom_atomic_number);
        for (int i = 0; i < f.n_total(); ++i)
        {
            const int z = species[i];
            if (z <= 0 || z >= static_cast<int>(index.size()) || index[z] < 0)
                throw std::invalid_argument("Tersoff: map every Frame atomic_number to a file label");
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

    template <bool Forces, bool Stress>
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the bond-order rows
    void evaluate(const LaunchContext& ctx) const
    {
        constexpr bool derivatives = Forces || Stress;
        auto& f = ctx.frame;
        const auto& pl = *ctx.runtime.md.full_pair_list;
        const auto* x = f.span(kAtom_x).data();
        const auto* y = f.span(kAtom_y).data();
        const auto* z = f.span(kAtom_z).data();
        const auto* tag = std::as_const(f).span(kAtom_tag).data();
        const auto* species = f.span(kAtom_atomic_number).data();
        const double range2 = cutoff * cutoff;
        struct Leg
        {
            int atom{}, type{};
            Vec3 delta, u;
            double r{}, inv{};
        };
        struct Gradient
        {
            double radial_j, radial_k, angular;
        };
        std::atomic<bool> invalid_distance{false};
        md::ForcePass pass(ctx);
        // NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the bond-order rows
        pass.for_each_chunk(pl.inum, [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 vir;
            constexpr int batch = 64;
            Leg first[batch];
            Gradient cache[batch];
            for (int ii = begin; ii < end; ++ii)
            {
                const int i = pl.ilist[ii];
                const int nn = pl.numneigh[i];
                const auto* center = table.data() + std::ptrdiff_t{index[species[i]]} * count * count;
                Vec3 fi = Vec3::zeros();
                auto next_leg = [&](int& cursor, Leg& leg) {
                    while (cursor < nn)
                    {
                        const int j = pl.neighbors[pl.firstneigh[i] + cursor++];
                        const Vec3 d{x[j] - x[i], y[j] - y[i], z[j] - z[i]};
                        const double sq = d.norm_squared();
                        if (sq >= range2)
                            continue;
                        const double r = std::sqrt(sq);
                        if (r == 0 || r + shift <= 0)
                        {
                            invalid_distance.store(true, std::memory_order_relaxed);
                            continue;
                        }
                        leg = {j, index[species[j]], d, d * (1 / r), r + shift, 1 / r};
                        return true;
                    }
                    return false;
                };
                auto scatter = [&](const Leg& leg, const Vec3& force) {
                    if constexpr (Forces)
                    {
                        rows.fx[leg.atom] += force.x();
                        rows.fy[leg.atom] += force.y();
                        rows.fz[leg.atom] += force.z();
                        fi = fi - force;
                    }
                    if constexpr (Stress)
                        vir.add_pair(leg.delta.x(), leg.delta.y(), leg.delta.z(), force.x(), force.y(), force.z());
                };
                int cursor = 0;
                int size = 0;
                while (size < batch && next_leg(cursor, first[size]))
                    ++size;
                // Keep the first short row resident. For unusually long rows,
                // replay the tail for each directed bond, using bounded storage.
                auto bond = [&](const Leg& a) {
                    const int j = a.atom;
                    const auto* triples = center + a.type * count;
                    const Triple& p = triples[a.type];
                    if (a.r >= p.cut)
                        return;
                    const auto [fc, df] = p.template cutoff<derivatives>(a.r);
                    const auto& d = a.delta;
                    const bool odd = (tag[i] ^ tag[j]) & 1;
                    const bool owner = tag[i] == tag[j]
                                           ? (d.z() > 0 || (d.z() == 0 && (d.y() > 0 || (d.y() == 0 && d.x() > 0))))
                                           : (tag[i] > tag[j]) == odd;
                    double radial = 0;
                    if (owner)
                    {
                        const double rep = p.A * std::exp(-p.lambda1 * a.r);
                        double offset = 0;
                        if constexpr (requires { p.c0; })
                            offset = p.c0;
                        energy += fc * (rep + offset);
                        if constexpr (derivatives)
                            radial = rep * (p.lambda1 * fc - df) - offset * df;
                    }
                    double zeta = 0;
                    // Resolve dq/da and dq/db in the two unit-vector directions.
                    // The cross coefficient is shared before division by each physical length.
                    auto environment = [&](const Leg& b, Gradient& grad) {
                        const Triple& t = triples[b.type];
                        if (b.atom == j || b.r >= t.cut)
                        {
                            grad = {};
                            return 0.0;
                        }
                        const auto [fk, dfk] = t.template cutoff<derivatives>(b.r);
                        const double cosine = a.u.dot(b.u);
                        const auto [g, dg] = t.template angle<derivatives>(cosine);
                        double e = 1;
                        double L = 0;
                        if (t.lambda3 != 0)
                        {
                            const double w = t.lambda3 * (a.r - b.r);
                            const double arg = t.m == 3 ? w * w * w : w;
                            e = arg > 69.0776 ? 1e30 : arg < -69.0776 ? 0 : std::exp(arg);
                            L = t.m == 3 ? 3 * t.lambda3 * w * w : t.lambda3;
                        }
                        const double q = fk * g * e;
                        if constexpr (derivatives)
                        {
                            const double angular = dg * fk * e;
                            grad = {q * L - angular * cosine * a.inv, dfk * g * e - q * L - angular * cosine * b.inv,
                                    angular};
                        }
                        return q;
                    };
                    for (int k = 0; k < size; ++k)
                        zeta += environment(first[k], cache[k]);
                    int tail = cursor;
                    Leg b;
                    Gradient grad; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
                    while (next_leg(tail, b))
                        zeta += environment(b, grad);
                    const auto [bij, slope] = p.template order<derivatives>(zeta);
                    const double attr = -0.5 * p.B * std::exp(-p.lambda2 * a.r);
                    energy += fc * attr * bij;
                    if constexpr (derivatives)
                    {
                        radial += attr * bij * (p.lambda2 * fc - df);
                        Vec3 fj = a.u * radial;
                        const double scale = -attr * fc * slope;
                        if (scale != 0)
                        {
                            auto apply = [&](const Leg& leg, const Gradient& gradient) {
                                const double cross = scale * gradient.angular;
                                fj = fj + a.u * (scale * gradient.radial_j) + leg.u * (cross * a.inv);
                                scatter(leg, leg.u * (scale * gradient.radial_k) + a.u * (cross * leg.inv));
                            };
                            for (int k = 0; k < size; ++k)
                                apply(first[k], cache[k]);
                            tail = cursor;
                            while (next_leg(tail, b))
                            {
                                environment(b, grad);
                                apply(b, grad);
                            }
                        }
                        scatter(a, fj);
                    }
                };
                for (int j = 0; j < size; ++j)
                    bond(first[j]);
                int next = cursor;
                Leg extra;
                while (next_leg(next, extra))
                    bond(extra);
                if constexpr (Forces)
                {
                    rows.fx[i] += fi.x();
                    rows.fy[i] += fi.y();
                    rows.fz[i] += fi.z();
                }
            }
            pass.store(chunk, energy, vir);
        });
        if (invalid_distance)
            throw std::invalid_argument("Tersoff: physical and shifted distances must be positive");
        const double energy = pass.energy();
        f.meta.get(kEnergy) += energy;
        f.meta.get(kEnergyPair) += energy;
        if constexpr (Stress)
            pass.virial().flush_to(f.meta.get(kStress));
    }
};
} // namespace ATV::cpu::internal
