/// @file cpu/potentials/uf3.cpp
/// @brief Cubic tensor products following Xie, Rupp & Hennig (2023), doi:10.1038/s41524-023-01092-7.
#include "atomiverse/cpu/potentials/uf3.h"
#include "atomiverse/core/internal/read_finite.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <deque>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{
namespace
{
using Four = std::array<double, 4>;
using Cubics = std::array<Four, 4>;

struct Basis
{
    int offset;
    Four value, slope;
};

struct Grid
{
    std::vector<double> knots;
    std::vector<Cubics> pieces;
    double scale{};

    // On span s the degree-zero basis is one at s+3. Raise the degree
    // by distributing each polynomial to its two children, in local t.
    void expand(bool uniform)
    {
        const int spans = static_cast<int>(knots.size()) - 7;
        const double step = (knots.back() - knots.front()) / spans;
        scale = uniform ? 1 / step : 0;
        pieces.resize(spans);
        for (int s = 0; s < spans; ++s)
        {
            const double lo = knots[s + 3];
            const double h = knots[s + 4] - lo;
            if (!(h > 0 && std::isfinite(1 / h)) || (uniform && std::abs(h - step) > 1e-10 * step))
            {
                throw std::invalid_argument("UF3: require increasing spans and uniform spacing for uk");
            }
            auto& p = pieces[s];
            p[3][0] = 1;
            for (int degree = 1; degree <= 3; ++degree)
            {
                Cubics next{};
                for (int j = 4 - degree; j < 4; ++j)
                {
                    // Only nonempty supports containing this span are visited.
                    const double width = knots[s + j + degree] - knots[s + j];
                    const double a = (lo - knots[s + j]) / width;
                    const double b = h / width;
                    for (int k = 0; k < degree; ++k)
                    {
                        next[j][k] += a * p[j][k];
                        next[j][k + 1] += b * p[j][k];
                        next[j - 1][k] += (1 - a) * p[j][k];
                        next[j - 1][k + 1] -= b * p[j][k];
                    }
                }
                p = next;
            }
        }
    }

    [[nodiscard]] int span(double r) const
    {
        const int last = static_cast<int>(pieces.size()) - 1;
        if (scale > 0)
        {
            return std::min(last, static_cast<int>((r - knots.front()) * scale));
        }
        return static_cast<int>(std::upper_bound(knots.begin() + 4, knots.end() - 4, r) - (knots.begin() + 4));
    }

    template <bool Derivatives>
    [[nodiscard]] Basis basis(double r) const
    {
        const int s = span(r);
        const double inv = 1 / (knots[s + 4] - knots[s + 3]);
        const double t = (r - knots[s + 3]) * inv;
        Basis result{s, {}, {}};
        for (int j = 0; j < 4; ++j)
        {
            const auto& p = pieces[s][j];
            result.value[j] = ((p[3] * t + p[2]) * t + p[1]) * t + p[0];
            if constexpr (Derivatives)
            {
                result.slope[j] = ((3 * p[3] * t + 2 * p[2]) * t + p[1]) * inv;
            }
        }
        return result;
    }
};

struct PairTable
{
    Grid grid;
    std::vector<Four> polynomial;
    double radius{};
    const Grid* leg_grid{};
    bool mixed_grids{};
};

struct TripleTable
{
    Grid a, b, c;
    std::vector<double> coefficients;
    int nb{}, nc{};

    template <bool Derivatives>
    [[nodiscard]] Four contract(const Basis& u, const Basis& v, const Basis& w) const
    {
        // Each contiguous jk row feeds both the value and the jk derivative.
        // Contract ik next, then ij. The same 64 entries give all four results.
        Four result{};
        const auto* first = coefficients.data() + (std::ptrdiff_t{u.offset} * nb + v.offset) * nc + w.offset;
        for (int l = 0; l < 4; ++l)
        {
            double p{};
            double q{};
            double s{};
            for (int m = 0; m < 4; ++m)
            {
                const double* row = first + (std::ptrdiff_t{l} * nb + m) * nc;
                double value{};
                double slope{};
                for (int n = 0; n < 4; ++n)
                {
                    value += row[n] * w.value[n];
                    if constexpr (Derivatives)
                    {
                        slope += row[n] * w.slope[n];
                    }
                }
                p += value * v.value[m];
                if constexpr (Derivatives)
                {
                    q += value * v.slope[m];
                    s += slope * v.value[m];
                }
            }
            result[0] += u.value[l] * p;
            if constexpr (Derivatives)
            {
                result[1] += u.slope[l] * p;
                result[2] += u.value[l] * q;
                result[3] += u.value[l] * s;
            }
        }
        return result;
    }
};

struct Reader
{
    std::istringstream input;
    std::size_t limit;
    bool uniform{};

    void grid(Grid& g, double cutoff, int size)
    {
        if (size < 8 || static_cast<std::size_t>(size) > limit || !(cutoff > 0 && std::isfinite(cutoff * cutoff)))
        {
            throw std::invalid_argument("UF3: invalid knot count or cutoff");
        }
        g.knots.resize(size);
        for (double& r : g.knots)
        {
            if (!detail::read_finite(input, r) || r < 0)
            {
                throw std::invalid_argument("UF3: expected finite nonnegative knots");
            }
        }
        for (int i = 0; i < 4; ++i)
        {
            if (g.knots[i] != g.knots.front() || g.knots[size - 1 - i] != cutoff)
            {
                throw std::invalid_argument("UF3: clamp both ends four times and end at the cutoff");
            }
        }
        g.expand(uniform);
    }

    void values(std::vector<double>& c, std::size_t size)
    {
        if (size > limit)
        {
            throw std::invalid_argument("UF3: coefficient count exceeds input length");
        }
        c.resize(size);
        for (double& v : c)
        {
            if (!detail::read_finite(input, v))
            {
                throw std::invalid_argument("UF3: expected finite spline coefficients");
            }
        }
    }

    void pair(PairTable& table)
    {
        int n{};
        int count{};
        double cutoff{};
        if (!(input >> cutoff >> n))
        {
            throw std::invalid_argument("UF3: expected pair cutoff and knot count");
        }
        grid(table.grid, cutoff, n);
        if (!(input >> count) || count != n - 4)
        {
            throw std::invalid_argument("UF3: pair dimension must be knot count minus four");
        }
        std::vector<double> c;
        values(c, count);
        table.polynomial.resize(n - 7);
        for (int s = 0; s < n - 7; ++s)
        {
            for (int j = 0; j < 4; ++j)
            {
                for (int k = 0; k < 4; ++k)
                {
                    table.polynomial[s][k] += c[s + j] * table.grid.pieces[s][j][k];
                }
            }
        }
    }

    void triple(TripleTable& table, bool symmetric)
    {
        double a{};
        double b{};
        double c{};
        int na{};
        int nb{};
        int nc{};
        int count{};
        if (!(input >> c >> b >> a >> nc >> nb >> na) || a != b || c != 2 * a)
        {
            throw std::invalid_argument("UF3: expected jk, ik, ij cutoffs 2R, R, R and knot counts");
        }
        grid(table.c, c, nc);
        grid(table.b, b, nb);
        grid(table.a, a, na);
        if (!(input >> count >> table.nb >> table.nc) || count != na - 4 || table.nb != nb - 4 || table.nc != nc - 4 ||
            limit / count / table.nb < static_cast<std::size_t>(table.nc))
        {
            throw std::invalid_argument("UF3: invalid ij, ik, jk coefficient dimensions");
        }
        auto& coeff = table.coefficients;
        values(coeff, static_cast<std::size_t>(count) * table.nb * table.nc);
        if (!symmetric)
        {
            return;
        }
        if (table.a.knots != table.b.knots)
        {
            throw std::invalid_argument("UF3: identical neighbours require identical leg grids");
        }
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < i; ++j)
            {
                for (int k = 0; k < table.nc; ++k)
                {
                    if (coeff[(std::ptrdiff_t{i} * count + j) * table.nc + k] !=
                        coeff[(std::ptrdiff_t{j} * count + i) * table.nc + k])
                    {
                        throw std::invalid_argument("UF3: identical neighbours require symmetric coefficients");
                    }
                }
            }
        }
    }
};

struct Interaction
{
    const TripleTable* table{};
    bool swap{};
};
} // namespace

struct UF3::Model
{
    std::array<int, 119> index{};
    int count{};
    double cutoff{};
    std::vector<PairTable> pairs;
    std::deque<TripleTable> triples;
    std::vector<Interaction> interactions;

    Model(const std::string& text, const std::map<int, std::string>& mapping, bool threebody)
    {
        index.fill(-1);
        std::map<std::string, int> labels;
        for (const auto& [z, label] : mapping)
        {
            if (z < 1 || z > 118 || label.empty() || !labels.emplace(label, count).second)
            {
                throw std::invalid_argument("UF3: map atomic numbers 1..118 to distinct element labels");
            }
            index[z] = count++;
        }
        if (!count)
        {
            throw std::invalid_argument("UF3: supply an element mapping");
        }
        pairs.resize(static_cast<std::size_t>(count) * count);
        if (threebody)
        {
            interactions.resize(pairs.size() * count);
        }
        Reader reader{std::istringstream(text), text.size()};
        std::string header;
        while (std::getline(reader.input >> std::ws, header))
        {
            constexpr std::string_view prefix = "#UF3 POT UNITS: metal";
            if (!header.starts_with(prefix) ||
                (header.size() > prefix.size() && !std::isspace(static_cast<unsigned char>(header[prefix.size()]))))
            {
                throw std::invalid_argument("UF3: expected #UF3 POT UNITS: metal");
            }
            record(reader, labels);
            std::string end;
            if (!(reader.input >> end) || end != "#")
            {
                throw std::invalid_argument("UF3: expected # at end of block");
            }
        }
        for (const auto& p : pairs)
        {
            if (p.polynomial.empty() || p.radius > p.grid.knots.back())
            {
                throw std::invalid_argument("UF3: supply every pair covering its three-body radii");
            }
        }
        for (const auto& entry : interactions)
        {
            if (!entry.table)
            {
                throw std::invalid_argument("UF3: supply every centre and unordered neighbour pair");
            }
        }
    }

    void record(Reader& reader, const std::map<std::string, int>& labels)
    {
        auto& in = reader.input;
        std::string body;
        std::string i;
        std::string j;
        std::string k;
        std::string mode;
        int left{};
        int right{};
        if (!(in >> body >> i >> j) || (body != "2B" && body != "3B") || (body == "3B" && !(in >> k)) ||
            !(in >> left >> right >> mode) || left != 0 || right != 3 || (mode != "uk" && mode != "nk"))
        {
            throw std::invalid_argument("UF3: expected 2B or 3B labels, trims 0 3 and spacing uk or nk");
        }
        reader.uniform = mode == "uk";
        if (!labels.contains(i) || !labels.contains(j) ||
            (body == "3B" && (interactions.empty() || !labels.contains(k))))
        {
            in.ignore(std::numeric_limits<std::streamsize>::max(), '#');
            if (in)
            {
                in.unget();
            }
            return;
        }
        const int center = labels.at(i);
        const int u = labels.at(j);
        auto& p = pairs[center * count + u];
        if (body == "2B")
        {
            if (!p.polynomial.empty())
            {
                throw std::invalid_argument("UF3: duplicate pair");
            }
            reader.pair(p);
            cutoff = std::max(cutoff, p.grid.knots.back());
            if (center != u)
            {
                auto& reverse = pairs[u * count + center];
                reverse.grid = p.grid;
                reverse.polynomial = p.polynomial;
            }
            return;
        }
        const int v = labels.at(k);
        auto* row = interactions.data() + std::ptrdiff_t{center} * count * count;
        if (row[u * count + v].table)
        {
            throw std::invalid_argument("UF3: duplicate triple");
        }
        auto& t = triples.emplace_back();
        reader.triple(t, u == v);
        row[v * count + u] = {&t, true};
        row[u * count + v] = {&t, false};
        for (auto [type, grid] : {std::pair{u, &t.a}, std::pair{v, &t.b}})
        {
            auto& leg = pairs[center * count + type];
            if (!leg.leg_grid)
            {
                leg.leg_grid = grid;
            }
            else if (leg.leg_grid->knots != grid->knots)
            {
                leg.mixed_grids = true;
            }
            leg.radius = std::max(leg.radius, grid->knots.back());
        }
    }
};

UF3::UF3(const std::string& text, const std::map<int, std::string>& mapping, bool threebody)
    : model_(std::make_shared<Model>(text, mapping, threebody))
{
}

AccReal UF3::neighbor_cutoff() const { return model_->cutoff; }

void UF3::build(const BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
    {
        throw std::invalid_argument("UF3: set units to metal");
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
    {
        arena->reserve(threads, ctx.frame.capacity());
    }
}

void UF3::launch(const LaunchContext& ctx)
{
    if (!ctx.runtime.md.full_pair_list)
    {
        throw std::runtime_error("UF3: install a full neighbor list");
    }
    if (!ctx.frame.has("atoms", kAtom_atomic_number.key))
    {
        throw std::invalid_argument("UF3: set atomic_number on every atom");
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
// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested lambdas share one centre and force accumulator
void UF3::evaluate(const LaunchContext& ctx) const
{
    constexpr bool derivatives = Forces || Stress;
    const auto& model = *model_;
    const auto& pl = *ctx.runtime.md.full_pair_list;
    auto& frame = ctx.frame;
    const auto* species = std::as_const(frame).span(kAtom_atomic_number).data();
    const int n = frame.n_total();
    for (int i = 0; i < n; ++i)
    {
        const int number = species[i];
        if (number < 1 || number > 118 || model.index[number] < 0)
        {
            throw std::invalid_argument("UF3: map every Frame atomic_number to a file label");
        }
    }
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    struct Leg
    {
        Vec3 delta;
        int atom{}, type{};
        double r{}, inv{};
        bool cached{};
        Basis basis{};
    };
    std::atomic<bool> invalid{false};
    md::ForcePass pass(ctx);
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one full-list sweep with bounded per-thread storage
    pass.for_each_chunk(pl.inum, [&](int chunk, int begin, int end, md::ForceRows rows) {
        double energy = 0;
        md::Voigt6 vir;
        constexpr int batch = 64;
        Leg legs[batch];
        for (int ii = begin; ii < end; ++ii)
        {
            const int i = pl.ilist[ii];
            const int first = pl.firstneigh[i];
            const int last = first + pl.numneigh[i];
            const int center = model.index[species[i]];
            const auto* pairs = model.pairs.data() + std::ptrdiff_t{center} * model.count;
            Vec3 fi = Vec3::zeros();
            auto next = [&](int& cursor, Leg& leg, bool tally) {
                while (cursor < last)
                {
                    const int j = pl.neighbors[cursor++];
                    const int type = model.index[species[j]];
                    const auto& pair = pairs[type];
                    const Vec3 u{x[j] - x[i], y[j] - y[i], z[j] - z[i]};
                    const double sq = u.norm_squared();
                    if (!(sq > 0 && std::isfinite(sq)))
                    {
                        invalid = true;
                        continue;
                    }
                    const double r = std::sqrt(sq);
                    const auto& grid = pair.grid;
                    if (tally && r < grid.knots.back())
                    {
                        if (r < grid.knots.front())
                        {
                            invalid = true;
                            continue;
                        }
                        const int s = grid.span(r);
                        const auto& p = pair.polynomial[s];
                        const double inv = 1 / (grid.knots[s + 4] - grid.knots[s + 3]);
                        const double t = (r - grid.knots[s + 3]) * inv;
                        energy += ((p[3] * t + p[2]) * t + p[1]) * t + p[0];
                        if constexpr (derivatives)
                        {
                            const Vec3 f = u * ((((3 * p[3] * t + 2 * p[2]) * t + p[1]) * inv) / r);
                            // Both directed visits contribute a full pair energy.
                            // The opposite row supplies the other endpoint.
                            if constexpr (Forces)
                            {
                                fi = fi + f * 2;
                            }
                            if constexpr (Stress)
                            {
                                vir.add_pair(-u.x(), -u.y(), -u.z(), f.x(), f.y(), f.z());
                            }
                        }
                    }
                    if (r > pair.radius)
                    {
                        continue;
                    }
                    leg.atom = j;
                    leg.type = type;
                    leg.r = r;
                    leg.inv = 1 / r;
                    leg.delta = u;
                    leg.cached = !pair.mixed_grids && r >= pair.leg_grid->knots.front();
                    if (leg.cached)
                    {
                        leg.basis = pair.leg_grid->basis<derivatives>(r);
                    }
                    return true;
                }
                return false;
            };
            auto scatter = [&](const Leg& leg, const Vec3& f) {
                if constexpr (Forces)
                {
                    rows.fx[leg.atom] += f.x();
                    rows.fy[leg.atom] += f.y();
                    rows.fz[leg.atom] += f.z();
                    fi = fi - f;
                }
                if constexpr (Stress)
                {
                    vir.add_pair(leg.delta.x(), leg.delta.y(), leg.delta.z(), f.x(), f.y(), f.z());
                }
            };
            auto triplet = [&](const Leg& j, const Leg& k) {
                const auto entry = model.interactions[(center * model.count + j.type) * model.count + k.type];
                const TripleTable& t = *entry.table;
                const auto& a = entry.swap ? k : j;
                const auto& b = entry.swap ? j : k;
                if (a.r > t.a.knots.back() || b.r > t.b.knots.back())
                {
                    return;
                }
                const Vec3 w = b.delta - a.delta;
                const double c = std::sqrt(w.norm_squared());
                if (!(c > 0))
                {
                    invalid = true;
                    return;
                }
                if (a.r < t.a.knots.front() || b.r < t.b.knots.front() || c < t.c.knots.front() || c > t.c.knots.back())
                {
                    return;
                }
                const auto d = t.contract<derivatives>(a.cached ? a.basis : t.a.basis<derivatives>(a.r),
                                                       b.cached ? b.basis : t.b.basis<derivatives>(b.r),
                                                       t.c.basis<derivatives>(c));
                energy += d[0];
                if constexpr (derivatives)
                {
                    const auto cross = w * (d[3] / c);
                    scatter(a, cross - a.delta * (d[1] * a.inv));
                    scatter(b, b.delta * (-d[2] * b.inv) - cross);
                }
            };

            // Process each new leg against its predecessors. Dense rows
            // replay only the prefix that did not fit in the resident batch.
            int cursor = first;
            int size = 0;
            while (size < batch && next(cursor, legs[size], true))
            {
                for (int j = 0; j < size; ++j)
                {
                    triplet(legs[j], legs[size]);
                }
                ++size;
            }
            const int overflow = cursor;
            Leg extra;
            Leg earlier;
            while (next(cursor, extra, true))
            {
                for (int j = 0; j < size; ++j)
                {
                    triplet(legs[j], extra);
                }
                int pos = overflow;
                while (pos < cursor - 1 && next(pos, earlier, false) && pos < cursor)
                {
                    triplet(earlier, extra);
                }
            }
            if constexpr (Forces)
            {
                rows.fx[i] += fi.x();
                rows.fy[i] += fi.y();
                rows.fz[i] += fi.z();
            }
        }
        pass.store(chunk, energy, vir);
    });
    if (invalid)
    {
        throw std::invalid_argument("UF3: use positive separations within the pair spline domain");
    }
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyPair) += energy;
    if constexpr (Stress)
    {
        pass.virial().flush_to(frame.meta.get(kStress));
    }
}
} // namespace ATV::cpu
