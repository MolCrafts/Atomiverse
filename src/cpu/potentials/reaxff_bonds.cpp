#include "atomiverse/cpu/potentials/reaxff_bonds.h"
#include "atomiverse/core/internal/read_finite.h"
#include "atomiverse/core/physical_units.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ATV::cpu
{
constexpr std::size_t kRetainedEdgesPerAtom = 32;

// A record occupies a fixed number of lines. Do not let a missing value
// consume the first column of the next record.
class ReaxFFBonds::Records
{
  public:
    explicit Records(const std::string& text) : input_(text)
    {
        std::string title;
        std::getline(input_, title);
        // A unit declaration can follow a comment marker on the title line.
        std::ranges::replace_if(title, [](char c) { return c == '#' || c == '!'; }, ' ');
        std::istringstream header(title);
        std::string token;
        while (header >> token)
        {
            if (token == "UNITS:" && (!(header >> token) || token != "real"))
                throw std::invalid_argument("ReaxFFBonds: supply real parameter units");
        }
    }
    std::istringstream line()
    {
        std::string s;
        if (!std::getline(input_, s))
            throw std::invalid_argument("ReaxFFBonds: truncated parameter set");
        return std::istringstream(s.substr(0, s.find_first_of("!#")));
    }
    int count()
    {
        auto row = line();
        int n = 0;
        if (!(row >> n) || n < 0 || !(row >> std::ws).eof())
            throw std::invalid_argument("ReaxFFBonds: expected a nonnegative record count");
        return n;
    }
    static void read(std::istringstream row, std::span<double> fields)
    {
        for (auto& v : fields)
        {
            if (!detail::read_finite(row, v))
                throw std::invalid_argument("ReaxFFBonds: expected finite numeric parameters");
        }
        if (!(row >> std::ws).eof())
            throw std::invalid_argument("ReaxFFBonds: unsupported record width");
    }

  private:
    std::istringstream input_;
};

ReaxFFBonds::ReaxFFBonds(const std::string& text, const std::map<int, std::string>& mapping)
{
    index_.fill(-1);
    std::map<std::string, int> labels;
    for (const auto& [z, label] : mapping)
    {
        const int id = static_cast<int>(labels.size());
        if (z < 1 || z > 118 || label.empty() || !labels.emplace(label, id).second)
            throw std::invalid_argument("ReaxFFBonds: map atomic numbers 1..118 to distinct labels");
        index_[z] = id;
    }
    if (labels.empty())
        throw std::invalid_argument("ReaxFFBonds: select at least one element");
    Records file(text);
    const int globals = file.count();
    if (globals < 38)
        throw std::invalid_argument("ReaxFFBonds: need at least 38 general parameters");
    for (int k = 0; k < globals; ++k)
    {
        double value = 0;
        Records::read(file.line(), {&value, 1});
        if (k < 38)
            global_[k] = value;
    }
    cutoff_order_ = 0.01 * global_[29];
    if (!(cutoff_order_ > 0 && cutoff_order_ < 1 && global_[0] > 0 && global_[1] > 0))
        throw std::invalid_argument("ReaxFFBonds: invalid order cutoff or coordination parameters");
    const auto n = labels.size();
    elements_.resize(n);
    bonds_.resize(n * n);
    std::vector<int> selected;
    const int atoms = file.count();
    for (int k = 0; k < 3; ++k)
        file.line();
    for (int k = 0; k < atoms; ++k)
    {
        auto row = file.line();
        std::string label;
        row >> label;
        double a[32];
        Records::read(std::move(row), {a, 8});
        for (int offset = 8; offset < 32; offset += 8)
            Records::read(file.line(), {a + offset, 8});
        const auto it = labels.find(label);
        if (it == labels.end())
        {
            selected.push_back(-1);
            continue;
        }
        const int id = it->second;
        if (elements_[id].mass != 0 || a[0] <= 0 || a[1] <= 0 || a[2] <= 0)
            throw std::invalid_argument("ReaxFFBonds: duplicate or invalid selected atom");
        selected.push_back(id);
        elements_[id] = {a[1], a[2] < 21 ? a[10] : a[27], a[2], a[20], a[19], a[21], {a[0], a[6], a[16]}};
    }
    for (const auto& e : elements_)
    {
        if (e.mass == 0)
            throw std::invalid_argument("ReaxFFBonds: selected label missing from atom table");
    }

    read_pairs(file, selected);
    for (auto& pair : bonds_)
    {
        // Beyond the largest crossing every active channel is below c/3.
        double limit = 0;
        for (const auto& channel : pair.channels)
        {
            if (channel.inv_radius == 0)
                continue;
            if (channel.coefficient >= 0 || channel.power <= 0 || !std::isfinite(channel.inv_radius))
                throw std::invalid_argument("ReaxFFBonds: require finite radii and decaying bond orders");
            const double power = std::log(cutoff_order_ / (3 * (1 + cutoff_order_))) / channel.coefficient;
            limit = std::max(limit, std::pow(power, 1 / channel.power) / channel.inv_radius);
        }
        const double cutoff = std::min<double>(neighbor_cutoff(), limit);
        pair.cutoff_sq = cutoff * cutoff;
    }
}

void ReaxFFBonds::read_pairs(Records& file, const std::vector<int>& selected)
{
    const auto n = elements_.size();
    const int atoms = static_cast<int>(selected.size());
    std::vector<bool> present(n * n);
    std::vector<bool> overridden(n * n);
    for (bool off : {false, true})
    {
        const int count = file.count();
        if (!off)
            file.line();
        for (int k = 0; k < count; ++k)
        {
            auto row = file.line();
            int u = 0;
            int v = 0;
            if (!(row >> u >> v) || u < 1 || u > atoms || v < 1 || v > atoms)
                throw std::invalid_argument("ReaxFFBonds: invalid atom index in pair record");
            double p[16]{};
            Records::read(std::move(row), {p, off ? 6U : 8U});
            if (!off)
                Records::read(file.line(), {p + 8, 8});
            const int i = selected[u - 1];
            const int j = selected[v - 1];
            if (i < 0 || j < 0)
                continue;
            const auto ij = i * n + j;
            const auto ji = j * n + i;
            auto& seen = off ? overridden : present;
            if (seen[ij])
                throw std::invalid_argument("ReaxFFBonds: duplicate pair record");
            seen[ij] = seen[ji] = true;
            auto& bond = bonds_[ij];
            if (!off)
            {
                mix(bond, elements_[i], elements_[j], p);
            }
            else
            {
                for (int h = 0; h < 3; ++h)
                {
                    if (p[3 + h] > 0 && bond.channels[h].inv_radius > 0)
                        bond.channels[h].inv_radius = 1 / p[3 + h];
                }
            }
            bonds_[ji] = bond;
        }
    }
    if (std::ranges::find(present, false) != present.end())
        throw std::invalid_argument("ReaxFFBonds: supply all selected bond pairs");
}

void ReaxFFBonds::mix(Bond& bond, const Element& a, const Element& b, const double* p) const
{
    bond.be1 = p[3];
    bond.be2 = p[8];
    bond.correction13 = p[5] >= 0.001;
    bond.over = p[14] >= 0.001;
    bond.terminal =
        std::trunc(global_[37]) == 2 || (std::min(a.mass, b.mass) == 12 && std::max(a.mass, b.mass) == 15.999);
    bond.boc3 = std::sqrt(a.boc3 * b.boc3);
    bond.boc4 = std::sqrt(a.boc4 * b.boc4);
    bond.boc5 = std::sqrt(a.boc5 * b.boc5);
    if (bond.be2 <= 0 || !std::isfinite(bond.boc3 + bond.boc4 + bond.boc5))
        throw std::invalid_argument("ReaxFFBonds: invalid energy or correction parameters");
    constexpr int exponent[] = {12, 9, 4};
    for (int h = 0; h < 3; ++h)
    {
        const int c = exponent[h];
        if (a.radius[h] > 0 && b.radius[h] > 0)
            bond.channels[h] = {2 / (a.radius[h] + b.radius[h]), p[c], p[c + (h == 2 ? 2 : 1)], p[h]};
    }
}

void ReaxFFBonds::build(const BuildContext& ctx)
{
    const std::string_view style = ctx.runtime.units.name();
    if (style != "real" && style != "metal")
        throw std::invalid_argument("ReaxFFBonds: use real or metal units");
    energy_scale_ = style == "real"
                        ? 1
                        : units::convert<units::PhysicalUnits::from_style(units::Style::real).energy(),
                                         units::PhysicalUnits::from_style(units::Style::metal).energy()>(1.);
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("ReaxFFBonds: use a single rank");
    sites_.resize(ctx.frame.nlocal());
    // Reserve address space without touching unused edge records.
    const auto capacity = kRetainedEdgesPerAtom * sites_.size();
    edges_.reserve(capacity);
    orders_.reserve(capacity);
    tags_.reserve(2 * capacity);
}

// van Duin et al., J. Phys. Chem. A 105, 9396 (2001).
// Store the Jacobian before applying the individual small-order clamps.
void ReaxFFBonds::correct(Edge& e)
{
    auto& i = sites_[e.i];
    auto& j = sites_[e.j];
    const auto& pair = bonds_[i.type * elements_.size() + j.type];
    const auto& a = elements_[i.type];
    const auto& b = elements_[j.type];
    double f = 1;
    if (pair.over)
    {
        const double f2 = i.exp1 + j.exp1;
        const double sum = i.exp2 + j.exp2;
        const double f3 = -std::log(.5 * sum) / global_[1];
        const double u = a.val + f2;
        const double v = b.val + f2;
        const double x = 1 / (u + f3);
        const double y = 1 / (v + f3);
        f = .5 * (u * x + v * y);
        // Differentiate the two valence quotients separately. The order
        // of operations is observable in isolated pi-channel forces.
        auto response = [&](const Site& site) {
            const double numerator = -global_[0] * site.exp1;
            const double denominator = numerator + site.exp2 / sum;
            const double left = a.val + (f2 + f3);
            const double right = b.val + (f2 + f3);
            // Round both products before subtraction even on targets
            // that contract floating-point expressions by default.
            const volatile double dl = u / (left * left) * denominator;
            const volatile double dr = v / (right * right) * denominator;
            return .5 * (numerator / left - dl + numerator / right - dr) / f;
        };
        e.df_i = response(i);
        e.df_j = response(j);
    }
    e.scale = f;
    if (pair.correction13)
    {
        const double shift = pair.boc4 * e.b * e.b;
        // Compute the logistic complement directly. Subtracting a
        // rounded order factor from one loses small coordination forces.
        auto logistic = [&](double h, double& derivative) {
            const double q = pair.boc3 * (h - shift) + pair.boc5;
            const double t = std::exp(-std::abs(q));
            const double inv = 1 / (1 + t);
            derivative = -pair.boc3 * (q > 0 ? inv : t * inv);
            return q > 0 ? t * inv : inv;
        };
        e.scale *= logistic(i.raw - a.val_boc, e.dg_i) * logistic(j.raw - b.val_boc, e.dg_j);
        e.dg_b = -2 * pair.boc4 * e.b * (e.dg_i + e.dg_j);
    }
    e.corrected = e.b * e.scale;
    // Save dB/db at fixed endpoint sums, including the logistic factors.
    e.gradient = e.scale + e.corrected * e.dg_b;
    e.scale *= f;
    e.pi = e.p * e.scale;
    e.pipi = e.q * e.scale;
    if (!std::isfinite(e.corrected + e.pi + e.pipi))
        throw std::domain_error("ReaxFFBonds: nonfinite corrected bond order");
    if (e.corrected >= 1e-10)
    {
        i.total += e.corrected;
        j.total += e.corrected;
    }
}

double ReaxFFBonds::energy(Edge& e)
{
    auto& i = sites_[e.i];
    auto& j = sites_[e.j];
    const auto& pair = bonds_[i.type * elements_.size() + j.type];
    const double sigma = e.corrected - e.pi - e.pipi;
    const double s = sigma < 1e-10 ? 0 : sigma;
    const double power = std::pow(s, pair.be2);
    const double factor = -pair.channels[0].depth * std::exp(pair.be1 * (1 - power));
    double value = factor * s - pair.channels[1].depth * (e.pi < 1e-10 ? 0 : e.pi) -
                   pair.channels[2].depth * (e.pipi < 1e-10 ? 0 : e.pipi);
    e.d_order = factor * (1 - pair.be1 * pair.be2 * power);
    e.d_pi = -pair.channels[1].depth - e.d_order;
    e.d_pipi = -pair.channels[2].depth - e.d_order;
    if (pair.terminal && e.corrected >= 1)
    {
        const double deviation = i.total - elements_[i.type].val + j.total - elements_[j.type].val;
        const double weight = 1 / (1 + 25 * std::exp(global_[4] * deviation));
        const double diff = e.corrected - 2.5;
        const double prefactor = global_[10] * std::exp(-global_[7] * diff * diff) * weight;
        const double left = prefactor * std::exp(-global_[3] * (i.total - e.corrected));
        const double right = prefactor * std::exp(-global_[3] * (j.total - e.corrected));
        const double extra = left + right;
        value += extra;
        e.d_order += extra * (global_[3] - 2 * global_[7] * diff);
        const double common = global_[4] * (weight - 1) * extra;
        i.d_total += common - global_[3] * left;
        j.d_total += common - global_[3] * right;
    }
    return value;
}

// Each order contributes to both endpoint sums. Transpose the two sums
// once per site instead of walking a neighbor's bonds per edge.
void ReaxFFBonds::propagate(Edge& e)
{
    auto& i = sites_[e.i];
    auto& j = sites_[e.j];
    const double db = e.d_order + i.d_total + j.d_total;
    const double pi = e.pi * e.d_pi + e.pipi * e.d_pipi;
    const double dg = e.corrected * db + pi;
    const double df = dg + pi;
    i.d_raw += df * e.df_i + dg * e.dg_i;
    j.d_raw += df * e.df_j + dg * e.dg_j;
    e.gradient = (db * e.gradient + pi * e.dg_b) * e.db + e.scale * (e.d_pi * e.dp + e.d_pipi * e.dq);
}

void ReaxFFBonds::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto& runtime = ctx.runtime.md;
    const auto* list = runtime.pair_list;
    if (!list || list->cutoff < neighbor_cutoff())
        throw std::runtime_error("ReaxFFBonds: register a half neighbor list covering 5 angstrom");
    if (frame.nghost() && (!runtime.image_owner || runtime.image_owner_rows != frame.n_total()))
        throw std::runtime_error("ReaxFFBonds: require local periodic image owners");
    if (!frame.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("ReaxFFBonds: set atomic_number on every atom");
    const auto species = std::as_const(frame).span(kAtom_atomic_number);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const int owned = frame.nlocal();
    if (owned != static_cast<int>(sites_.size()))
        throw std::runtime_error("ReaxFFBonds: rebuild after changing atom count");
    for (int i = 0; i < owned; ++i)
    {
        const int z = species[i];
        if (z < 1 || z > 118 || index_[z] < 0)
            throw std::invalid_argument("ReaxFFBonds: map every Frame atomic_number");
        sites_[i] = {};
        sites_[i].type = index_[z];
    }
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    edges_.clear();
    const auto edge_limit = kRetainedEdgesPerAtom * sites_.size();
    list->for_each_pair([&](int i, int row) {
        const int j = row < owned ? row : runtime.image_owner[row];
        const auto& pair = bonds_[sites_[i].type * elements_.size() + sites_[j].type];
        const double dx = x[i] - x[row];
        const double dy = y[i] - y[row];
        const double dz = z[i] - z[row];
        const double rr = dx * dx + dy * dy + dz * dz;
        if (rr > pair.cutoff_sq)
            return;
        if (!(rr > 0))
            throw std::invalid_argument("ReaxFFBonds: require distinct positions");
        const double r = std::sqrt(rr);
        double order[3]{};
        double derivative[3]{};
        for (int h = 0; h < 3; ++h)
        {
            const auto& channel = pair.channels[h];
            if (channel.inv_radius == 0)
                continue;
            const double exponent = channel.coefficient * std::pow(r * channel.inv_radius, channel.power);
            order[h] = (h == 0 ? 1 + cutoff_order_ : 1) * std::exp(exponent);
            derivative[h] = order[h] * exponent * channel.power / rr;
        }
        const double b = order[0] + order[1] + order[2] - cutoff_order_;
        if (b < 0)
            return;
        if (edges_.size() == edge_limit)
        {
            throw std::length_error("ReaxFFBonds: more than " + std::to_string(kRetainedEdgesPerAtom) +
                                    " retained bonds per atom on average (half list)");
        }
        auto& e = edges_.emplace_back();
        e.i = i;
        e.j = j;
        e.x = dx;
        e.y = dy;
        e.z = dz;
        e.b = b;
        e.p = order[1];
        e.q = order[2];
        e.db = derivative[0] + derivative[1] + derivative[2];
        e.dp = derivative[1];
        e.dq = derivative[2];
        sites_[i].raw += b;
        sites_[j].raw += b;
    });
    for (auto& site : sites_)
    {
        const double delta = site.raw - elements_[site.type].val;
        site.exp1 = std::exp(-global_[0] * delta);
        site.exp2 = std::exp(-global_[1] * delta);
    }
    for (auto& edge : edges_)
        correct(edge);
    double sum = 0;
    for (auto& edge : edges_)
        sum += energy(edge);
    if (!std::isfinite(sum))
        throw std::domain_error("ReaxFFBonds: nonfinite bond energy");
    if (ctx.forces_requested || ctx.stress_requested)
    {
        for (auto& edge : edges_)
            propagate(edge);
        md::ForcePass pass(ctx);
        pass.open(1);
        auto rows = pass.rows(0);
        md::Voigt6 virial;
        for (const auto& e : edges_)
        {
            const double magnitude = -energy_scale_ * (e.gradient + (sites_[e.i].d_raw + sites_[e.j].d_raw) * e.db);
            const double fx = magnitude * e.x;
            const double fy = magnitude * e.y;
            const double fz = magnitude * e.z;
            if (ctx.forces_requested)
            {
                rows.fx[e.i] += fx;
                rows.fy[e.i] += fy;
                rows.fz[e.i] += fz;
                rows.fx[e.j] -= fx;
                rows.fy[e.j] -= fy;
                rows.fz[e.j] -= fz;
            }
            if (ctx.stress_requested)
                virial.add_pair(e.x, e.y, e.z, fx, fy, fz);
        }
        if (ctx.stress_requested)
            virial.flush_to(frame.meta.get(kStress));
    }
    frame.meta.get(kEnergy) += energy_scale_ * sum;
    frame.meta.get(kEnergyBond) += energy_scale_ * sum;
    tags_.clear();
    orders_.clear();
    for (const auto& e : edges_)
    {
        if (e.corrected >= 1e-10)
        {
            tags_.push_back(std::min(tags[e.i], tags[e.j]));
            tags_.push_back(std::max(tags[e.i], tags[e.j]));
            orders_.push_back(e.corrected);
        }
    }
}
} // namespace ATV::cpu
