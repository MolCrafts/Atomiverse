/// @file Frozen local electrostatics of Lippert, Hutter and Parrinello,
/// Theor. Chem. Acc. 103, 124–140 (1999).
#include "atomiverse/cpu/gpw/gapw_augmentation.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>

#include "atomiverse/core/gto.h"
#include "atomiverse/cpu/gpw/internal/gapw_local.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::gpw
{
namespace
{
constexpr double four_pi = 4 * std::numbers::pi;

struct Gaussian
{
    int power;
    double exponent;

    // Integral of r^(power+l+2) exp(-a r^2) dr on the positive half-line.
    [[nodiscard]] double moment(int l) const
    {
        const double p = 0.5 * (power + l + 3);
        return 0.5 * std::tgamma(p) / std::pow(exponent, p);
    }

    // Split the multipole Green function at r. The lower integral is
    // a Boys function and the upper incomplete gamma terminates by parity.
    [[nodiscard]] double potential(int l, double r, double decay) const
    {
        const double x = exponent * r * r;
        const int d = (power - l) / 2;
        // Horner order for sum_j x^j/j!
        double poly = 1;
        for (int j = d; j > 0; --j)
            poly = poly * x / j + 1;
        const double outer = std::pow(r, l) * std::tgamma(d + 1) * decay * poly / (2 * std::pow(exponent, d + 1));
        return four_pi / (2 * l + 1) * (std::pow(r, power + 2) * boys_fn((power + l + 2) / 2, x) + outer);
    }
};

double gaunt(const RealHarmonic& a, const RealHarmonic& b, const RealHarmonic& c)
{
    double sum = 0;
    for (const auto& x : a)
    {
        for (const auto& y : b)
        {
            for (const auto& z : c)
            {
                sum += x.coeff * y.coeff * z.coeff *
                       sphere_monomial_integral(x.lx + y.lx + z.lx, x.ly + y.ly + z.ly, x.lz + y.lz + z.lz);
            }
        }
    }
    return sum;
}

} // namespace

struct internal::GapwLocal::Channel
{
    std::vector<std::vector<GapwProducts::Entry>> angular;
    std::vector<double> metric, moments, populations;
    double nuclear_moment = 0;
    double core = 0;
    double compensator = 0;

    void prepare(int l, const std::vector<Gaussian>& terms, const GapwKind& kind, int points)
    {
        const int n = static_cast<int>(terms.size());
        const auto size = static_cast<std::size_t>(n) * points;
        std::vector<double> density(size);
        std::vector<double> potential(size);
        const double solid_angle =
            four_pi * std::accumulate(std::begin(scf::lebedev::grid_302), std::end(scf::lebedev::grid_302), 0.,
                                      [](double sum, const auto& p) { return sum + p.w; });
        moments.resize(n);
        populations.resize(n);
        for (int i = 0; i < n; ++i)
        {
            const auto term = terms[i];
            moments[i] = four_pi / (2 * l + 1) * term.moment(l);
            for (int j = 0; j < points; ++j)
            {
                const auto [r, w] = internal::radial_node(j, points);
                const double decay = std::exp(-term.exponent * r * r);
                const auto index = static_cast<std::size_t>(i) * points + j;
                density[index] = w * std::pow(r, term.power) * decay;
                potential[index] = term.potential(l, r, decay);
                if (l == 0)
                    populations[i] += density[index] * solid_angle / std::sqrt(four_pi);
            }
        }
        // K_ij = 1/2 sum_r w f_i V[f_j]. Keep the two orientations
        // distinct so the separate core and compensation terms are exact
        // even on a finite quadrature. One matrix serves every m and atom.
        metric.resize(static_cast<std::size_t>(n) * n);
        linalg::internal::gemm('T', 'N', n, n, points, 0.5, density.data(), points, potential.data(), points, 0,
                               metric.data(), n);
        if (l == 0)
        {
            nuclear_moment = -std::sqrt(four_pi) * kind.core_charge;
            core = nuclear_moment / moments[n - 2];
        }
        if (l <= kind.compensation_lmax)
            compensator = 1 / moments.back();
        if (!std::ranges::all_of(metric, [](double x) { return std::isfinite(x); }) || !std::isfinite(core) ||
            !std::isfinite(compensator))
            throw std::invalid_argument("GapwKind: use numerically resolvable Gaussian exponents");
    }

    void accumulate(const double* hard, const double* soft, GapwCenter& result, std::vector<double>& scratch,
                    std::span<double> q, std::span<double> dh, std::span<double> ds) const
    {
        const int n = static_cast<int>(moments.size());
        scratch.resize(4 * moments.size());
        auto* h = scratch.data();
        auto* s = h + n;
        auto* vh = s + n;
        auto* vs = vh + n;
        int mode = 0;
        for (const auto& couplings : angular)
        {
            std::ranges::fill(scratch, 0.);
            for (const auto& [pair, i, g, w] : couplings)
            {
                h[i] += w * hard[pair];
                s[i] += w * soft[pair];
            }
            double moment = 0;
            for (int i = 0; i < n - 2; ++i)
                moment += moments[i] * (h[i] - s[i]);
            if (angular.size() == 1)
            {
                result.monopole = moment / std::sqrt(four_pi);
                result.hard = std::inner_product(populations.begin(), populations.end(), h, 0.);
                result.soft = std::inner_product(populations.begin(), populations.end(), s, 0.);
                moment += nuclear_moment;
                h[n - 2] = core;
            }
            s[n - 1] = moment * compensator;
            for (int j = 0; j < n; ++j)
            {
                const auto* col = metric.data() + static_cast<std::size_t>(j) * n;
                for (int i = 0; i < n; ++i)
                {
                    vh[i] += col[i] * h[j];
                    vs[i] += col[i] * s[j];
                }
            }
            result.e_h += std::inner_product(h, h + n - 2, vh, 0.);
            result.e_s += std::inner_product(s, s + n - 2, vs, 0.);
            result.e_z += h[n - 2] * vh[n - 2];
            result.e_0 += s[n - 1] * vs[n - 1];
            if (dh.empty())
                continue;
            if (compensator != 0)
                q[mode++] = moment;
            // On a finite quadrature K is not symmetric. Differentiate x^T K x
            // with (K+K^T)x, including the dependence of s+g on both densities.
            for (int j = 0; j < n; ++j)
            {
                const auto* col = metric.data() + static_cast<std::size_t>(j) * n;
                vh[j] += std::inner_product(col, col + n, h, 0.);
                vs[j] += std::inner_product(col, col + n, s, 0.);
            }
            for (const auto& entry : couplings)
            {
                const int i = entry.radial;
                const double b = moments[i] * compensator * vs[n - 1];
                dh[entry.pair] += entry.gaunt * (vh[i] - b);
                ds[entry.pair] += entry.gaunt * (vs[i] - b);
            }
        }
    }
};

internal::GapwProducts::GapwProducts(std::span<const std::pair<int, double>> shells)
{
    struct Primitive
    {
        int l, m;
        double exponent;
    };
    std::vector<Primitive> primitives;
    int max_l = 0;
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (shells.empty())
        throw std::invalid_argument("GapwKind: supply primitive shells");
    for (const auto& [l, a] : shells)
    {
        if (l < 0 || l > 3 || !positive(a) || primitives.size() + 2 * static_cast<std::size_t>(l) + 1 > 128)
        {
            throw std::invalid_argument(
                "GapwKind: supply s through f shells with positive exponents and at most 128 functions");
        }
        for (int m = 0; m <= 2 * l; ++m)
            primitives.push_back({l, m, a});
        max_l = std::max(max_l, l);
    }
    count = static_cast<int>(primitives.size());
    degrees.resize(2 * max_l + 1);
    for (int l = 0; l <= 2 * max_l; ++l)
        degrees[l].harmonics = real_spherical_harmonics_normalized(l);
    for (int l = 0; l <= 2 * max_l; ++l)
    {
        auto& channel = degrees[l];
        channel.angular.resize(2 * l + 1);
        std::map<std::pair<int, double>, int> index;
        auto& terms = channel.terms;
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                const auto& a = primitives[i];
                const auto& b = primitives[j];
                const int power = a.l + b.l;
                if (l > power || l < std::abs(a.l - b.l) || (power - l) % 2 != 0)
                    continue;
                const auto key = std::pair{power, a.exponent + b.exponent};
                const auto [it, inserted] = index.emplace(key, static_cast<int>(terms.size()));
                if (inserted)
                    terms.emplace_back(power, key.second);
                for (int m = 0; m <= 2 * l; ++m)
                {
                    const double g =
                        gaunt(degrees[a.l].harmonics[a.m], degrees[b.l].harmonics[b.m], channel.harmonics[m]);
                    if (std::abs(g) > 1e-14)
                        channel.angular[m].push_back({i * (i + 1) / 2 + j, it->second, g, (i == j ? 1 : 2) * g});
                }
            }
        }
    }
}

internal::GapwLocal::~GapwLocal() = default;

internal::GapwLocal::GapwLocal(const GapwKind& kind, int points, std::optional<GapwTerm> term)
{
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (!positive(kind.core_exponent) || !positive(kind.compensation_exponent) || kind.core_charge < 0 ||
        !std::isfinite(kind.core_charge))
        throw std::invalid_argument("GapwKind: supply shells, nonnegative core charge and positive exponents");
    const internal::GapwProducts products(kind.shells);
    count_ = products.count;
    if (kind.compensation_lmax < 0 || kind.compensation_lmax >= static_cast<int>(products.degrees.size()))
        throw std::invalid_argument("GapwKind: set compensation_lmax from zero through twice the largest shell l");
    if (!term || term == GapwTerm::pbe_xc)
    {
        xc_ = std::make_unique<internal::GapwXc>(products, points);
        if (term)
            return;
    }
    channels.resize(products.degrees.size());
    for (int l = 0; l < static_cast<int>(channels.size()); ++l)
    {
        const auto& degree = products.degrees[l];
        auto& channel = channels[l];
        channel.angular = degree.angular;
        std::vector<Gaussian> terms;
        terms.reserve(degree.terms.size() + 2);
        for (const auto& [power, exponent] : degree.terms)
            terms.push_back({power, exponent});
        terms.push_back({l, kind.core_exponent});
        terms.push_back({l, kind.compensation_exponent});
        channel.prepare(l, terms, kind, points);
        if (channel.compensator != 0)
            modes_ += channel.angular.size();
    }
}

GapwCenter internal::GapwLocal::hartree(std::span<const double> h, std::span<const double> s,
                                        std::vector<double>& scratch, std::span<double> q, std::span<double> vh,
                                        std::span<double> vs) const
{
    GapwCenter result;
    const auto size = static_cast<std::size_t>(count_) * (count_ + 1) / 2;
    const bool energy_only = q.empty() && vh.empty() && vs.empty();
    if (h.size() != size || s.size() != size ||
        (!energy_only && (q.size() != modes_ || vh.size() != size || vs.size() != size)))
        throw std::invalid_argument("GAPW requires matching lower triangles and complete moments");
    for (const auto& channel : channels)
    {
        const auto modes = !energy_only && channel.compensator != 0 ? channel.angular.size() : 0;
        channel.accumulate(h.data(), s.data(), result, scratch, q.first(modes), vh, vs);
        q = q.subspan(modes);
    }
    return result;
}

void internal::GapwLocal::add_grid_adjoint(std::span<const double> dual, std::span<double> vh,
                                           std::span<double> vs) const
{
    const auto size = static_cast<std::size_t>(count_) * (count_ + 1) / 2;
    if (dual.size() != modes_ || vh.size() != size || vs.size() != size)
        throw std::invalid_argument("GAPW requires matching lower triangles and complete moments");
    for (const auto& channel : channels)
    {
        if (channel.compensator == 0)
            break;
        for (const auto& couplings : channel.angular)
        {
            for (const auto& entry : couplings)
            {
                const double b = dual.front() * entry.gaunt * channel.moments[entry.radial];
                vh[entry.pair] += b;
                vs[entry.pair] += b;
            }
            dual = dual.subspan(1);
        }
    }
}

GapwAugmentation::GapwAugmentation(std::vector<GapwKind> kinds, int radial_points, GapwTerm term)
    : kinds_(std::move(kinds)), radial_points_(radial_points), term_(term)
{
    if (term != GapwTerm::hartree && term != GapwTerm::pbe_xc)
        throw std::invalid_argument("GapwAugmentation: select Hartree or PBE XC");
    if (kinds_.empty() || radial_points < 2 || radial_points > 4096)
        throw std::invalid_argument("GapwAugmentation: supply kinds and 2..4096 radial points");
    std::array<bool, 119> seen{};
    for (const auto& kind : kinds_)
    {
        const int z = kind.atomic_number;
        if (z < 1 || z > 118 || seen[z])
            throw std::invalid_argument("GapwAugmentation: give each atomic number in 1..118 once");
        seen[z] = true;
        bases_.push_back(std::make_shared<Basis>(kind, radial_points, term));
    }
}

double GapwAugmentation::calc_energy(const Frame& input)
{
    if (input.nlocal() == 0 || input.nghost() != 0 || !input.has("atoms", "atomic_number") ||
        input.block("atoms").unset("tag") || !input.blocks.contains("gapw"))
        throw std::invalid_argument("GapwAugmentation: supply local atoms with tag, atomic_number and a gapw block");
    const auto tags = input.span(kAtom_tag);
    const auto species = input.span(kAtom_atomic_number);
    const auto owner = input.span(tag);
    const auto ii = input.span(row);
    const auto jj = input.span(column);
    const auto dh = input.span(hard);
    const auto ds = input.span(soft);
    if (owner.cols() != 1 || ii.cols() != 1 || jj.cols() != 1 || dh.cols() != 1 || ds.cols() != 1)
        throw std::invalid_argument("Supply scalar gapw columns tag, i, j, hard and soft");
    const int atoms = input.nlocal();
    TagIndex by_tag;
    std::vector<const Basis*> basis(atoms);
    std::vector<std::size_t> offsets(atoms + 1);
    for (int i = 0; i < atoms; ++i)
    {
        if (!by_tag.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags");
        const auto it = std::ranges::find(kinds_, species[i], &GapwKind::atomic_number);
        if (it == kinds_.end())
            throw std::invalid_argument("Supply a GapwKind for every atomic_number");
        basis[i] = bases_[it - kinds_.begin()].get();
        const int n = basis[i]->count();
        offsets[i + 1] = offsets[i] + n * (n + 1) / 2;
    }
    const int rows = input.block("gapw").rows();
    if (offsets.back() != static_cast<std::size_t>(rows))
        throw std::invalid_argument("Supply one complete lower triangle per atom in gapw");
    std::unique_ptr<double[]> packed_h;
    std::unique_ptr<double[]> packed_s;
    std::vector<unsigned char> filled;
    for (int k = 0; k < rows; ++k)
    {
        const auto it = by_tag.find(owner[k]);
        if (it == by_tag.end() || jj[k] < 0 || jj[k] > ii[k] || ii[k] >= basis[it->second]->count() ||
            !std::isfinite(dh[k]) || !std::isfinite(ds[k]))
        {
            throw std::invalid_argument(
                "Supply known gapw tags, 0 <= j <= i < basis size and finite hard and soft values");
        }
        const auto slot = offsets[it->second] + ii[k] * (ii[k] + 1) / 2 + jj[k];
        if (filled.empty())
        {
            if (slot == static_cast<std::size_t>(k))
                continue;
            // The validated prefix already occupies slots [0, k). Only a permutation needs a copy.
            packed_h = std::make_unique_for_overwrite<double[]>(rows);
            packed_s = std::make_unique_for_overwrite<double[]>(rows);
            std::copy_n(dh.data(), k, packed_h.get());
            std::copy_n(ds.data(), k, packed_s.get());
            filled.resize(rows);
            std::fill_n(filled.begin(), k, 1);
        }
        if (filled[slot] != 0)
            throw std::invalid_argument("Supply each gapw tag, i, j only once");
        filled[slot] = 1;
        packed_h[slot] = dh[k];
        packed_s[slot] = ds[k];
    }
    const auto* h = packed_h ? packed_h.get() : dh.data();
    const auto* s = packed_s ? packed_s.get() : ds.data();
    const auto for_centers = [&](const auto& evaluate) {
        std::vector<std::exception_ptr> errors(atoms);
#pragma omp parallel if (atoms > 1)
        {
            std::vector<double> scratch;
#pragma omp for schedule(static)
            for (int i = 0; i < atoms; ++i)
            {
                try
                {
                    const auto n = offsets[i + 1] - offsets[i];
                    evaluate(i, std::span(h + offsets[i], n), std::span(s + offsets[i], n), scratch);
                }
                catch (...)
                {
                    errors[i] = std::current_exception();
                }
            }
        }
        for (const auto& error : errors)
        {
            if (error)
                std::rethrow_exception(error);
        }
    };
    if (term_ == GapwTerm::pbe_xc)
    {
        std::vector<GapwXcCenter> snapshots(atoms);
        for_centers([&](int i, auto hard_density, auto soft_density, auto& scratch) {
            const auto& xc = basis[i]->xc();
            auto& center = snapshots[i];
            center.v_h.resize(hard_density.size());
            center.v_s.resize(soft_density.size());
            center.e_h = xc.evaluate(hard_density, center.v_h, scratch);
            center.e_s = xc.evaluate(soft_density, center.v_s, scratch);
        });
        double correction = 0;
        const auto finite = [](double x) { return std::isfinite(x); };
        for (const auto& center : snapshots)
        {
            correction += center.e_h - center.e_s;
            if (!finite(correction) || !std::ranges::all_of(center.v_h, finite) ||
                !std::ranges::all_of(center.v_s, finite))
                throw std::overflow_error("GapwAugmentation: nonfinite PBE result, check projected densities");
        }
        xc_centers_ = std::move(snapshots);
        return correction;
    }
    std::vector<GapwCenter> results(atoms);
    for_centers([&](int i, auto hard_density, auto soft_density, auto& scratch) {
        results[i] = basis[i]->hartree(hard_density, soft_density, scratch);
    });
    double energy = 0;
    for (const auto& c : results)
    {
        energy += (c.e_h - c.e_s) + (c.e_z - c.e_0);
        if (!std::isfinite(energy) || !std::isfinite(c.monopole) || !std::isfinite(c.hard) || !std::isfinite(c.soft))
            throw std::overflow_error("GapwAugmentation: nonfinite result, check density normalization and exponents");
    }
    centers_ = std::move(results);
    return energy;
}

double GapwAugmentation::calc_energy(Frame& frame)
{
    const auto target =
        units::has_frame_units(frame)
            ? units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame))
            : units::PhysicalUnits::from_style("electronic");
    constexpr auto hartree = units::PhysicalUnits::from_style(units::Style::electron).energy();
    const units::Conversion to_frame(hartree, target.energy());
    auto& output = frame.meta.get(kEnergy);
    const auto energy = calc_energy(std::as_const(frame));
    output = to_frame(energy);
    return energy;
}
} // namespace ATV::cpu::gpw
