/// @file cpu/potentials/rebo.cpp
/// @brief Brenner et al., JPCM 14, 783 (2002), second-generation C/H bond order.
#include "atomiverse/cpu/potentials/rebo.h"

#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "rebo_splines.h"

namespace ATV::cpu
{
namespace
{
using namespace internal::rebo;
using Counts = std::array<double, 2>;

// REBO2 (2018-07-03), indexed by number of H atoms on the bond.
struct Radial
{
    double inner, outer, q, alpha, a, b[3], beta[3];
};
constexpr Radial radial[] = {{1.7,
                              2,
                              .3134602960833,
                              4.7465390606595,
                              10953.544162170,
                              {12388.79197798, 17.56740646509, 30.71493208065},
                              {4.7204523127, 1.4332132499, 1.3826912506}},
                             {1.3, 1.8, .340775728, 4.10254983, 149.94098723, {32.3551866587}, {1.434458059249837}},
                             {1.1, 1.7, .370471487045, 3.536298648, 32.817355747, {29.632593}, {1.71589217}}};

struct Leg
{
    int atom{};
    bool hydrogen{};
    Vec3 unit;
    double length{};
    Switch weight{};
};

// Cache the common short row. An arbitrary number of additional neighbours
// can be replayed from the same CSR, without allocating during a force pass.
struct Environment
{
    struct Entry
    {
        Leg leg;
        Switch conjugation{};
        double cosine{}, radial_gradient{}, angular_gradient{};
    };
    Entry tile[8];
    int size, cursor;
    double n, conjugated, order, axial;
    Counts partial;
};

class Geometry
{
  public:
    Geometry(const Frame& f, const PairList& list, std::span<const Counts> counts)
        : list_(list), x_(f.span(kAtom_x).data()), y_(f.span(kAtom_y).data()), z_(f.span(kAtom_z).data()),
          species_(f.span(kAtom_atomic_number).data()), counts_(counts)
    {
    }

    bool next(int i, int& cursor, Leg& leg) const
    {
        while (cursor < list_.numneigh[i])
        {
            const int j = list_.neighbors[list_.firstneigh[i] + cursor++];
            const bool h = species_[j] == 1;
            const auto& p = radial[static_cast<int>(species_[i] == 1) + static_cast<int>(h)];
            const Vec3 d{x_[j] - x_[i], y_[j] - y_[i], z_[j] - z_[i]};
            const double sq = d.norm_squared();
            if (sq >= p.outer * p.outer)
                continue;
            const double r = std::sqrt(sq);
            leg = {j, h, d * (r > 0 ? 1 / r : 0), r, taper(r, p.inner, p.outer)};
            return true;
        }
        return false;
    }

    [[nodiscard]] Counts count(int i) const
    {
        Counts result{};
        int cursor = 0;
        Leg leg;
        while (next(i, cursor, leg))
        {
            if (!(leg.length > 0))
                throw std::invalid_argument("REBO requires distinct atom positions");
            result[static_cast<std::size_t>(leg.hydrogen)] += leg.weight.value;
        }
        return result;
    }

    // Migration and border exchange may add rows after build. Recompute
    // overflow rows directly, without resizing the resident count buffer.
    [[nodiscard]] Counts coordination(int i) const
    {
        return i < static_cast<int>(counts_.size()) ? counts_[i] : count(i);
    }

    static bool owns(TagInt a, TagInt b, const Vec3& u)
    {
        if (a != b)
            return (a > b) == (((a ^ b) & 1) != 0);
        return std::tuple{u.z(), u.y(), u.x()} > std::tuple{0., 0., 0.};
    }

    // Return one neighbour's contributions to the angular sum and d/dN.
    std::pair<double, double> contribution(int i, const Leg& bond, double n, Environment::Entry& e) const
    {
        const auto& k = e.leg;
        e.cosine = std::clamp(bond.unit.dot(k.unit), -1., 1.);
        const bool hydrogen = species_[i] == 1;
        const auto g = angular(hydrogen, e.cosine, n);
        constexpr double rho[] = {1.09, .7415887};
        const double factor = hydrogen ? std::exp(4 * ((rho[static_cast<std::size_t>(k.hydrogen)] - k.length) -
                                                       (rho[static_cast<std::size_t>(bond.hydrogen)] - bond.length)))
                                       : 1;
        const double w = k.weight.value * factor;
        e.radial_gradient = g.value * (factor * k.weight.slope - (hydrogen ? 4 * w : 0));
        e.angular_gradient = w * g.dx;
        e.conjugation = {0, 0};
        if (!k.hydrogen)
        {
            const auto nk = coordination(k.atom);
            e.conjugation = taper(nk[0] + nk[1] - k.weight.value, 2, 3);
        }
        return {w * g.value, w * g.dy};
    }

    void prepare(int i, const Leg& bond, Environment& env) const
    {
        auto other = coordination(i);
        other[static_cast<std::size_t>(bond.hydrogen)] -= bond.weight.value;
        env.n = other[0] + other[1];
        const auto p = species_[i] == 1 ? Fit{} : correction(bond.hydrogen, other[0], other[1]);
        double denominator = 1 + p.value;
        double dn = 0;
        env.conjugated = 0;
        env.axial = 0;
        env.size = env.cursor = 0;
        int cursor = 0;
        Environment::Entry overflow;
        while (true)
        {
            const bool cache = env.size < static_cast<int>(std::size(env.tile));
            auto& e = cache ? env.tile[env.size] : overflow;
            if (!next(i, cursor, e.leg))
                break;
            if (e.leg.atom == bond.atom)
                continue;
            const auto [value, partial] = contribution(i, bond, env.n, e);
            denominator += value;
            if (species_[i] == 1)
                env.axial += 4 * value;
            dn += partial;
            env.conjugated += e.leg.weight.value * e.conjugation.value;
            if (cache)
            {
                ++env.size;
                env.cursor = cursor;
            }
        }
        if (env.size < static_cast<int>(std::size(env.tile)))
            env.cursor = cursor;
        env.partial = {dn + p.dx, dn + p.dy};
        env.order = 1 / std::sqrt(denominator);
    }

    template <class Body>
    void visit(int i, const Leg& bond, const Environment& env, Body&& body) const
    {
        for (int k = 0; k < env.size; ++k)
            body(env.tile[k]);
        int cursor = env.cursor;
        Environment::Entry tail;
        while (next(i, cursor, tail.leg))
        {
            if (tail.leg.atom == bond.atom)
                continue;
            contribution(i, bond, env.n, tail);
            body(tail);
        }
    }

  private:
    const PairList& list_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
    const int* species_;
    std::span<const Counts> counts_;
};

struct Plane
{
    Vec3 normal;
    double inverse_sine{}, weight{}, radial_slope{}, angular_slope{};
};

// Normal to the plane of the central bond and one outer leg. Near a
// straight bend the complementary cubic switch turns the plane off.
bool plane(const Leg& bond, const Environment::Entry& e, Plane& result)
{
    const auto& leg = e.leg;
    const auto w = leg.hydrogen ? taper(leg.length, 1.3, 1.6) : leg.weight;
    const auto cross = bond.unit.cross(leg.unit);
    const double sine = cross.norm();
    if (w.value == 0 || sine <= tolerance)
        return false;
    const double t = std::clamp((1 + e.cosine) * 200, 0., 1.);
    const double s = t * t * (3 - 2 * t);
    result = {cross * (1 / sine), 1 / sine, w.value * s, w.slope * s, w.value * 1200 * t * (1 - t)};
    return true;
}

class BondPass
{
  public:
    BondPass(const Geometry& geometry, md::ForceRows rows, md::Voigt6& virial, bool forces, bool stress)
        : geometry_(geometry), rows_(rows), virial_(virial), forces_(forces), stress_(stress)
    {
    }

    double energy(int i, bool hydrogen, const Leg& a)
    {
        const int j = a.atom;
        const Leg b{i, hydrogen, a.unit * (-1), a.length, a.weight};
        const int kind = static_cast<int>(hydrogen) + static_cast<int>(a.hydrogen);
        const auto& p = radial[kind];
        const double rep = p.a * std::exp(-p.alpha * a.length);
        const double vr = rep * (1 + p.q / a.length);
        double va = 0;
        double dva = 0;
        for (int m = 0; m < (kind == 0 ? 3 : 1); ++m)
        {
            const double term = p.b[m] * std::exp(-p.beta[m] * a.length);
            va -= term;
            dva += p.beta[m] * term;
        }

        geometry_.prepare(i, a, left_);
        geometry_.prepare(j, b, right_);
        const double q = 1 + left_.conjugated * left_.conjugated + right_.conjugated * right_.conjugated;
        const auto pi = spline(static_cast<Surface>(kind), left_.n, right_.n, q);
        const auto t = kind == 0 ? spline(Surface::Dihedral, left_.n, right_.n, q) : Fit{};
        const double attractive = va * a.weight.value;
        const double d = std::abs(t.value) > tolerance ? dihedrals(a, b, attractive * t.value) : 0;
        const double order = .5 * (left_.order + right_.order) + pi.value + t.value * d;
        const double total = vr + order * va;
        if (forces_ || stress_)
        {
            // Keep the common exponential outside the radial derivative.
            // At the C-H minimum the two radial forces cancel to nine digits.
            const double dvr = rep * (-p.alpha - p.q / (a.length * a.length) - p.q * p.alpha / a.length);
            const double dq = attractive * (pi.dq + d * t.dq);
            const auto first = gradient(i, a, left_, attractive, attractive * (pi.dx + d * t.dx), dq);
            const auto second = gradient(j, b, right_, attractive, attractive * (pi.dy + d * t.dy), dq);
            scatter(i, a, first - second + a.unit * (a.weight.slope * total + a.weight.value * (dvr + order * dva)));
        }
        return a.weight.value * total;
    }

  private:
    // Each independent displacement d = x_j - x_i contributes -dE/dd
    // to j. Contract with that same shifted edge before reversing ghosts.
    void scatter(int i, const Leg& leg, const Vec3& grad)
    {
        if (forces_)
        {
            rows_.fx[i] += grad.x();
            rows_.fy[i] += grad.y();
            rows_.fz[i] += grad.z();
            rows_.fx[leg.atom] -= grad.x();
            rows_.fy[leg.atom] -= grad.y();
            rows_.fz[leg.atom] -= grad.z();
        }
        if (stress_)
        {
            const auto d = leg.unit * leg.length;
            virial_.add_pair(d.x(), d.y(), d.z(), -grad.x(), -grad.y(), -grad.z());
        }
    }

    Vec3 gradient(int i, const Leg& bond, const Environment& env, double va, double dn, double dq)
    {
        const double scale = -.25 * va * env.order * env.order * env.order;
        const double dc = 2 * dq * env.conjugated;
        Vec3 central = bond.unit * (scale * env.axial);
        geometry_.visit(i, bond, env, [&](const Environment::Entry& e) {
            const auto& k = e.leg;
            const double dw = dn + scale * env.partial[static_cast<std::size_t>(k.hydrogen)] + dc * e.conjugation.value;
            const double dr = scale * e.radial_gradient + dw * k.weight.slope;
            const double angular_scale = scale * e.angular_gradient;
            const auto outer = k.unit * dr + (bond.unit - k.unit * e.cosine) * (angular_scale / k.length);
            scatter(i, k, outer);
            central = central + (k.unit - bond.unit * e.cosine) * (angular_scale / bond.length);
            const double chain = dc * k.weight.value * e.conjugation.slope;
            if (chain != 0 && std::abs(e.conjugation.slope) > tolerance)
            {
                int cursor = 0;
                Leg other;
                while (geometry_.next(k.atom, cursor, other))
                {
                    if (other.atom != i && other.weight.slope != 0)
                        scatter(k.atom, other, other.unit * (chain * other.weight.slope));
                }
            }
        });
        return central;
    }

    // Differentiate both projected plane normals and both bend tapers.
    Vec3 plane_gradient(int i, const Leg& bond, const Environment::Entry& e, const Plane& side, const Plane& opposite,
                        double cosine, double scale)
    {
        const auto& k = e.leg;
        const auto normal_grad = (opposite.normal - side.normal * cosine) *
                                 (-2 * scale * cosine * side.weight * opposite.weight * side.inverse_sine);
        const double weight_grad = scale * (1 - cosine * cosine) * opposite.weight;
        const double bend = weight_grad * side.angular_slope;
        scatter(i, k,
                k.unit * (weight_grad * side.radial_slope) +
                    (normal_grad.cross(bond.unit) + (bond.unit - k.unit * e.cosine) * bend) * (1 / k.length));
        return (k.unit.cross(normal_grad) + (k.unit - bond.unit * e.cosine) * bend) * (1 / bond.length);
    }

    double dihedrals(const Leg& a, const Leg& b, double scale)
    {
        double sum = 0;
        Vec3 central = Vec3::zeros();
        geometry_.visit(b.atom, a, left_, [&](const Environment::Entry& k) {
            Plane first;
            if (!plane(a, k, first))
                return;
            geometry_.visit(a.atom, b, right_, [&](const Environment::Entry& l) {
                Plane second;
                if (k.leg.atom == l.leg.atom || !plane(b, l, second))
                    return;
                const double cosine = first.normal.dot(second.normal);
                sum += (1 - cosine * cosine) * first.weight * second.weight;
                if (forces_ || stress_)
                {
                    central = central + plane_gradient(b.atom, a, k, first, second, cosine, scale) -
                              plane_gradient(a.atom, b, l, second, first, cosine, scale);
                }
            });
        });
        scatter(b.atom, a, central);
        return sum;
    }

    const Geometry& geometry_;
    md::ForceRows rows_;
    md::Voigt6& virial_;
    bool forces_, stress_;
    Environment left_{}, right_{};
};
} // namespace

void REBO::build(const BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
        throw std::invalid_argument("REBO requires metal units");
    coordination_.resize(ctx.frame.capacity());
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
}

void REBO::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto* list = ctx.runtime.md.full_pair_list;
    if (!list || list->cutoff < neighbor_cutoff() || list->n_rows < frame.n_total())
        throw std::runtime_error("REBO requires a full neighbor list with ghost rows and cutoff >= 2 angstrom");
    if (!frame.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("REBO requires atomic_number on every atom");
    const auto* species = std::as_const(frame).span(kAtom_atomic_number).data();
    const auto* tags = std::as_const(frame).span(kAtom_tag).data();
    for (int i = 0; i < frame.n_total(); ++i)
    {
        if (species[i] != 1 && species[i] != 6)
            throw std::invalid_argument("REBO requires atomic_number 1 or 6");
    }
    const Geometry geometry(frame, *list, coordination_);
    for (int i = 0; i < frame.n_total(); ++i)
    {
        const auto counts = geometry.count(i);
        if (i < static_cast<int>(coordination_.size()))
            coordination_[i] = counts;
    }
    md::ForcePass pass(ctx);
    pass.for_each_chunk(list->inum, [&](int chunk, int begin, int end, md::ForceRows rows) {
        double energy = 0;
        md::Voigt6 virial;
        BondPass bonds(geometry, rows, virial, ctx.forces_requested, ctx.stress_requested);
        for (int index = begin; index < end; ++index)
        {
            const int i = list->ilist[index];
            Leg leg;
            int cursor = 0;
            while (geometry.next(i, cursor, leg))
            {
                if (leg.weight.value > internal::rebo::tolerance && Geometry::owns(tags[i], tags[leg.atom], leg.unit))
                    energy += bonds.energy(i, species[i] == 1, leg);
            }
        }
        pass.store(chunk, energy, virial);
    });
    frame.meta.get(kEnergy) += pass.energy();
    frame.meta.get(kEnergyPair) += pass.energy();
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}
} // namespace ATV::cpu
