/// @file benchmarks/perf/components/host.h
/// @brief Runs any component inside a stock driver and times it there.
///
/// The component says what it is: its base class and capability queries decide
/// the driver, the slot and the checks, so a row of catalog.h only names it.
///
/// | Component | Driver | Around it | Checks |
/// | --- | --- | --- | --- |
/// | force or energy term | MD | its neighbor list, velocity Verlet | energy and forces equal the CPU twin (CUDA); forces are -dE/dR (CPU) |
/// | integrator | MD | Lennard-Jones liquid | the state stays finite |
/// | optimizer | Minimize | Lennard-Jones crystal, restarted per sample | the energy goes down |
/// | anything else with default bindings (thermostat, barostat, observer, ...) | MD | Lennard-Jones liquid, velocity Verlet | the state stays finite |
///
/// A backend enters as a class of type names (cpu.h, cuda.cuh); this file knows
/// none.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <functional>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../core/timer.h"
#include "cpu.h"

namespace atv_perf::component
{
using namespace ATV;

inline constexpr double kSkin = 0.3;

/// @brief A system a component runs on.
struct Workload
{
    cpu::Frame (*make)(int side) = nullptr; ///< builds the Frame
    int side = 0;                           ///< default --size
    BigInt steps = 0;                       ///< default --steps
    double dt = 0;                          ///< time step of the MD around it, reduced units
    /// Whether the forces are the gradient of the energy. Not so for friction and
    /// noise, nor where force and energy are cut off differently.
    bool gradient = true;
    double skin = kSkin; ///< Neighbor skin for pair components in reduced length units.
};

/// @brief The values of the local atoms in a column.
template <class Key>
auto values(const cpu::Frame& frame, const Key& key)
{
    return std::span(frame.span(key).data(), static_cast<std::size_t>(frame.nlocal()));
}
template <class Key>
auto values(cpu::Frame& frame, const Key& key)
{
    return std::span(frame.span(key).data(), static_cast<std::size_t>(frame.nlocal()));
}

/// @brief Reduced units, density 0.8, unit masses, charges of 0.75: dimers
///        along x with a bond each, on a slightly distorted lattice at rest.
inline cpu::Frame lattice(int side)
{
    if (side < 8 || side % 2 != 0 || side > 1290)
        throw UsageError("the lattice needs an even --size in [8, 1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1.0 / 0.8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    std::mt19937_64 rng(1985); // NOLINT(bugprone-random-generator-seed): one fixed geometry
    std::uniform_real_distribution<double> shift(-0.02, 0.02);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = 0.75;
        frame.span(kAtom_x)[i] = 0.25 + (i % side) * spacing + shift(rng);
        frame.span(kAtom_y)[i] = 0.25 + (i / side % side) * spacing + shift(rng);
        frame.span(kAtom_z)[i] = 0.25 + layer * spacing + shift(rng);
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] = frame.span(kAtom_vz)[i] = 0;
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        frame.add_bond(i, i + 1, 0);
    return frame;
}

/// @brief The same lattice without bonds and charges.
inline cpu::Frame crystal(int side)
{
    const cpu::Frame bonded = lattice(side);
    cpu::Frame frame(bonded.nlocal());
    frame.box = bonded.box;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_mass})
        std::ranges::copy(values(bonded, key), values(frame, key).begin());
    std::ranges::copy(values(bonded, kAtom_tag), values(frame, kAtom_tag).begin());
    std::ranges::fill(values(frame, kAtom_type), 0);
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
        std::ranges::fill(values(frame, key), 0.0);
    return frame;
}

/// @brief The lattice with opposite charges in each dimer.
inline cpu::Frame ionic(int side)
{
    cpu::Frame frame = lattice(side);
    const auto charge = values(frame, kAtom_charge);
    for (std::size_t i = 1; i < charge.size(); i += 2)
        charge[i] = -charge[i];
    return frame;
}

/// @brief Visit each ordered four-site path through a cube of the lattice.
template <class Visit>
void for_each_chain(int side, Visit visit)
{
    // Corners of the cube, as offsets along x, y and z.
    constexpr int paths[2][4][3] = {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}},
                                    {{0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 1}}};
    for (int z = 0; z < side; z += 2)
    {
        for (int y = 0; y < side; y += 2)
        {
            for (int x = 0; x < side; x += 2)
            {
                for (const auto& path : paths)
                {
                    std::array<int, 4> atom{};
                    std::ranges::transform(path, atom.begin(), [&](const auto& p) {
                        return x + p[0] + side * (y + p[1] + side * (z + p[2]));
                    });
                    visit(atom);
                }
            }
        }
    }
}

/// @brief The lattice as chains of four atoms with two angles and a dihedral,
///        all near 90 degrees: every cube of eight atoms holds two chains.
inline cpu::Frame chains(int side)
{
    cpu::Frame frame = crystal(side);
    frame.rebuild_tag_index(0, frame.nlocal());
    for_each_chain(side, [&](const auto& atom) {
        for (std::size_t k = 0; k + 1 < 4; ++k)
            frame.add_bond(atom[k], atom[k + 1], 0);
        for (std::size_t k = 0; k + 2 < 4; ++k)
            frame.add_angle(atom[k], atom[k + 1], atom[k + 2], 0);
        frame.add_dihedral(atom[0], atom[1], atom[2], atom[3], 0);
    });
    return frame;
}

/// @brief The crystal with thermal velocities (T = 1, no net momentum); it
///        melts within the warm-up.
inline cpu::Frame liquid(int side)
{
    cpu::Frame frame = crystal(side);
    std::mt19937_64 rng(37291); // NOLINT(bugprone-random-generator-seed): one fixed start
    std::normal_distribution<double> thermal(0.0, 1.0);
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        const auto v = values(frame, key);
        std::ranges::generate(v, [&] { return thermal(rng); });
        const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        for (auto& x : v)
            x -= mean;
    }
    return frame;
}

/// @brief The liquid with atom type 1, for a term that counts types from 1.
inline cpu::Frame typed_liquid(int side)
{
    cpu::Frame frame = liquid(side);
    std::ranges::fill(values(frame, kAtom_type), 1);
    return frame;
}

/// @brief The liquid in a box that is open along x, for a wall there.
inline cpu::Frame open_liquid(int side)
{
    cpu::Frame frame = liquid(side);
    frame.box = cpu::Box(frame.box.cell(), {false, true, true});
    return frame;
}

/// Bonded and pair terms at rest; the step is short enough that the geometry,
/// and with it the work per step, stays what it was.
inline constexpr Workload kLattice{lattice, 32, 100, 1e-5};
inline constexpr Workload kNoGradientLattice{lattice, 32, 100, 1e-5, false};
inline constexpr Workload kIonic{ionic, 32, 10, 1e-5};
inline constexpr Workload kNoGradientIonic{ionic, 32, 10, 1e-5, false};
inline constexpr Workload kChains{chains, 32, 100, 1e-5};
inline constexpr Workload kNoGradientChains{chains, 32, 100, 1e-5, false};
inline constexpr Workload kLiquid{liquid, 32, 100, 0.002};
inline constexpr Workload kTypedLiquid{typed_liquid, 32, 100, 0.002};
inline constexpr Workload kOpenLiquid{open_liquid, 32, 100, 0.002};
inline constexpr Workload kCrystal{crystal, 32, 20, 0.002};

inline constexpr double kLjCutoff = 2.5;

/// Inverse splitting length of the long-range terms; the real-space half that
/// mount() puts beside one is negligible at its cutoff.
inline constexpr double kSplitting = 0.9;
inline constexpr double kCoulombCutoff = 3.5;

/// @brief Whether a component is the force field of its run (a thermostat or a
///        bias also gives forces, but acts beside one).
template <class B, class C>
inline constexpr bool is_force_term = std::derived_from<C, typename B::Potential>;

/// @brief The cutoff of a term over atom pairs.
template <class B>
double reach(const typename B::NeighborConsumer& pairs)
{
    return static_cast<double>(pairs.neighbor_cutoff());
}

/// @brief Put @p part where it belongs in an MD run.
template <class B, class C>
void mount(typename B::MD& md, C& part, double dt, double skin = kSkin)
{
    md.set_units("lj");
    constexpr bool force = is_force_term<B, C>;
    if constexpr (force)
    {
        if constexpr (std::derived_from<C, typename B::NeighborConsumer>)
        {
            md.set_neighbor(typename B::NeighborList{reach<B>(part), skin});
        }
        else if constexpr (B::kBackend == Backend::cpu)
        {
            // Use the same skin test as bulk MD. Without a list every step
            // rebuilds the halo and invalidates the resolved bond rows.
            if (part.profile_category() == ProfileCategory::bond)
                md.set_neighbor(typename B::NeighborList{kLjCutoff, kSkin});
        }
        if constexpr (requires { typename B::KSpace; })
        {
            if constexpr (std::derived_from<C, typename B::KSpace>)
            {
                md.set_neighbor(typename B::NeighborList{kCoulombCutoff, kSkin});
                md.set_evaluator(typename B::CoulLong{kSplitting, kCoulombCutoff});
            }
        }
        md.set_evaluator_ref(part);
    }
    else
    {
        md.set_neighbor(typename B::NeighborList{kLjCutoff, kSkin});
        md.set_evaluator(typename B::PairLJCut{1.0, 1.0, kLjCutoff});
    }
    if constexpr (std::derived_from<C, typename B::Integrator>)
    {
        md.set_integrator_ref(part);
    }
    else
    {
        md.set_integrator(typename B::VelocityVerlet{dt});
    }
    if constexpr (!force && !std::derived_from<C, typename B::Integrator>)
        md.set_observer_ref(part); // the generic setter: binds the component where it asks to be
    md.build();
}

/// @brief Energy and forces of @p part alone on @p frame.
template <class B, class C>
void evaluate(C& part, cpu::Frame& frame, double dt)
{
    typename B::MD md;
    mount<B>(md, part, dt);
    md.run(frame, 0);
}

/// @brief The forces, x then y then z, by atom tag: a run may sort its atoms.
inline std::vector<double> forces_by_tag(const cpu::Frame& frame)
{
    const auto n = static_cast<std::size_t>(frame.nlocal());
    const auto tag = values(frame, kAtom_tag);
    std::vector<double> forces(3 * n);
    std::size_t start = 0;
    for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto f = values(frame, key);
        for (std::size_t i = 0; i < n; ++i)
            forces[start + static_cast<std::size_t>(tag[i])] = f[i];
        start += n;
    }
    return forces;
}

inline double largest(const std::vector<double>& numbers)
{
    return std::accumulate(numbers.begin(), numbers.end(), 0.0,
                           [](double top, double x) { return std::max(top, std::abs(x)); });
}

/// CUDA against the CPU: the same expression, built for both.
template <class B, class Make, class MakeTwin>
void check_twin(Session& s, const Workload& w, int side, Make& make, MakeTwin& make_twin)
{
    cpu::Frame frame = w.make(side);
    cpu::Frame reference = w.make(side);
    auto part = make();
    evaluate<B>(part, frame, w.dt);
    auto twin = make_twin();
    evaluate<Cpu>(twin, reference, w.dt);
    const double energy = reference.meta.get(kEnergy);
    s.check_cpu_twin("energy", frame.meta.get(kEnergy), energy, 1e-12 * frame.nlocal(), B::energy_rtol(), "eps",
                     "the same component on the CPU; differs by summation order and by the precision of the build");
    const std::vector<double> expected = forces_by_tag(reference);
    std::vector<double> difference = forces_by_tag(frame);
    std::ranges::transform(difference, expected, difference.begin(), std::minus{});
    s.check_cpu_twin("forces", largest(difference), 0.0, std::max(1e-12, B::force_rtol() * largest(expected)), 0.0,
                     "eps/sigma", "the largest difference of a force component from the CPU");
}

/// @brief A direction in which no pair of atoms crosses @p cutoff within
///        @p shift: the energy of a truncated term may jump there.
inline std::vector<double> smooth_direction(const cpu::Frame& frame, double cutoff, double shift)
{
    const auto n = static_cast<std::size_t>(frame.nlocal());
    std::mt19937_64 rng(7); // NOLINT(bugprone-random-generator-seed): one fixed direction
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> direction(3 * n);
    for (double& d : direction)
        d = u(rng);
    const auto x = values(frame, kAtom_x);
    const auto y = values(frame, kAtom_y);
    const auto z = values(frame, kAtom_z);
    const double margin = 2 * std::numbers::sqrt3 * shift;
    const auto image = [length = frame.box.lengths()[0]](double d) { return d - length * std::round(d / length); };
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            const double r = std::hypot(image(x[i] - x[j]), image(y[i] - y[j]), image(z[i] - z[j]));
            if (std::abs(r - cutoff) > margin)
                continue;
            for (std::size_t k = 0; k < 3; ++k)
                direction[k * n + i] = direction[k * n + j] = 0;
        }
    }
    return direction;
}

/// The CPU against its own energy: -F.d is the slope of E along d.
template <class B, class Make>
void check_gradient(Session& s, const Workload& w, Make& make)
{
    constexpr double h = 5e-4;
    constexpr int side = 8;
    const cpu::Frame start = w.make(side);
    double cutoff = 0;
    if constexpr (std::derived_from<decltype(make()), typename B::NeighborConsumer>)
        cutoff = reach<B>(make());
    const std::vector<double> direction = smooth_direction(start, cutoff, 2 * h);
    const auto evaluated_at = [&](double shift) {
        cpu::Frame frame = start;
        std::size_t k = 0;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (auto& x : values(frame, key))
                x += shift * direction[k++];
        }
        auto part = make();
        evaluate<B>(part, frame, w.dt);
        return frame;
    };
    const std::vector<double> forces = forces_by_tag(evaluated_at(0));
    const double slope = -std::inner_product(forces.begin(), forces.end(), direction.begin(), 0.0);
    const auto rise = [&](double shift) {
        return evaluated_at(shift).meta.get(kEnergy) - evaluated_at(-shift).meta.get(kEnergy);
    };
    const double difference = (8 * rise(h) - rise(2 * h)) / (12 * h);
    const double scale = largest(forces) * std::sqrt(static_cast<double>(forces.size()));
    s.check_invariant("force_is_gradient", difference - slope, 1e-4 * scale, "eps/sigma",
                      "fourth-order difference of the energy along a direction in which no pair crosses the cutoff");
}

inline double count_nonfinite(const cpu::Frame& frame)
{
    double bad = 0;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        bad +=
            static_cast<double>(std::ranges::count_if(values(frame, key), [](double x) { return !std::isfinite(x); }));
    }
    return bad;
}

template <class B, class Make>
void measure_optimizer(Session& s, const Workload& w, Make& make)
{
    const cpu::Frame start = w.make(s.size(w.side));
    cpu::Frame frame = start;
    auto part = make();
    typename B::Minimize driver;
    driver.set_units("lj");
    driver.set_neighbor(typename B::NeighborList{kLjCutoff, kSkin});
    driver.set_evaluator(typename B::PairLJCut{1.0, 1.0, kLjCutoff});
    driver.set_optimizer_ref(part);
    driver.add_criterion(typename B::ForceConverged{1e-12});
    driver.build();
    cpu::Frame first = start;
    auto field = typename B::PairLJCut{1.0, 1.0, kLjCutoff};
    evaluate<B>(field, first, w.dt);
    Timer timer(s, driver, part, frame, s.steps(w.steps));
    timer.set_reset([&] { frame = start; });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("energy_rise", std::max(0.0, frame.meta.get(kEnergy) - first.meta.get(kEnergy)), 0.0, "eps",
                      "a sample of the default length ends below its start");
}

template <class B, class Make, class MakeTwin>
void measure_in_md(Session& s, const Workload& w, Make& make, MakeTwin& make_twin)
{
    const int side = s.size(w.side);
    cpu::Frame frame = w.make(side);
    auto part = make(); // outlives the driver that borrows it
    typename B::MD md;
    mount<B>(md, part, w.dt, w.skin);
    if constexpr (is_force_term<B, decltype(make())>)
    {
        if constexpr (B::kBackend == Backend::cuda)
        {
            check_twin<B>(s, w, side, make, make_twin);
        }
        else if (w.gradient)
        {
            check_gradient<B>(s, w, make);
        }
    }
    Timer timer(s, md, part, frame, s.steps(w.steps));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0.0, "count", "every coordinate and velocity is a number");
}

/// @brief Time the component @p make returns.
/// @param make Builds it for backend @p B.
/// @param make_twin Builds the same one for the CPU.
template <class B, class Make, class MakeTwin>
void measure(Session& s, const Workload& w, Make&& make, MakeTwin&& make_twin)
{
    using C = decltype(make());
    static_assert(std::derived_from<C, typename B::Component>, "a catalog row builds a component");
    if constexpr (std::derived_from<C, typename B::Optimizer>)
    {
        measure_optimizer<B>(s, w, make);
    }
    else
    {
        measure_in_md<B>(s, w, make, make_twin);
    }
}

} // namespace atv_perf::component
