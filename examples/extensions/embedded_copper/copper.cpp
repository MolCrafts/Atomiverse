/// @file examples/extensions/embedded_copper/copper.cpp
/// @brief Advance a nonperiodic copper cluster and its thermoplastic support to an absolute macro step.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/internal/embedded_step.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;
using namespace ATV::cpu;
using namespace ATV::cpu::multiscale::internal;

namespace
{
constexpr int upper = 243, lower = 203;
constexpr double a = 3.61, mass = 63.546;
constexpr auto thermal = fem::Conduction::kUnknowns[0];

template <typename T>
T count(std::string_view text)
{
    T result{};
    const auto end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data(), end, result);
    if (last != end || error != std::errc{} || result < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return result;
}

double scalar()
{
    static_assert(std::endian::native == std::endian::little && sizeof(double) == 8);
    double value{};
    if (!std::cin.read(reinterpret_cast<char*>(&value), sizeof(value)) || !std::isfinite(value))
        throw std::invalid_argument("expected a finite snapshot value");
    return value;
}

int index(int maximum)
{
    const double value = scalar();
    if (value < 0 || value > maximum || value != std::floor(value))
        throw std::invalid_argument("invalid site tag or thermal selection");
    return static_cast<int>(value);
}

Vec3 vector3() { return {scalar(), scalar(), scalar()}; }

// Use the embedded solid's x-fastest indexing, with a fixed bottom plane.
// At FCC number density 4/a^3 a 2a by 2a by a brick contributes two atom masses per corner.
std::array<double, 18> support(Frame& frame)
{
    fem::add_brick_mesh(frame, fem::LinearHexahedron{}, {2, 2, 2}, {0, 0, -2 * a}, {4 * a, 4 * a, 0});
    auto& nodes = frame.block("nodes");
    const auto insert = [&](const auto& key) { nodes.insert(key.key, {.dtype = key.dtype}); };
    const auto unknown = [&](const auto& field) {
        insert(field.value);
        insert(field.load);
        insert(field.held);
    };
    unknown(thermal);
    std::fill_n(frame.span(thermal.value).data(), 27, 300.);
    for (int d = 0; d < 3; ++d)
    {
        const auto field = fem::Elasticity::kUnknowns[d];
        unknown(field);
        insert(kNodeVelocity[d]);
        std::fill_n(frame.span(field.held).data(), 9, 1);
        const auto coordinate = frame.span(fem::kNodePosition[d]);
        for (int i = 0; i < 27; ++i)
            coordinate[i] = a * (d == 0 ? 2 * (i % 3) : d == 1 ? 2 * (i / 3 % 3) : i / 9 - 2);
    }
    constexpr std::array offset{0, 1, 4, 3, 9, 10, 13, 12};
    const double corner = 2 * mass * units::UnitSystem::electronic().kinetic_energy.scale();
    std::array<double, 18> masses{};
    auto cells = frame.span(fem::kElementNodes);
    for (int e = 0; e < 8; ++e)
        for (int i = 0; i < 8; ++i)
        {
            const int node = e % 2 + 3 * (e / 2 % 2) + 9 * (e / 4) + offset[i];
            cells(e, i) = node;
            if (node >= 9)
                masses[node - 9] += corner;
        }
    return masses;
}

EmbeddedStep::Checkpoint project()
{
    const double dt = scalar();
    if (dt != .25 && dt != .5)
        throw std::invalid_argument("expected dt of 0.25 or 0.5 fs");
    Frame frame(upper);
    units::annotate(frame, "electronic");
    const auto masses = support(frame);
    frame.block("atoms").insert("thermal", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    std::array<EmbeddedSite, lower> sites;
    for (auto& site : sites)
        site = {index(upper + lower), vector3(), vector3(), vector3()};
    constexpr std::array xyz{kAtom_x, kAtom_y, kAtom_z};
    constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
    for (int i = 0; i < upper; ++i)
    {
        frame.span(kAtom_tag)[i] = index(upper + lower);
        frame.span(kAtomThermal)[i] = index(1);
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_atomic_number)[i] = 29;
        frame.span(kAtom_mass)[i] = mass;
        for (const auto& key : xyz)
            frame.span(key)[i] = scalar();
        for (const auto& key : velocity)
            frame.span(key)[i] = scalar();
    }
    constexpr int bonds = (upper + lower) * (upper + lower - 1) / 2;
    const double kb = units::UnitSystem::electronic().boltzmann_constant();
    EmbeddedStep step(frame, sites, masses, "sutton-chen", 6.5, .65, bonds, .81, .34, .00162, .0405,
                      12 * kb / (a * a * a), .00025, .00096, dt);
    return step.checkpoint(frame);
}

EmbeddedStep::Checkpoint resume(int argc, char** argv)
{
    const auto zero = project();
    if (argc == 2)
    {
        if (std::cin.peek() != EOF || std::cin.bad())
            throw std::invalid_argument("unexpected snapshot tail");
        return zero;
    }

    // A fixed upper bound for this mesh. The decoder checks the exact layout against the origin.
    EmbeddedStep::Checkpoint::Record saved;
    saved.checksum = count<std::uint64_t>(argv[3]);
    saved.bytes.resize(128 * 1024);
    std::cin.read(reinterpret_cast<char*>(saved.bytes.data()), static_cast<std::streamsize>(saved.bytes.size()));
    if (!std::cin.eof() || std::cin.bad())
        throw std::invalid_argument("oversized or unreadable checkpoint");
    saved.bytes.resize(static_cast<std::size_t>(std::cin.gcount()));
    const auto recovered = zero.restore(saved);
    if (recovered.frame().meta.get(kStep) != count<BigInt>(argv[2]))
        throw std::invalid_argument("checkpoint at a different macro step");
    return recovered;
}
} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 2 && argc != 4)
        throw std::invalid_argument("usage: embedded-copper TARGET [PREVIOUS CHECKSUM]");
    const auto target = count<BigInt>(argv[1]);
    const auto saved = resume(argc, argv);
    auto frame = saved.frame();
    EmbeddedStep step(frame, saved);
    if (target < step.accepted().values.step)
        throw std::invalid_argument("cannot move the checkpoint backwards");
    while (step.accepted().values.step < target)
        step.commit(frame, step.trial(frame));

    const auto& state = step.accepted();
    const auto record = step.checkpoint(frame).record();
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << state.values.step << ' '
              << record.checksum << ' ' << record.bytes.size() << ' ' << state.heat << ' ' << state.dissipation << ' '
              << state.values.temperatures.back() << '\n';
    std::cout.write(reinterpret_cast<const char*>(record.bytes.data()),
                    static_cast<std::streamsize>(record.bytes.size()));
    if (!std::cout.flush())
        throw std::runtime_error("cannot write the accepted endpoint");
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
