/// @file cpu/multiscale/internal/embedded_fields.cpp
#include "atomiverse/cpu/multiscale/internal/embedded_fields.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/multiscale/static_continuum_tie.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
constexpr auto elastic = fem::Elasticity::kUnknowns;
constexpr std::array displacement{elastic[0].value, elastic[1].value, elastic[2].value};
constexpr auto temperature = fem::Conduction::kUnknowns[0].value;

bool same(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

bool same_vectors(std::span<const Vec3> a, std::span<const Vec3> b)
{
    return std::ranges::equal(a, b, [](const Vec3& u, const Vec3& v) {
        return same(u.x(), v.x()) && same(u.y(), v.y()) && same(u.z(), v.z());
    });
}

struct Kinetic
{
    double energy{};
    MetaF64x6 stress{};
};

// Reduce only the explicit atoms, in tag order even when the physical rows have moved.
Kinetic kinetic(double mass, std::span<const Vec3> velocities)
{
    const long double m = mass;
    const long double scale = units::UnitSystem::electronic().kinetic_energy.scale();
    std::array<long double, 6> sums{};
    for (const auto& v : velocities)
    {
        sums[0] += m * v.x() * v.x();
        sums[1] += m * v.y() * v.y();
        sums[2] += m * v.z() * v.z();
        sums[3] += m * v.x() * v.y();
        sums[4] += m * v.x() * v.z();
        sums[5] += m * v.y() * v.z();
    }
    Kinetic result;
    result.energy = static_cast<double>(.5L * scale * (sums[0] + sums[1] + sums[2]));
    for (std::size_t i = 0; i < sums.size(); ++i)
        result.stress[i] = static_cast<double>(scale * sums[i]);
    if (!std::isfinite(result.energy) || !std::ranges::all_of(result.stress, [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("embedded fields require representable atomic kinetic observables");
    return result;
}

template <class T>
const T* scalar(const Frame& frame, const ColKey<T>& key, unsigned flags = 0)
{
    const auto& columns = frame.block(key.block).columns();
    const auto it = columns.find(key.key);
    if (it == columns.end() || it->second.unset() || it->second.cols() != 1 || it->second.wire_id() != key.wire_id ||
        (it->second.flags() & flags) != flags)
        throw std::invalid_argument(std::string("provide the scalar embedded field ") + key.block + "." + key.key);
    return frame.span(key).data();
}

auto vectors(const Frame& frame, const auto& keys, unsigned flags = 0)
{
    return std::array{scalar(frame, keys[0], flags), scalar(frame, keys[1], flags), scalar(frame, keys[2], flags)};
}

Vec3 read(const auto& columns, int row) { return {columns[0][row], columns[1][row], columns[2][row]}; }

void validate(const EmbeddedValues& state, std::size_t atoms, std::size_t nodes, std::size_t fixed)
{
    if (state.positions.size() != atoms || state.velocities.size() != atoms || state.forces.size() != atoms ||
        state.displacement.size() != nodes || state.node_velocity.size() != nodes ||
        state.temperatures.size() != nodes || state.step < 0 || state.step > std::numeric_limits<BigInt>::max() / 4)
        throw std::invalid_argument("supply complete embedded fields and a representable four-step clock");
    for (const auto* field :
         {&state.positions, &state.velocities, &state.forces, &state.displacement, &state.node_velocity})
    {
        for (const auto& v : *field)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!std::isfinite(v[d]))
                    throw std::invalid_argument("supply finite embedded motion and forces");
            }
        }
    }
    for (double t : state.temperatures)
    {
        if (!(t > 0) || !std::isfinite(t))
            throw std::invalid_argument("supply positive finite embedded temperatures");
    }
    for (std::size_t i = 0; i < fixed; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (state.displacement[i][d] != 0 || state.node_velocity[i][d] != 0)
                throw std::invalid_argument("keep clamped nodes at rest in their reference positions");
        }
    }
}

struct Snapshot
{
    EmbeddedValues values;
    ThermalSurface mesh;
    std::vector<TagInt> tags;
    std::vector<int> patch, rows;
    std::size_t held{};
    double mass{};
    int number{}, type{};
};

void check_observables(const Frame& frame)
{
    for (const auto& key : {kEnergy, kEnergyPair, kEnergyBond, kEnergyAngle, kEnergyDihedral, kEnergyImproper,
                            kEnergyChargingWork, kEnergyElectronic, kConserved, kThermostatEnergy})
    {
        if (frame.meta.get(key) != 0)
            throw std::invalid_argument("clear ordinary dynamics energies before using embedded fields");
    }
    const auto check_optional = [&]<class T>(MetaKey<T> key) {
        if (frame.meta.contains(key.key) && frame.meta.get(key) != T{})
            throw std::invalid_argument("clear auxiliary observables before using embedded fields");
    };
    for (const auto& key : kPointEnergies)
        check_optional(key);
    for (const auto& key : {kEnergyElectronKinetic, kEnergyElectronThermostat, kEwaldGroupEnergy, kStoredEnergy,
                            kCapacitanceDiff, kCapacitanceIntegral, kPotentialDrop})
        check_optional(key);
    for (const auto& key : {kEwaldGroupForce, kDipole, kMultipoleOrigin, kScfDipole, kElectrodeCharge})
        check_optional(key);
    check_optional(kQuadrupole);
    check_optional(kScfQuadrupoleRaw);
    // No tie or static solve runs here to refresh nodal forces or reactions.
    for (const auto& keys : {kNodeTieForce, kNodeReaction})
    {
        for (const auto& key : keys)
        {
            if (frame.has(key.block, key.key))
                throw std::invalid_argument("omit tie forces and static reaction columns from the embedded mesh");
        }
    }
    if (frame.meta.get(kStress) != MetaF64x6{})
        throw std::invalid_argument("clear the configurational virial before using embedded fields");
}

Snapshot inspect(const Frame& frame, bool initial)
try
{
    if constexpr (!std::is_same_v<StorageReal, double> || !std::is_same_v<WorkReal, double>)
        throw std::invalid_argument("use double storage and work precision for embedded steps");
    const auto count = frame.meta.get(kNLocal);
    if (units::frame_profile(frame) != "electronic" || frame.box.periodic() != std::array{false, false, false} ||
        count < 4 || count > frame.block("atoms").rows() || frame.meta.get(kNMax) != frame.block("atoms").rows() ||
        frame.meta.get(kNGhost) != 0 || frame.meta.get(kHasBonded) != 0)
        throw std::invalid_argument("supply one nonperiodic electronic Frame with all atoms and no ghosts or bonds");
    check_observables(frame);

    Snapshot out;
    auto& state = out.values;
    state.step = frame.meta.get(kStep);
    out.mesh = thermal_surface(frame);
    // Dynamic mesh keys do not check the wire id in Frame::span.
    const auto mesh_column = [&](const auto& key) {
        const auto& columns = frame.block(key.block).columns();
        const auto it = columns.find(key.key);
        if (it == columns.end() || it->second.wire_id() != key.wire_id)
            throw std::invalid_argument("use the native mesh column schema for embedded steps");
    };
    for (const auto& key : fem::kNodePosition)
        mesh_column(key);
    mesh_column(fem::kElementNodes);
    mesh_column(temperature);
    mesh_column(fem::Conduction::kUnknowns[0].held);
    mesh_column(fem::Conduction::kUnknowns[0].load);
    state.temperatures = out.mesh.temperatures;
    const int nodes = frame.block("nodes").rows();
    const auto u = vectors(frame, displacement);
    const auto w = vectors(frame, kNodeVelocity);
    const std::array loads{scalar(frame, elastic[0].load), scalar(frame, elastic[1].load),
                           scalar(frame, elastic[2].load)};
    const std::array held{scalar(frame, elastic[0].held), scalar(frame, elastic[1].held),
                          scalar(frame, elastic[2].held)};
    state.displacement.reserve(nodes);
    state.node_velocity.reserve(nodes);
    for (int i = 0; i < nodes; ++i)
    {
        const bool fixed = held[0][i] == 1;
        if (fixed && out.held != static_cast<std::size_t>(i))
            throw std::invalid_argument("place the clamped nodes first");
        out.held += static_cast<std::size_t>(fixed);
        for (int d = 0; d < 3; ++d)
        {
            if (held[d][i] != static_cast<int>(fixed) || loads[d][i] != 0)
                throw std::invalid_argument("apply each clamp on all axes and omit external loads");
        }
        state.displacement.push_back(read(u, i));
        state.node_velocity.push_back(read(w, i));
    }

    const auto* tags = scalar(frame, kAtom_tag, kColMigrate);
    const auto* mask = scalar(frame, kAtomThermal, kColMigrate);
    const auto* masses = scalar(frame, kAtom_mass, kColMigrate);
    const auto* numbers = scalar(frame, kAtom_atomic_number, kColMigrate);
    const auto* types = scalar(frame, kAtom_type, kColMigrate);
    constexpr unsigned flags = kColMigrate | kColWriteBack;
    const auto x = vectors(frame, position, flags);
    const auto v = vectors(frame, velocity, flags);
    const auto f = vectors(frame, force, flags);
    out.mass = masses[0];
    out.number = numbers[0];
    out.type = types[0];
    if (!(out.mass > 0) || !std::isnormal(units::UnitSystem::electronic().kinetic_energy(out.mass)) || out.number < 1 ||
        out.number > 118 || out.type < 0)
        throw std::invalid_argument("supply a positive atomic mass, element and nonnegative force-field type");
    out.tags.reserve(count);
    out.patch.reserve(count);
    state.positions.reserve(count);
    state.velocities.reserve(count);
    state.forces.reserve(count);
    out.rows.resize(count);
    std::iota(out.rows.begin(), out.rows.end(), 0);
    std::ranges::sort(out.rows, {}, [&](int i) { return tags[i]; });
    for (int row : out.rows)
    {
        if (tags[row] < 0 || (!out.tags.empty() && tags[row] == out.tags.back()) || masses[row] != out.mass ||
            numbers[row] != out.number || types[row] != out.type)
            throw std::invalid_argument("supply unique nonnegative tags and a single mass, element and type");
        if (mask[row] == 1)
        {
            out.patch.push_back(static_cast<int>(out.tags.size()));
        }
        else if (mask[row] != 0)
        {
            throw std::invalid_argument("set atoms.thermal to 0 or 1");
        }
        out.tags.push_back(tags[row]);
        state.positions.push_back(read(x, row));
        state.velocities.push_back(read(v, row));
        state.forces.push_back(read(f, row));
    }
    if (out.patch.size() < 4)
        throw std::invalid_argument("select at least four thermal atoms");
    validate(state, out.tags.size(), out.mesh.nodes.size(), initial ? out.mesh.nodes.size() : out.held);
    const auto expected = initial ? Kinetic{} : kinetic(out.mass, state.velocities);
    if (!same(expected.energy, frame.meta.get(kKinetic)) ||
        !std::ranges::equal(expected.stress, frame.meta.get(kStressKinetic), same))
        throw std::invalid_argument("supply the current embedded kinetic observables");
    return out;
}
catch (const column_error& error)
{
    throw std::invalid_argument(error.what());
}
catch (const meta_error& error)
{
    throw std::invalid_argument(error.what());
}

auto writable(Frame& frame, const auto& keys)
{
    return std::array{frame.span(keys[0]).data(), frame.span(keys[1]).data(), frame.span(keys[2]).data()};
}

// Resolve every handle before the first store. In particular a writable span would clear an unset flag.
void write(Frame& frame, const EmbeddedValues& next, const Kinetic& observation, std::span<const int> rows)
{
    const auto x = writable(frame, position);
    const auto v = writable(frame, velocity);
    const auto f = writable(frame, force);
    const auto u = writable(frame, displacement);
    const auto w = writable(frame, kNodeVelocity);
    auto* temperatures = frame.span(temperature).data();
    auto& energy = frame.meta.get(kKinetic);
    auto& tensor = frame.meta.get(kStressKinetic);
    auto& step = frame.meta.get(kStep);
    const auto store = [&]() noexcept {
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                x[d][rows[i]] = next.positions[i][d];
                v[d][rows[i]] = next.velocities[i][d];
                f[d][rows[i]] = next.forces[i][d];
            }
        }
        for (std::size_t i = 0; i < next.temperatures.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                u[d][i] = next.displacement[i][d];
                w[d][i] = next.node_velocity[i][d];
            }
            temperatures[i] = next.temperatures[i];
        }
        energy = observation.energy;
        tensor = observation.stress;
        step = next.step;
    };
    store();
}
} // namespace

EmbeddedFields::EmbeddedFields(const Frame& frame) : frame_(&frame), cell_(frame.box.cell())
{
    auto input = inspect(frame, true);
    if (input.values.step != 0)
        throw std::invalid_argument("start the embedded projection at step zero");
    for (const auto& f : input.values.forces)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (f[d] != 0)
                throw std::invalid_argument("clear the atomic forces before projection");
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (!std::isfinite(cell_(i, j)))
                throw std::invalid_argument("supply a finite embedded cell");
        }
    }
    surface_ = std::move(input.mesh);
    initial_ = std::move(input.values);
    tags_ = std::move(input.tags);
    patch_ = std::move(input.patch);
    held_ = input.held;
    mass_ = input.mass;
    number_ = input.number;
    type_ = input.type;
}

EmbeddedFields::EmbeddedFields(const Frame& frame, EmbeddedFields source, const EmbeddedValues& accepted)
    : EmbeddedFields(std::move(source))
{
    frame_ = &frame;
    check(frame, accepted);
}

std::vector<int> EmbeddedFields::rows(const Frame& frame, const EmbeddedValues& accepted) const
{
    if (&frame != frame_)
        throw std::invalid_argument("keep the original embedded Frame alive");
    const bool projection = &accepted == &initial_;
    auto input = inspect(frame, projection);
    const auto& current = input.values;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (!same(frame.box.cell()(i, j), cell_(i, j)))
                throw std::invalid_argument("keep the original embedded cell");
        }
    }
    if (input.tags != tags_ || input.patch != patch_ || input.held != held_ || input.mass != mass_ ||
        input.number != number_ || input.type != type_ || input.mesh.cells != surface_.cells ||
        !same_vectors(input.mesh.nodes, surface_.nodes))
        throw std::invalid_argument("keep the embedded identities, mesh and supports fixed");
    if (current.step != accepted.step || !same_vectors(current.positions, accepted.positions) ||
        !same_vectors(current.velocities, accepted.velocities) || !same_vectors(current.forces, accepted.forces) ||
        !same_vectors(current.displacement, accepted.displacement) ||
        !same_vectors(current.node_velocity, accepted.node_velocity) ||
        !std::ranges::equal(current.temperatures, accepted.temperatures, same))
        throw std::invalid_argument("restore the accepted embedded fields before retrying");
    return std::move(input.rows);
}

void EmbeddedFields::check(const Frame& frame, const EmbeddedValues& accepted) const { (void)rows(frame, accepted); }

void EmbeddedFields::restore(Frame& frame, const EmbeddedValues& projected, const EmbeddedValues& next) const
{
    if (projected.step != 0)
        throw std::invalid_argument("restore embedded fields from the projected origin");
    const auto order = rows(frame, projected);
    validate(next, tags_.size(), surface_.nodes.size(), held_);
    write(frame, next, kinetic(mass_, next.velocities), order);
    check(frame, next);
}

void EmbeddedFields::publish(Frame& frame, const EmbeddedValues& accepted, const EmbeddedValues& next) const
{
    const auto order = rows(frame, accepted);
    validate(next, tags_.size(), surface_.nodes.size(), held_);
    if (&accepted == &initial_)
    {
        if (next.step != 0 || !same_vectors(next.positions, initial_.positions) ||
            !same_vectors(next.velocities, initial_.velocities))
            throw std::invalid_argument("preserve the explicit atoms and the clock during projection");
    }
    else if (next.step != accepted.step + 1)
    {
        throw std::invalid_argument("publish exactly one embedded macro step");
    }
    write(frame, next, kinetic(mass_, next.velocities), order);
}

} // namespace ATV::cpu::multiscale::internal
