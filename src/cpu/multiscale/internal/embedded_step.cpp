/// @file cpu/multiscale/internal/embedded_step.cpp
#include "atomiverse/cpu/multiscale/internal/embedded_step.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/multiscale/internal/j2_origin.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
constexpr int substeps = 4;

void require_finite(const Vec3& vector)
{
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(vector[d]))
            throw std::invalid_argument("EmbeddedStep: nonfinite force, motion or impulse");
    }
}

// The displacement map and the material must refer to exactly the same cells.
// BrickEmbedding::free_weights checks every grid coordinate during projection.
std::vector<double> grid_layers(const ThermalSurface& mesh)
{
    const auto nx = mesh.x_axis.size();
    const auto ny = mesh.y_axis.size();
    const auto plane = mesh.top.size();
    std::vector<double> layers;
    for (std::size_t i = 0; i < mesh.nodes.size(); i += plane)
        layers.push_back(mesh.nodes[i].z());
    if (mesh.nodes.size() % plane != 0 || layers.size() < 2 ||
        mesh.cells.size() != (nx - 1) * (ny - 1) * (layers.size() - 1))
        throw std::invalid_argument("EmbeddedStep: expected a complete rectilinear grid");
    std::size_t cell = 0;
    for (std::size_t k = 0; k + 1 < layers.size(); ++k)
    {
        for (std::size_t j = 0; j + 1 < ny; ++j)
        {
            for (std::size_t i = 0; i + 1 < nx; ++i)
            {
                const auto start = k * plane + j * nx + i;
                const std::array base{start, start + 1, start + nx + 1, start + nx};
                const auto& rows = mesh.cells[cell++];
                for (int a = 0; a < 8; ++a)
                {
                    if (static_cast<std::size_t>(rows[a]) != base[a % 4] + (a < 4 ? 0 : plane))
                        throw std::invalid_argument("EmbeddedStep: expected x-fastest Hex8 connectivity");
                }
            }
        }
    }
    return layers;
}

std::vector<Vec3> gather(std::span<const Vec3> values, std::span<const int> patch)
{
    std::vector<Vec3> out;
    out.reserve(patch.size());
    for (int i : patch)
        out.push_back(values[i]);
    return out;
}

} // namespace

// Keep the original ordered sites, never the trial workspace or a borrowed potential name.
struct EmbeddedStep::Reference
{
    std::vector<EmbeddedSite> sites;
    EAMPotential potential;
    double cutoff, width;
    int capacity;
    std::optional<Plasticity> plasticity;
    double volumetric_capacity, conductivity, conductance;
};

struct EmbeddedStep::Checkpoint::Data
{
    Frame frame;
    EmbeddedFields fields;
    std::vector<double> free_mass;
    double mass, dt, integrated;
    J2Increment material;
    std::vector<J2Brick> bricks;
    ThermalDiffusion solid;
    std::shared_ptr<const Reference> reference;
    std::shared_ptr<const EmbeddedState> accepted;

    [[nodiscard]] std::vector<std::byte> identity() const;
    void check_endpoint(const EmbeddedState& state) const;

    Data(const Data& origin, std::shared_ptr<const EmbeddedState> next)
        : frame(origin.frame), fields(frame, origin.fields, origin.accepted->values), free_mass(origin.free_mass),
          mass(origin.mass), dt(origin.dt), integrated(origin.integrated), material(origin.material),
          bricks(origin.bricks), solid(origin.solid), reference(origin.reference), accepted(std::move(next))
    {
        fields.restore(frame, origin.accepted->values, accepted->values);
    }

    static const J2Increment& checkpoint_material(const EmbeddedStep& step)
    {
        if (!step.material_)
            throw std::logic_error("EmbeddedStep: the plastic checkpoint format cannot store projected elasticity");
        return *step.material_;
    }

    Data(Frame source, const EmbeddedStep& step)
        : frame(std::move(source)), fields(frame, step.fields_, step.accepted_->values), free_mass(step.free_mass_),
          mass(step.mass_), dt(step.dt_), integrated(step.integrated_), material(checkpoint_material(step)),
          bricks(step.bricks_), solid(step.solid_), reference(step.reference_), accepted(step.accepted_)
    {
    }
};

namespace
{
// CRC-64/ECMA-182, zero initial value, no reflection or final xor.
std::uint64_t checksum(std::span<const std::byte> bytes)
{
    std::uint64_t value = 0;
    for (auto b : bytes)
    {
        value ^= static_cast<std::uint64_t>(b) << 56;
        for (int i = 0; i < 8; ++i)
            value = (value << 1) ^ ((value >> 63) ? 0x42f0e1eba9ea3693ULL : 0);
    }
    return value;
}

// Each scalar occupies one little-endian word. No object padding, pointers or solver workspaces.
void append(std::vector<std::byte>& bytes, auto value)
{
    std::uint64_t bits{};
    if constexpr (std::is_same_v<decltype(value), double>)
    {
        bits = std::bit_cast<std::uint64_t>(value);
    }
    else
    {
        bits = static_cast<std::uint64_t>(value);
    }
    for (int i = 0; i < 8; ++i)
    {
        bytes.push_back(static_cast<std::byte>(bits & 255));
        bits >>= 8;
    }
}

void extract(std::span<const std::byte>& bytes, auto& value)
{
    if (bytes.size() < 8)
        throw std::invalid_argument("EmbeddedStep: truncated endpoint");
    std::uint64_t bits = 0;
    for (int i = 0; i < 8; ++i)
        bits |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
    bytes = bytes.subspan(8);
    using T = std::remove_reference_t<decltype(value)>;
    if constexpr (std::is_same_v<T, double>)
    {
        if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
            throw std::invalid_argument("EmbeddedStep: nonfinite endpoint");
        value = std::bit_cast<double>(bits);
    }
    else
    {
        if (!std::in_range<T>(bits))
            throw std::invalid_argument("EmbeddedStep: invalid endpoint count");
        value = static_cast<T>(bits);
    }
}

void motion(auto& v, const auto& field)
{
    for (auto* vectors : {&v.positions, &v.velocities, &v.forces, &v.displacement, &v.node_velocity})
    {
        for (auto& vector : *vectors)
            field(vector[0], vector[1], vector[2]);
    }
    for (auto& t : v.temperatures)
        field(t);
}

// The template fixes all lengths. A projected origin has no contact interval.
void endpoint(auto& state, const auto& field)
{
    motion(state.values, field);
    for (auto* forces : {&state.fast_force, &state.slow_force})
    {
        for (auto& f : *forces)
            field(f[0], f[1], f[2]);
    }
    const auto energy = [&](auto& e) {
        field(e.elastic, e.hardening, e.yield_loss, e.elastic_remainder, e.hardening_remainder, e.work);
    };
    for (auto& cell : state.cells)
    {
        for (auto& point : cell.points)
        {
            for (auto& x : point.history.plastic)
                field(x);
            field(point.history.alpha);
            for (auto& x : point.stress)
                field(x);
            energy(point.energy);
        }
        for (auto& f : cell.force)
            field(f[0], f[1], f[2]);
        energy(cell.energy);
    }
    field(state.potential, state.reference, state.dissipation, state.heat);
    for (auto* v : {&state.impulse, &state.angular_impulse, &state.material_impulse})
        field((*v)[0], (*v)[1], (*v)[2]);
    field(state.footprint.events);
    for (auto& w : state.footprint.weights)
        field(w);
    auto& c = state.contact;
    for (auto& v : c.velocities)
        field(v[0], v[1], v[2]);
    for (auto& t : c.temperatures)
        field(t);
    field(c.heat, c.initial_temperature, c.final_temperature, c.entropy);
    field(state.previous_dissipation, state.previous_heat);
}
} // namespace

std::vector<std::byte> EmbeddedStep::Checkpoint::Data::identity() const
{
    std::vector<std::byte> bytes;
    const auto put = [&](auto... values) { (append(bytes, values), ...); };
    const auto& ref = *reference;
    const auto& p = ref.potential;
    const auto& mesh = fields.surface();
    // Version two fixes electronic units, objective preload, initial return and small-strain point order.
    put(0x32444e4556424d45ULL, substeps, sizeof(TagInt), sizeof(BigInt), fields.tags().size(), ref.sites.size(),
        mesh.nodes.size(), mesh.cells.size(), fields.held(), fields.patch().size());
    put(fields.atomic_number(), frame.span(kAtom_type)[0], fields.mass(), mass, dt, integrated);
    put(p.eps(), p.a(), p.c(), p.n(), p.m(), ref.cutoff, ref.width, ref.capacity);
    if (!ref.plasticity)
        throw std::logic_error("EmbeddedStep: missing plastic checkpoint parameters");
    const auto& plastic = *ref.plasticity;
    put(plastic.young, plastic.poisson, plastic.yield, plastic.hardening, ref.volumetric_capacity, ref.conductivity,
        ref.conductance);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            put(frame.box.cell()(i, j));
    }
    for (auto tag : fields.tags())
        put(tag);
    for (int index : fields.patch())
        put(index);
    motion(fields.initial(), put);
    for (const auto& site : ref.sites)
    {
        put(site.tag);
        for (const auto* v : {&site.reference, &site.position, &site.velocity})
            put((*v)[0], (*v)[1], (*v)[2]);
    }
    for (const auto& v : mesh.nodes)
        put(v[0], v[1], v[2]);
    for (const auto& cell : mesh.cells)
    {
        for (int i : cell)
            put(i);
    }
    for (double m : free_mass)
        put(m);
    return bytes;
}

EmbeddedStep::Checkpoint::Record EmbeddedStep::Checkpoint::record() const
{
    auto bytes = data_->identity();
    append(bytes, data_->accepted->values.step);
    endpoint(*data_->accepted, [&](auto... values) { (append(bytes, values), ...); });
    const auto crc = checksum(bytes);
    return {std::move(bytes), crc};
}

void EmbeddedStep::Checkpoint::Data::check_endpoint(const EmbeddedState& state) const
{
    const auto& v = state.values;
    const auto& c = state.contact;
    const double time = static_cast<double>(v.step) * (substeps * dt);
    if (v.step > std::numeric_limits<BigInt>::max() / substeps || !std::isfinite(time) ||
        time <= static_cast<double>(v.step - 1) * (substeps * dt) || state.reference != accepted->reference ||
        state.dissipation < accepted->dissipation || c.initial_temperature <= 0 || c.final_temperature <= 0)
        throw std::invalid_argument("EmbeddedStep: inconsistent endpoint clock, energy or temperature");
    long double sum = 0;
    for (double weight : state.footprint.weights)
    {
        if (weight < 0)
            throw std::invalid_argument("EmbeddedStep: negative contact weight");
        sum += weight;
    }
    if (std::abs(sum - 1) >= 1e-12L || solid.advance(c.temperatures) != v.temperatures)
        throw std::invalid_argument("EmbeddedStep: inconsistent contact weights or diffusion");
    const auto patch = fields.patch();
    // A straight track crosses each interior grid line at most once per fast step.
    const std::uint64_t lines = fields.surface().x_axis.size() + fields.surface().y_axis.size() - 4;
    if (state.footprint.events > lines * patch.size() * substeps)
        throw std::invalid_argument("EmbeddedStep: impossible contact crossing count");
    for (std::size_t i = 0; i < patch.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (c.velocities[i][d] != v.velocities[patch[i]][d])
                throw std::invalid_argument("EmbeddedStep: inconsistent contact velocity");
        }
    }

    // Validate the accepted plastic strains without replacing the actual last-increment work or stresses.
    double loss = 0;
    for (std::size_t i = 0; i < bricks.size(); ++i)
    {
        std::array<Vec3, 8> u;
        std::array<J2History, 8> history;
        for (int a = 0; a < 8; ++a)
        {
            const int node = fields.surface().cells[i][a];
            u[a] = v.displacement[node];
            history[a] = state.cells[i].points[a].history;
            if (history[a].alpha < accepted->cells[i].points[a].history.alpha)
                throw std::invalid_argument("EmbeddedStep: decreasing equivalent plastic strain");
        }
        (void)bricks[i].trial(material, u, u, history, 0.);
        loss += state.cells[i].energy.yield_loss;
    }
    if ((v.step == 1 && (state.previous_heat != 0 || state.previous_dissipation != accepted->dissipation)) ||
        state.previous_dissipation < accepted->dissipation || loss < 0 || state.heat != state.previous_heat + c.heat ||
        state.dissipation != state.previous_dissipation + loss)
        throw std::invalid_argument("EmbeddedStep: inconsistent cumulative heat or plastic loss");
}

EmbeddedStep::Checkpoint EmbeddedStep::Checkpoint::restore(const Record& saved) const
{
    if (data_->accepted->values.step != 0 || checksum(saved.bytes) != saved.checksum)
        throw std::invalid_argument("EmbeddedStep: expected an intact record and a projected origin");
    const auto identity = data_->identity();
    if (saved.bytes.size() < identity.size() ||
        !std::ranges::equal(std::span(saved.bytes).first(identity.size()), identity))
        throw std::invalid_argument("EmbeddedStep: incompatible record version or model");
    auto bytes = std::span<const std::byte>(saved.bytes).subspan(identity.size());
    auto next = std::make_shared<EmbeddedState>(*data_->accepted);
    extract(bytes, next->values.step);
    if (!next->values.step)
    {
        if (saved.bytes != record().bytes)
            throw std::invalid_argument("EmbeddedStep: inconsistent projected endpoint");
        return *this;
    }
    next->footprint.weights.resize(data_->fields.surface().top.size());
    next->contact.velocities.resize(data_->fields.patch().size());
    next->contact.temperatures.resize(next->values.temperatures.size());
    endpoint(*next, [&](auto&... values) { (extract(bytes, values), ...); });
    if (!bytes.empty())
        throw std::invalid_argument("EmbeddedStep: trailing endpoint data");
    data_->check_endpoint(*next);

    // Check the cached forces used in the first half kicks against an independent workspace.
    auto origin = frame();
    EmbeddedStep verifier(origin, *this);
    auto computed = *next;
    verifier.assemble(computed);
    verifier.fast(computed);
    const auto equal = [](const Vec3& a, const Vec3& b) { return a[0] == b[0] && a[1] == b[1] && a[2] == b[2]; };
    if (computed.potential != next->potential ||
        !std::ranges::equal(computed.values.forces, next->values.forces, equal) ||
        !std::ranges::equal(computed.fast_force, next->fast_force, equal) ||
        !std::ranges::equal(computed.slow_force, next->slow_force, equal))
        throw std::invalid_argument("EmbeddedStep: inconsistent potential or force cache");
    auto restored = *this;
    restored.data_ = std::make_shared<const Data>(*data_, std::move(next));
    return restored;
}

EmbeddedStep::Checkpoint::Checkpoint(const Frame& frame, const EmbeddedStep& step)
    : data_(std::make_shared<const Data>(frame, step))
{
}

Frame EmbeddedStep::Checkpoint::frame() const { return data_->frame; }

EmbeddedStep::Checkpoint EmbeddedStep::checkpoint(const Frame& frame) const
{
    if (pending_)
        throw std::logic_error("EmbeddedStep: consume the pending trial before saving");
    fields_.check(frame, accepted_->values);
    if (!material_)
        throw std::logic_error("EmbeddedStep: the plastic checkpoint format cannot store projected elasticity");
    return {frame, *this};
}

EmbeddedStep::EmbeddedStep(Frame& frame, const Checkpoint& saved)
    : fields_(frame, saved.data_->fields, saved.data_->accepted->values), free_mass_(saved.data_->free_mass),
      mass_(saved.data_->mass), dt_(saved.data_->dt), integrated_(saved.data_->integrated),
      material_(saved.data_->material), bricks_(saved.data_->bricks), solid_(saved.data_->solid),
      reference_(saved.data_->reference), accepted_(saved.data_->accepted)
{
    prepare_potential();
}

void EmbeddedStep::prepare_potential()
{
    const auto& mesh = fields_.surface();
    const auto layers = grid_layers(mesh);
    std::vector<Vec3> reference;
    reference.reserve(reference_->sites.size());
    for (const auto& site : reference_->sites)
        reference.push_back(site.reference);
    BrickEmbedding map({mesh.x_axis, mesh.y_axis, layers}, reference);
    std::vector<double> weights;
    if (!material_)
        weights = map.free_weights(mesh.nodes, free_mass_.size());
    potential_ =
        std::make_unique<EmbeddedEAM>(std::move(map), reference_->potential, static_cast<int>(fields_.tags().size()),
                                      reference_->cutoff, reference_->width, reference_->capacity, Preload::Objective);
    if (material_)
        return;

    // Check only free components, but keep the full operator for the support reactions.
    const auto stiffness = projected_stiffness(reference_->potential, reference, weights, free_mass_.size(),
                                               reference_->cutoff, reference_->width);
    slow_stiffness_ = potential_->slow_stiffness(mesh.nodes);
    const auto size = 3 * mesh.nodes.size();
    const auto held = 3 * fields_.held();
    const auto free = size - held;
    std::vector<double> slow(free * free);
    for (std::size_t i = 0; i < free; ++i)
        std::copy_n(slow_stiffness_.data() + (i + held) * size + held, free, slow.data() + i * free);
    check_projected_split(weights, stiffness, slow, free_mass_, substeps * dt_);
}

EmbeddedStep::EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                           std::string_view potential, double cutoff, double width, int capacity, double young,
                           double poisson, double yield, double hardening, double volumetric_capacity,
                           double conductivity, double conductance, double dt)
    : EmbeddedStep(frame, sites, free_mass, potential, cutoff, width, capacity,
                   Plasticity{young, poisson, yield, hardening}, volumetric_capacity, conductivity, conductance, dt)
{
}

EmbeddedStep::EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                           std::string_view potential, double cutoff, double width, int capacity,
                           ProjectedElasticity /*unused*/, double volumetric_capacity, double conductivity,
                           double conductance, double dt)
    : EmbeddedStep(frame, sites, free_mass, potential, cutoff, width, capacity, std::nullopt, volumetric_capacity,
                   conductivity, conductance, dt)
{
}

EmbeddedStep::EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                           std::string_view potential, double cutoff, double width, int capacity,
                           std::optional<Plasticity> plasticity, double volumetric_capacity, double conductivity,
                           double conductance, double dt)
    : fields_(frame), free_mass_(free_mass.begin(), free_mass.end()),
      mass_(fields_.mass() * units::UnitSystem::electronic().kinetic_energy.scale()), dt_(dt),
      integrated_(substeps * dt * conductance),
      solid_(fields_.surface().nodes, fields_.surface().cells, volumetric_capacity, conductivity, substeps * dt)
{
    const auto& mesh = fields_.surface();
    if (free_mass.size() != mesh.nodes.size() - fields_.held() || free_mass.empty() || !std::isnormal(mass_) ||
        !std::isnormal(dt * 0.5) || !(dt > 0) || !std::isfinite(integrated_) || conductance < 0 ||
        (conductance > 0 && !std::isnormal(integrated_)))
        throw std::invalid_argument("EmbeddedStep: check free masses, time step and integrated conductance");
    if (!std::isnormal((.5 * dt_) / mass_))
        throw std::invalid_argument("EmbeddedStep: unresolved atom half-kick scale");
    const auto tags = fields_.tags();
    if (sites.size() < 2 || sites.size() > 4095 || tags.size() > 4096 - sites.size())
        throw std::invalid_argument("EmbeddedStep: expected at least two lower sites and at most 4096 sites total");
    std::vector<EmbeddedSite> ordered(sites.begin(), sites.end());
    std::ranges::sort(ordered, {}, &EmbeddedSite::tag);
    std::vector<Vec3> positions;
    std::vector<Vec3> velocities;
    TagInt previous = -1;
    for (const auto& site : ordered)
    {
        if (site.tag <= previous || std::ranges::binary_search(tags, site.tag))
            throw std::invalid_argument("EmbeddedStep: use unique nonnegative tags across both clusters");
        previous = site.tag;
        positions.push_back(site.position);
        velocities.push_back(site.velocity);
    }

    const EAMPotential model(static_cast<molrs::Element>(fields_.atomic_number()), potential);
    if (plasticity)
        material_.emplace(plasticity->young, plasticity->poisson, plasticity->yield, plasticity->hardening);
    reference_ = std::make_shared<const Reference>(std::move(ordered), model, cutoff, width, capacity, plasticity,
                                                   volumetric_capacity, conductivity, conductance);
    prepare_potential();
    auto initial = std::make_shared<EmbeddedState>();
    auto& values = initial->values;
    values = fields_.initial();
    auto fit = potential_->project(mesh.nodes, free_mass_, mass_, positions, velocities, values.positions);
    if (plasticity)
    {
        const auto& p = *plasticity;
        const J2Origin origin(mesh.nodes, mesh.cells, p.young, p.poisson, p.yield, p.hardening);
        auto start = origin.trial(fit.displacement, fit.energy, solid_.capacities(), InitialFlow::Return);
        std::ranges::fill(values.temperatures, start.temperature);
        initial->cells = std::move(start.cells);
        initial->dissipation = start.dissipation;
        for (const auto& cell : mesh.cells)
        {
            std::array<Vec3, 8> corners;
            for (int a = 0; a < 8; ++a)
                corners[a] = mesh.nodes[cell[a]];
            bricks_.emplace_back(corners);
        }
        assemble(*initial);
    }
    else
    {
        projected(*initial, fit.displacement);
        const auto start = projected_heat(fit, initial->projected_energy, solid_.capacities());
        std::ranges::fill(values.temperatures, start.temperature);
    }
    values.displacement = std::move(fit.displacement);
    values.node_velocity = std::move(fit.velocity);
    initial->reference = fit.energy.potential.reference;
    initial->fast_force.resize(mesh.nodes.size());
    fast(*initial);
    const auto patch = gather(values.positions, fields_.patch());
    const std::array<std::span<const Vec3>, 2> path{patch, patch};
    (void)sliding_weights(mesh.x_axis, mesh.y_axis, path);
    fields_.publish(frame, fields_.initial(), values);
    accepted_ = std::move(initial);
}

void EmbeddedStep::fast(EmbeddedState& state)
{
    auto& v = state.values;
    state.potential = potential_->evaluate(v.displacement, v.positions, state.fast_force, v.forces);
}

void EmbeddedStep::projected(EmbeddedState& state, std::span<const Vec3> displacement) const
{
    state.slow_force.resize(displacement.size());
    state.projected_energy = projected_response(slow_stiffness_, displacement, fields_.held(), state.slow_force);
}

void EmbeddedStep::assemble(EmbeddedState& state) const
{
    const auto& mesh = fields_.surface();
    state.slow_force.assign(mesh.nodes.size(), Vec3::zeros());
    for (std::size_t c = 0; c < mesh.cells.size(); ++c)
    {
        for (int a = 0; a < 8; ++a)
        {
            auto& force = state.slow_force[mesh.cells[c][a]];
            force = force + state.cells[c].force[a];
        }
    }
    for (const auto& force : state.slow_force)
        require_finite(force);
}

void EmbeddedStep::kick(EmbeddedState& state, bool slow) const
{
    const double half = 0.5 * (slow ? substeps * dt_ : dt_);
    const auto& forces = slow ? state.slow_force : state.fast_force;
    auto& v = state.values;
    if (!slow)
    {
        for (std::size_t i = 0; i < v.velocities.size(); ++i)
        {
            v.velocities[i] = v.velocities[i] + v.forces[i] * (half / mass_);
            require_finite(v.velocities[i]);
        }
    }

    Vec3 force = Vec3::zeros();
    Vec3 moment = Vec3::zeros();
    Vec3 material = Vec3::zeros();
    for (std::size_t i = 0; i < forces.size(); ++i)
    {
        if (i < fields_.held())
        {
            force = force + forces[i];
            moment = moment + fields_.surface().nodes[i].cross(forces[i]);
        }
        else
        {
            v.node_velocity[i] = v.node_velocity[i] + (forces[i] * half) / free_mass_[i - fields_.held()];
            require_finite(v.node_velocity[i]);
        }
        // Small-strain internal forces balance about X, not necessarily about X + u.
        if (slow)
            material = material + v.displacement[i].cross(forces[i]);
    }
    state.impulse = state.impulse - force * half;
    state.angular_impulse = state.angular_impulse - moment * half;
    state.material_impulse = state.material_impulse + material * half;
    require_finite(state.impulse);
    require_finite(state.angular_impulse);
    require_finite(state.material_impulse);
}

void EmbeddedStep::update_material(EmbeddedState& state) const
{
    if (!material_)
    {
        projected(state, state.values.displacement);
        return;
    }
    double loss = 0;
    for (std::size_t c = 0; c < bricks_.size(); ++c)
    {
        std::array<Vec3, 8> before;
        std::array<Vec3, 8> after;
        std::array<J2History, 8> history;
        for (int a = 0; a < 8; ++a)
        {
            const int i = fields_.surface().cells[c][a];
            before[a] = accepted_->values.displacement[i];
            after[a] = state.values.displacement[i];
            history[a] = accepted_->cells[c].points[a].history;
        }
        state.cells[c] = bricks_[c].trial(*material_, before, after, history, 1.);
        loss += state.cells[c].energy.yield_loss;
    }
    state.dissipation += loss;
    if (!std::isfinite(state.dissipation) || state.dissipation < accepted_->dissipation)
        throw std::invalid_argument("EmbeddedStep: unresolved plastic dissipation");
    assemble(state);
}

void EmbeddedStep::advance(EmbeddedState& state)
{
    auto& v = state.values;
    if (v.step < 0 || v.step >= std::numeric_limits<BigInt>::max() / substeps)
        throw std::overflow_error("EmbeddedStep: micro step counter exhausted");
    const double time = static_cast<double>(v.step + 1) * (substeps * dt_);
    if (!std::isfinite(time) || time <= static_cast<double>(v.step) * (substeps * dt_))
        throw std::overflow_error("EmbeddedStep: time cannot advance");
    ++v.step;
    state.previous_dissipation = state.dissipation;
    state.previous_heat = state.heat;

    const auto patch = fields_.patch();
    std::array<std::vector<Vec3>, substeps + 1> path;
    path[0] = gather(v.positions, patch);
    kick(state, true);
    for (int micro = 0; micro < substeps; ++micro)
    {
        kick(state, false);
        for (std::size_t i = 0; i < v.positions.size(); ++i)
            v.positions[i] = v.positions[i] + v.velocities[i] * dt_;
        for (std::size_t i = fields_.held(); i < v.displacement.size(); ++i)
            v.displacement[i] = v.displacement[i] + v.node_velocity[i] * dt_;
        path[micro + 1] = gather(v.positions, patch);
        fast(state);
        kick(state, false);
    }
    update_material(state);
    kick(state, true);

    const auto& mesh = fields_.surface();
    std::array<std::span<const Vec3>, substeps + 1> samples;
    std::ranges::copy(path, samples.begin());
    state.footprint = sliding_weights(mesh.x_axis, mesh.y_axis, samples);
    const auto speed = gather(v.velocities, patch);
    auto thermal = thermal_step(solid_, mesh.top, path.back(), speed, v.temperatures, state.footprint.weights,
                                integrated_, mass_, units::UnitSystem::electronic().boltzmann_constant());
    state.contact = std::move(thermal.contact);
    v.temperatures = std::move(thermal.temperatures);
    for (std::size_t i = 0; i < patch.size(); ++i)
        v.velocities[patch[i]] = state.contact.velocities[i];
    state.heat += state.contact.heat;
    if (!std::isfinite(state.heat))
        throw std::invalid_argument("EmbeddedStep: unresolved cumulative heat");
}

EmbeddedStep::Attempt EmbeddedStep::trial(const Frame& frame)
{
    if (pending_)
        throw std::logic_error("EmbeddedStep: consume the previous trial first");
    fields_.check(frame, accepted_->values);
    auto state = std::make_shared<EmbeddedState>(*accepted_);
    advance(*state);
    generation_ = frame.meta.generation();
    pending_ = std::move(state);
    return Attempt(pending_);
}

const EmbeddedState& EmbeddedStep::candidate(const Attempt& attempt) const
{
    if (!pending_ || attempt.state_.lock() != pending_)
        throw std::logic_error("EmbeddedStep: no matching pending trial");
    return *pending_;
}

void EmbeddedStep::commit(Frame& frame, const Attempt& attempt)
{
    (void)candidate(attempt);
    auto next = std::move(pending_);
    if (generation_ != frame.meta.generation())
        throw std::invalid_argument("EmbeddedStep: Frame metadata changed during trial");
    fields_.publish(frame, accepted_->values, next->values);
    accepted_ = std::move(next);
}

void EmbeddedStep::discard(const Attempt& attempt)
{
    (void)candidate(attempt);
    pending_.reset();
}

} // namespace ATV::cpu::multiscale::internal
