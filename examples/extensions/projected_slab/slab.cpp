/// @file examples/extensions/projected_slab/slab.cpp
/// @brief Launch a longitudinal or oblique shear packet into a periodic atomistic–continuum overlap.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "trace.h"

namespace wave
{
// Fixed partitions and symmetric midpoint weights for this unit lattice only.
constexpr std::array profile{.9986424500497728,  .9936251149703351,  .9837065677796342,  .9646079970905224,
                             .9304724079196142,  .875003237554032,   .7937614933754832,  .686906969576696,
                             .5608999657412806,  .427765875633704,   .3017588717982888,  .19490434799950154,
                             .11366260382095265, .05819343345537051, .02405784428446231, .004959273595350466};
constexpr std::array angular{.9905660525936212, .9714374604542221,  .951599549009015,   .9300521104523815,
                             .9048652717773138, .8728617971662972,  .829692568941438,   .7706820679530316,
                             .6925341156448354, .595367367359801,   .48397892523021124, .3672982578236563,
                             .2559098156940666, .15874306740903216, .08059511510083595, .021584614112429613};
constexpr std::array profile_pairs{1.2490665438692052, -.35839654378794555, .15485135757544435, -.0652519479092631,
                                   .019730590252558966};
constexpr std::array angular_pairs{1.2490665438692052, -.35889654378794555, .15485135757544435, -.0647519479092631,
                                   .019730590252558966};
constexpr auto linear = [] {
    std::array<double, 2 * half_width> alpha{};
    for (int i = 0; i < 2 * half_width; ++i)
        alpha[i] = 1. - (i + .5) / (2 * half_width);
    return alpha;
}();

void add_solid(cpu::Frame& frame, const Grid& grid)
{
    // The last 17 atomic planes overlap the first nine solid planes.
    const int first = frame.nlocal() - grid.ties();
    frame.blocks.emplace("ties", cpu::Block(grid.ties()));
    frame.block("ties").insert(cpu::kTieAtom.key, {.dtype = ColDType::Tag});
    auto tags = frame.span(cpu::kTieAtom);
    for (int i = 0; i < grid.ties(); ++i)
        tags[i] = first + i;

    frame.blocks.emplace("nodes", cpu::Block(grid.nodes()));
    auto& nodes = frame.block("nodes");
    for (int d = 0; d < 3; ++d)
    {
        const auto& u = cpu::fem::Elasticity::kUnknowns[d];
        for (const auto& col :
             {cpu::fem::kNodePosition[d], u.value, u.load, cpu::kNodeVelocity[d], cpu::kNodeTieForce[d]})
            nodes.insert(col.key, {.dtype = ColDType::Acc});
        nodes.insert(u.held.key, {.dtype = ColDType::Int});
        auto x = frame.span(cpu::fem::kNodePosition[d]);
        for (int i = 0; i < grid.nodes(); ++i)
        {
            const int indices[]{i / grid.face(), i / (grid.nz / 2) % (grid.ny / 2), i % (grid.nz / 2)};
            x[i] = grid.reference(first)[d] + 2 * indices[d];
        }
    }
}

double pulse(int x, int z, bool shear)
{
    const int s = x + 40;
    if (std::abs(s) >= 20)
        return 0;
    const double k = std::numbers::pi / (shear ? 5 : 8);
    return 1e-4 * std::cos(k * s + (shear ? k * z : 0.)) * std::pow(std::cos(std::numbers::pi * s / 40.), 4);
}

void run(const char* packet, const char* model, const char* path)
{
    const std::string_view name = model;
    const bool shear = std::string_view(packet) == "X", coupled = name != "md";
    if ((!shear && std::string_view(packet) != "P") ||
        (coupled && name != "linear" && name != "profile" && name != "angular"))
        throw std::invalid_argument("Choose P or X and md, linear, profile or angular");

    const Grid grid = shear ? Grid{-144, 128, 4, 10, 1400} : Grid{-112, 96, 4, 4, 600};
    const int layers = (coupled ? half_width : grid.right) - grid.left + 1;
    const auto& alpha = name == "profile" ? profile : (name == "angular" ? angular : linear);
    std::vector<double> share(layers - 1, 1.);
    std::optional<ProjectedSlab> solid;
    if (coupled)
    {
        std::copy(alpha.begin(), alpha.end(), share.end() - alpha.size());
        std::span<const double> pairs;
        if (name == "profile")
            pairs = profile_pairs;
        if (name == "angular")
            pairs = angular_pairs;
        solid.emplace(alpha, grid.ny, grid.nz, pairs.empty() ? 0. : 1., 0., 0., pairs);
    }

    std::unique_ptr<std::FILE, int (*)(std::FILE*)> out(std::fopen(path, "wx"), std::fclose);
    if (!out)
        throw std::runtime_error("Supply a new trace path in a writable directory");
    const int plane = grid.plane();
    cpu::Frame frame(layers * plane);
    frame.box = cpu::Box(Mat3::diagonal(layers + 8., grid.ny, grid.nz), {false, true, true});
    frame.reserve_topology(9, 0, 0, 0);

    // Half of each adjacent slab contributes to a site's mass and in-plane bonds.
    // BondHarmonic uses K (r-r0)^2, so the coefficient is half the desired stiffness.
    std::vector<double> spring, length;
    auto mass = frame.span(kAtom_mass);
    auto tags = frame.span(kAtom_tag);
    auto types = frame.span(kAtom_type);
    for (int x = 0; x < layers; ++x)
    {
        const double forward = x + 1 < layers ? share[x] : 0.;
        const double transverse = .5 * (forward + (x ? share[x - 1] : 0.));
        for (double weight : {transverse, forward})
        {
            spring.insert(spring.end(), {.5 * weight, .5 * weight});
            length.insert(length.end(), {1., std::numbers::sqrt2});
        }
        for (int tag = x * plane; tag < (x + 1) * plane; ++tag)
        {
            tags[tag] = tag;
            types[tag] = 0;
            mass[tag] = transverse;
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        auto x = frame.span(position[d]), v = frame.span(velocity[d]);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            x[i] = grid.reference(i)[d];
            v[i] = d == (shear ? 1 : 0) ? pulse(grid.left + i / plane, i % grid.nz, shear) : 0.;
        }
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());

    // One orientation per bond. Wrap y and z, leave the two x faces free.
    constexpr int offsets[][3] = {{0, 1, 0}, {0, 0, 1},  {0, 1, 1}, {0, 1, -1}, {1, 0, 0},
                                  {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}};
    int bonds = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
        for (const auto& [dx, dy, dz] : offsets)
        {
            const int x = i / plane;
            if (x + dx == layers)
                continue;
            const int y = (i / grid.nz + dy + grid.ny) % grid.ny;
            const int z = (i + dz + grid.nz) % grid.nz;
            const int diagonal = dx + std::abs(dy) + std::abs(dz) - 1;
            frame.add_bond(i, (x + dx) * plane + y * grid.nz + z, 4 * x + 2 * dx + diagonal);
            ++bonds;
        }
    if (solid)
        add_solid(frame, grid);
    std::fprintf(out.get(), "ATV-SLAB-1 %s %s %d %d %d %d %d %d %d\n", packet, model, grid.ny, grid.nz, frame.nlocal(),
                 bonds, solid ? frame.block("nodes").rows() : 0, solid ? frame.block("ties").rows() : 0,
                 grid.steps + 1);

    Trace trace(grid, solid ? &*solid : nullptr, alpha, out.get());
    cpu::md::MD md;
    md.enable_profiling(ProfileLevel::off);
    md.set_units("lj");
    md.set_integrator(cpu::md::VelocityVerlet(dt));
    md.set_evaluator(cpu::BondHarmonic(std::move(spring), std::move(length)));
    if (solid)
        md.set_observer_ref(*solid);
    md.set_observer_ref(trace);
    md.build();
    if (md.run(frame, grid.steps) != grid.steps || trace.samples() != grid.steps + 1)
        throw std::runtime_error("Incomplete trajectory");
    if (std::fclose(out.release()) != 0)
        throw std::runtime_error("Cannot finish trace");
}
} // namespace wave

int main(int argc, char** argv)
try
{
    if (argc != 4)
        throw std::invalid_argument("Usage: projected-slab P|X md|linear|profile|angular OUTPUT");
    if (!std::is_same_v<ATV::StorageReal, double> || !std::is_same_v<ATV::WorkReal, double>)
        throw std::runtime_error("Use a double-precision Atomiverse installation");
    wave::run(argv[1], argv[2], argv[3]);
}
catch (const std::exception& error)
{
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
