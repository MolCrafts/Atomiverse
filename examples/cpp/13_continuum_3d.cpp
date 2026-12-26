/// @file examples/cpp/13_continuum_3d.cpp
/// @brief A crystal on an elastic block whose mesh does not match its atoms.
///
/// One concept: the same `cpu::ContinuumTie` as in 12_continuum_1d.cpp, with
/// tetrahedra. The bottom layer of a simple-cubic crystal is tied to the top
/// of a block that is held at its base. The atoms fall between the nodes, so
/// each spring pulls on every node of the element under it. The crystal is
/// struck downwards and the pulse crosses into the solid.
///
/// Velocity Verlet keeps the energy of atoms plus solid within O(dt²): half
/// the step must leave a quarter of the error. Exits nonzero otherwise, or if
/// the solid takes up no energy.
///
/// Build:  -DATV_BUILD_EXAMPLES=ON, target `13_continuum_3d`
/// Units: reduced (LJ).

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

using namespace ATV;
namespace fem = cpu::fem;

namespace {

constexpr int kSide = 6;       // atoms along each edge of the crystal
constexpr int kCells = 3;      // mesh cells along each edge of the block
constexpr double kBlock = 7.5; // edge of the block
constexpr double kCorner = 20; // lowest corner of the block
constexpr double kTop = kCorner + kBlock;

const auto kElement = std::make_shared<fem::LinearTetrahedron>();

void insert(cpu::Block& block, std::initializer_list<const char*> keys,
            ColDType dtype) {
    for (const char* key : keys)
        block.insert(key, {.dtype = dtype});
}

/// A simple-cubic crystal with unit spacing, bonds between neighbours and
/// across the faces of each cell, standing on the block.
void add_atoms(cpu::Frame& frame) {
    const auto row = [](int i, int j, int k) {
        return (k * kSide + j) * kSide + i;
    };
    const double inset = (kBlock - (kSide - 1)) / 2;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int k = 0; k < kSide; ++k)
        for (int j = 0; j < kSide; ++j)
            for (int i = 0; i < kSide; ++i) {
                const int n = row(i, j, k);
                frame.span(kAtom_x)[n] = kCorner + inset + i;
                frame.span(kAtom_y)[n] = kCorner + inset + j;
                frame.span(kAtom_z)[n] = kTop + k;
                frame.span(kAtom_vz)[n] = k == kSide - 1 ? -0.1 : 0;
                frame.span(kAtom_mass)[n] = 1;
                frame.span(kAtom_type)[n] = 0;
            }
    constexpr std::array<std::array<int, 3>, 9> kNeighbour{{{1, 0, 0},
                                                            {0, 1, 0},
                                                            {0, 0, 1},
                                                            {1, 1, 0},
                                                            {1, -1, 0},
                                                            {1, 0, 1},
                                                            {1, 0, -1},
                                                            {0, 1, 1},
                                                            {0, 1, -1}}};
    const auto inside = [](int a) { return a >= 0 && a < kSide; };
    for (int k = 0; k < kSide; ++k)
        for (int j = 0; j < kSide; ++j)
            for (int i = 0; i < kSide; ++i)
                for (const auto& [a, b, c] : kNeighbour)
                    if (inside(i + a) && inside(j + b) && inside(k + c))
                        frame.add_bond(row(i, j, k), row(i + a, j + b, k + c),
                                       std::abs(a) + std::abs(b) + std::abs(c)
                                           - 1);
}

/// A cube of kCells³ cells, each cut into six tetrahedra, held at its base.
void add_block(cpu::Frame& frame) {
    constexpr int side = kCells + 1;
    frame.blocks.emplace("nodes", cpu::Block(side * side * side));
    auto& nodes = frame.block("nodes");
    insert(nodes,
           {"x", "y", "z", "ux", "uy", "uz", "ux_load", "uy_load", "uz_load",
            "vx", "vy", "vz", "fx", "fy", "fz"},
           ColDType::Acc);
    insert(nodes, {"ux_held", "uy_held", "uz_held"}, ColDType::Int);
    for (int n = 0; n < nodes.rows(); ++n) {
        const std::array grid{n % side, n / side % side, n / (side * side)};
        for (int d = 0; d < 3; ++d) {
            frame.span(fem::kNodePosition[d])[n] =
                kCorner + grid[d] * kBlock / kCells;
            frame.span(fem::Elasticity::kUnknowns[d].held)[n] = grid[2] == 0;
        }
    }
    frame.blocks.emplace("elements", cpu::Block(6 * kCells * kCells * kCells));
    frame.block("elements")
        .insert("nodes", {.dtype = ColDType::Int, .cols = 4});
    const auto element = frame.span(fem::kElementNodes);
    // Kuhn's division: one path along the three axes per tetrahedron.
    constexpr std::array<int, 3> kStride{1, side, side * side};
    int e = 0;
    for (int cell = 0; cell < kCells * kCells * kCells; ++cell) {
        const int corner = cell % kCells * kStride[0]
                           + cell / kCells % kCells * kStride[1]
                           + cell / (kCells * kCells) * kStride[2];
        std::array axes{0, 1, 2};
        do {
            std::array<int, 4> node{corner, 0, 0, 0};
            for (int a = 0; a < 3; ++a)
                node[a + 1] = node[a] + kStride[axes[a]];
            if ((axes[1] - axes[0] + 3) % 3 == 2) // odd order: mirror image
                std::swap(node[2], node[3]);
            for (int a = 0; a < 4; ++a)
                element(e, a) = node[a];
            ++e;
        } while (std::next_permutation(axes.begin(), axes.end()));
    }
}

/// Tie the bottom layer of the crystal to the points under it.
void add_ties(cpu::Frame& frame) {
    std::vector<TagInt> atoms;
    std::vector<Vec3> points;
    for (int n = 0; n < kSide * kSide; ++n) {
        atoms.push_back(n);
        points.emplace_back(frame.span(kAtom_x)[n], frame.span(kAtom_y)[n],
                            kTop);
    }
    cpu::add_ties(frame, *kElement, atoms, points);
}

struct Result {
    double drift; ///< largest change of the total energy
    double taken; ///< largest kinetic energy of the solid
};

Result strike(double dt) {
    cpu::Frame frame(kSide * kSide * kSide);
    frame.box = cpu::Box::cubic(60);
    add_atoms(frame);
    add_block(frame);
    add_ties(frame);

    cpu::ContinuumTie tie{/*stiffness=*/50};
    cpu::ElasticSolid solid{/*density=*/1};
    solid.set_element(kElement);
    solid.set_weak_form(std::make_shared<fem::Elasticity>(100, 0.25));

    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_evaluator(
        cpu::BondHarmonic{{25, 12.5}, {1, std::sqrt(2.0)}}); // K (r - r0)²
    sim.set_integrator(cpu::md::VelocityVerlet{dt});
    for (auto phase : {md::Phase::initial_integrate, md::Phase::force,
                       md::Phase::final_integrate})
        sim.on(phase).add_ref(solid);
    sim.on(md::Phase::force).add_ref(tie);
    sim.enable_profiling(ProfileLevel::off);
    sim.build();

    const double start = 0.5 * kSide * kSide * 0.1 * 0.1;
    const int stride = static_cast<int>(std::lround(0.04 / dt));
    Result out{};
    for (int sample = 0; sample < 250; ++sample) { // up to time 10
        sim.run(frame, stride);
        const double total = frame.meta.get(kEnergy) + frame.meta.get(kKinetic)
                             + solid.last_kinetic_energy();
        out.drift = std::max(out.drift, std::abs(total - start));
        out.taken = std::max(out.taken, solid.last_kinetic_energy());
    }
    std::cout << "dt " << dt << ": energy error " << out.drift / start
              << ", solid takes up " << out.taken / start
              << " of the energy as motion\n";
    return out;
}

} // namespace

int main() {
    const Result coarse = strike(0.01), fine = strike(0.005);
    const double order = std::log2(coarse.drift / fine.drift);
    std::cout << "order of the energy error: " << order << '\n';
    const bool passed = std::abs(order - 2) < 0.1 && fine.taken > 0.01 * 0.18;
    return passed ? 0 : 1;
}
