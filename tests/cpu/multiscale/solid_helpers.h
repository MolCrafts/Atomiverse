/// @file tests/cpu/multiscale/solid_helpers.h
/// @brief A mesh with tied atoms, shared by the tests of the ties and the solid.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "../finite_element/mesh_helpers.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"

namespace solid_test {

using namespace ATV;
using ATV::md::Phase;

/// @brief Give a mesh frame atoms, each tied to its own position.
inline void add_tied_atoms(cpu::Frame& frame, const cpu::fem::Element& element,
                           const std::vector<Vec3>& at) {
    const int count = static_cast<int>(at.size());
    cpu::Frame atoms(count);
    atoms.blocks.emplace("nodes", frame.block("nodes"));
    atoms.blocks.emplace("elements", frame.block("elements"));
    for (int d = 0; d < 3; ++d) {
        atoms.block("nodes").insert(cpu::kNodeVelocity[d].key,
                                    {.dtype = ColDType::Acc});
        atoms.block("nodes").insert(cpu::kNodeTieForce[d].key,
                                    {.dtype = ColDType::Acc});
    }
    atoms.box = cpu::Box::cubic(50);
    const ColKey<StorageReal> position[3] = {kAtom_x, kAtom_y, kAtom_z};
    std::vector<TagInt> tags;
    for (int i = 0; i < count; ++i) {
        // Tags run against the rows, so a mix-up of the two shows.
        tags.push_back(count - 1 - i);
        atoms.span(kAtom_tag)[i] = tags[i];
        atoms.span(kAtom_mass)[i] = 1;
        for (int d = 0; d < 3; ++d)
            atoms.span(position[d])[i] = at[i][d];
    }
    atoms.clear_tag_index();
    atoms.rebuild_tag_index(0, count);
    cpu::add_ties(atoms, element, tags, at);
    frame = std::move(atoms);
}

/// @brief Two atoms inside a cube of quadratic tetrahedra with a bent
///        displacement.
inline cpu::Frame cube_with_atoms() {
    const cpu::fem::QuadraticTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    add_tied_atoms(frame, element, {{0.2, 0.3, 0.9}, {0.7, 0.55, 0.4}});
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
        for (int d = 0; d < 3; ++d) {
            const auto& unknown = cpu::fem::Elasticity::kUnknowns[d];
            frame.span(unknown.value)[n] = 0.02 * std::sin(n + 2 * d);
            frame.span(unknown.load)[n] = 0.1 * std::cos(3 * n + d);
        }
    frame.span(kAtom_x)[0] += 0.03;
    frame.span(kAtom_y)[1] -= 0.05;
    return frame;
}

/// @brief One segment from x = 0, held at its far end x = 2, and an atom tied
///        to it at x = 0.
inline cpu::Frame bar_with_atom() {
    cpu::Frame frame;
    frame.blocks.emplace("nodes", cpu::Block(2));
    frame.blocks.emplace("elements", cpu::Block(1));
    auto& nodes = frame.block("nodes");
    for (const auto& axis : cpu::fem::kNodePosition)
        nodes.insert(axis.key, {.dtype = ColDType::Acc});
    const auto& ux = cpu::fem::AxialBar::kUnknowns[0];
    nodes.insert(ux.value.key, {.dtype = ColDType::Acc});
    nodes.insert(ux.load.key, {.dtype = ColDType::Acc});
    nodes.insert(ux.held.key, {.dtype = ColDType::Int});
    frame.block("elements")
        .insert(cpu::fem::kElementNodes.key,
                {.dtype = ColDType::Int, .cols = 2});
    frame.span(cpu::fem::kNodePosition[0])[1] = 2;
    frame.span(cpu::fem::kElementNodes)(0, 1) = 1;
    frame.span(ux.held)[1] = 1;
    add_tied_atoms(frame, cpu::fem::LinearSegment{}, {{0, 0, 0}});
    return frame;
}

/// @brief Entry of `kStress` for the axes a and b.
constexpr int kVoigt[6][2]{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};

/// @brief The symmetric strain that `kStress[k]` is the response to.
inline Mat3 strain(int k, double size) {
    Mat3 out;
    for (int d = 0; d < 3; ++d)
        out(d, d) = 1;
    const auto [a, b] = kVoigt[k];
    out(a, b) += 0.5 * size;
    out(b, a) += 0.5 * size;
    return out;
}

inline void launch(cpu::Component& component, cpu::Context& context,
                   cpu::Frame& frame, Phase phase) {
    component.launch({context, frame, slot_of(phase), 0});
}

template <typename Exception>
void expect_rejects(const std::string& reason, cpu::Component& component,
                    cpu::Frame frame) {
    cpu::Context context;
    try {
        component.build({context, frame});
        FAIL() << "accepted: " << reason;
    } catch (const Exception& caught) {
        EXPECT_NE(std::string(caught.what()).find(reason), std::string::npos)
            << caught.what();
    }
}

} // namespace solid_test
