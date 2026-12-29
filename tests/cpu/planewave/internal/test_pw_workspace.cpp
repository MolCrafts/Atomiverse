/// @file tests/cpu/planewave/internal/test_pw_workspace.cpp
/// @brief Unit tests of `cpu::pw::internal::PWWorkspace`
///        (cpu/planewave/internal/pw_workspace.h): `bind` borrows the modes,
///        projectors and orbitals of a k point without copying them.
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/electronic/norm_conserving_potential.h"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <gtest/gtest.h>
#include <memory>
#include <span>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(PWWorkspace, BindBorrowsModesProjectorsAndOrbitalsOfEachPoint)
{
    const std::shared_ptr<const electronic::NormConservingPotential> nc =
        std::make_shared<atv_test::planewave::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);

    PWSetup setup;
    PWWorkspace ws;
    setup_pw_problem(frame, std::span{&nc, 1}, 5, {{2, 2, 2}, true, false}, setup, ws);
    const auto original = setup.mesh.point(0);
    ASSERT_FALSE(original.projectors[0].empty());
    const auto* beta = original.projectors[0][0].beta_G.data();

    const auto shifted = make_pw_k_mesh(setup.ions, frame.box, 5, {{.1, 0, 0}});
    for (const auto point : {original, setup.mesh.point(1), shifted.point(0)})
    {
        ws.bind(point);
        EXPECT_EQ(ws.gvec, &point.modes);
        EXPECT_EQ(ws.kb_proj.data(), point.projectors.data());
        EXPECT_EQ(ws.kb_proj[0][0].beta_G.data(), point.projectors[0][0].beta_G.data());
        EXPECT_EQ(ws.atom_wfc.data(), point.orbitals.data());
    }
    EXPECT_EQ(setup.mesh.point(0).projectors[0][0].beta_G.data(), beta);
}
