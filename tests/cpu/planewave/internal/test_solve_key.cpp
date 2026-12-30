/// @file tests/cpu/planewave/internal/test_solve_key.cpp
/// @brief Identity of the PW derivative cache across changes of mesh origin.
#include "atomiverse/cpu/planewave/internal/solve_key.h"

#include <array>
#include <memory>

#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/pw.h"

TEST(SolveKey, SolveKeyDistinguishesExplicitOriginAndEachOffset)
{
    using namespace ATV;
    using cpu::pw::internal::solve_key;
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(3.);
    cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6};
    pw.set_k_points({{2, 2, 3}});
    const auto ordinary = solve_key(frame, pw);
    pw.set_k_points({{2, 2, 3}, false, true, std::array{0, 0, 0}});
    const auto origin = solve_key(frame, pw);
    EXPECT_NE(origin, ordinary);
    for (const auto flags : {std::array{1, 0, 0}, std::array{0, 1, 0}, std::array{0, 0, 1}})
    {
        pw.set_k_points({{2, 2, 3}, false, true, flags});
        EXPECT_NE(origin, solve_key(frame, pw));
    }
}
