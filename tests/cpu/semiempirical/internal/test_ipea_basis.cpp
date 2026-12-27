#include "atomiverse/cpu/semiempirical/internal/ipea_basis.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

using ATV::cpu::semiempirical::internal::IpeaBasis;

TEST(IpeaBasis, ConstructorOrthogonalizesExtraSForEachSpecies) {
    using namespace ATV::cpu::semiempirical::basis_data;
    const IpeaBasis basis;
    for (std::size_t i = 0; i < kIpeaNElements; ++i) {
        const auto first = i * IpeaBasis::stride;
        const auto last = first + kIpeaElements[i].n_shell - 1;
        const auto& extra = basis.primitives[last];
        // Same-centre integral of two unnormalized s Gaussians.
        for (auto slot : {first, last}) {
            double overlap = 0;
            for (auto p : basis.primitives[slot])
                for (auto q : extra)
                    overlap += p.c * q.c
                               * std::pow(std::numbers::pi / (p.a + q.a), 1.5);
            EXPECT_NEAR(overlap, slot == first ? 0. : 1., 1e-12);
        }
    }
}
