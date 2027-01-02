/// @file integration/nddo_density.cpp
/// @brief Accepted molecular AO densities after energy and force evaluations.
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{

void check_density(const std::vector<double>& packed, const std::vector<double>& reference, int n, int electrons)
{
    ASSERT_EQ(packed.size(), reference.size());
    const auto dim = static_cast<std::size_t>(n);
    auto dense = cpu::linalg::RealMatrix::from_shape({dim, dim});
    NDDOMatrixBuilder{}.packed_to_dense(packed, n, dense);
    double trace = 0;
    std::size_t k = 0;
    for (int i = 0; i < n; ++i)
    {
        trace += dense(i, i);
        for (int j = 0; j <= i; ++j)
        {
            EXPECT_NEAR(dense(i, j), reference[k], 1e-4) << i << ", " << j;
            EXPECT_NEAR(dense(i, j), dense(j, i), 1e-8);
            ++k;
        }
    }
    EXPECT_NEAR(trace, electrons, 1e-8);
}

} // namespace

// OpenMOPAC 23.2.5, b8e7e3a61c:tools/tb_oracle/inputs/mopac/.
// Z and xyz [A] from inputs/<name>.mop, packed P from outputs/<name>.aux.txt.
// live-23.2.5/{am1,rm1}-water and mndo-pm3-23.2.5/{mndo,pm3}-water
// lines 76-86 (total), uhf-23.2.5/ch3 lines 91-112 (alpha and beta).
TEST(NddoDensity, CalcEnergyAndForcesMatchMolecularDensities)
{
    atv_test::Reference in("nddo_orbitals");
    const auto check = [&](auto&& method) {
        SCOPED_TRACE(method.name());
        std::vector<int> z;
        std::vector<double> xyz;
        in(z, xyz);
        ASSERT_EQ(xyz.size(), 3 * z.size());
        cpu::Frame frame(static_cast<int>(z.size()));
        for (std::size_t i = 0; i < z.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = z[i];
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[3 * i]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[3 * i + 1]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[3 * i + 2]);
        }
        std::vector<double> total;
        std::vector<double> alpha;
        std::vector<double> beta;
        std::vector<double> levels;
        std::vector<double> occupations;
        double gap = 0;
        in(total, levels, occupations, gap);
        const bool radical = method.multiplicity() == 2;
        if (radical)
        {
            alpha = total;
            in(beta, levels, occupations, gap);
            ASSERT_EQ(total.size(), beta.size());
            for (std::size_t i = 0; i < total.size(); ++i)
                total[i] += beta[i];
        }
        for (bool forces : {false, true})
        {
            SCOPED_TRACE(forces);
            const auto& result = forces ? method.calc_forces(frame) : method.calc_energy(frame);
            ASSERT_TRUE(result.converged);
            check_density(result.packed_density, total, radical ? 7 : 6, radical ? 7 : 8);
            if (radical)
            {
                check_density(result.packed_alpha_density, alpha, 7, 4);
                check_density(result.packed_beta_density, beta, 7, 3);
            }
            else
            {
                EXPECT_TRUE(result.packed_alpha_density.empty());
                EXPECT_TRUE(result.packed_beta_density.empty());
            }
        }
    };
    check(AM1{});
    check(RM1{});
    check(MNDO{});
    check(PM3{});
    check(AM1{0, 2});
}
