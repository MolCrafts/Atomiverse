#include "atomiverse/cpu/scf/orbital_projection.h"
#include "cpu/scf/mean_field_helpers.h"
#include "support/reference.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;

// PySCF 2.15.1, neutral singlet water in Å, 6-31G Cartesian with
// NORMALIZE_GTO=False to normalized spherical def2-SVP. RHF conv_tol=1e-11,
// conv_tol_grad=1e-8. Row-major mo_coeff[:,mo_occ>0], intor_cross('int1e_ovlp',
// target,source), target.get_ovlp, project_mo_nr2nr and AO occupied projector.
struct WaterPin
{
    xt::xtensor<double, 2> coefficients;
    xt::xtensor<double, 2> overlap;
    xt::xtensor<double, 2> metric;
    xt::xtensor<double, 2> projected;
    xt::xtensor<double, 2> projector;

    void read(atv_test::Reference& in) { in(coefficients, overlap, metric, projected, projector); }
};

struct WaterPair
{
    cpu::Frame source = atv_test::scf::make_water();
    cpu::Frame target = atv_test::scf::make_water();
    explicit WaterPair(bool near)
    {
        source.span(kAtom_x)[1] = .9572;
        source.span(kAtom_x)[2] = -.239;
        source.span(kAtom_y)[2] = .927;
        source.span(kAtom_z)[1] = source.span(kAtom_z)[2] = 0.;
        target.span(kAtom_x)[0] = .012;
        target.span(kAtom_y)[0] = -.018;
        target.span(kAtom_z)[0] = .033;
        target.span(kAtom_x)[1] = .973;
        target.span(kAtom_y)[1] = .031;
        target.span(kAtom_z)[1] = -.022;
        target.span(kAtom_x)[2] = near ? .97301 : -.211;
        target.span(kAtom_y)[2] = near ? .031 : .946;
        target.span(kAtom_z)[2] = near ? -.022 : .059;
    }
};

TEST(OrbitalProjection, CrossOverlapMatchesMixedAngularIntegralsInBothDirections)
{
    atv_test::Reference pins("hf_ao_cross_overlap");
    const OrbitalProjection forward(BasisSet::Pople631G, BasisSet::Def2SVP);
    const OrbitalProjection reverse(BasisSet::Def2SVP, BasisSet::Pople631G);
    for (bool near : {false, true})
    {
        WaterPair pair(near);
        WaterPin pin;
        pins(pin);
        const auto& t = pin.overlap;
        const auto ab = forward.cross_overlap(pair.source, pair.target);
        const auto ba = reverse.cross_overlap(pair.target, pair.source);
        ASSERT_EQ(ab.shape(), t.shape());
        ASSERT_EQ(ba.shape(0), t.shape(1));
        ASSERT_EQ(ba.shape(1), t.shape(0));
        for (size_t i = 0; i < t.shape(0); ++i)
        {
            for (size_t j = 0; j < t.shape(1); ++j)
            {
                EXPECT_NEAR(ab(i, j), t(i, j), 1e-9);
                EXPECT_NEAR(ba(j, i), t(i, j), 1e-9);
            }
        }
    }
}

TEST(OrbitalProjection, ProjectMatchesRawCoefficientsWithAndWithoutRankLoss)
{
    atv_test::Reference pins("hf_ao_cross_overlap");
    const OrbitalProjection transfer(BasisSet::Pople631G, BasisSet::Def2SVP);
    for (bool near : {false, true})
    {
        WaterPair pair(near);
        WaterPin pin;
        pins(pin);
        const auto& y = pin.projected;
        const auto result = transfer.project(pair.source, pair.target, RealMatrix(pin.coefficients));
        EXPECT_EQ(result.target_rank, near ? 19 : 24);
        EXPECT_EQ(result.projected_rank, 5);
        ASSERT_EQ(result.coefficients.shape(), y.shape());
        for (size_t i = 0; i < y.shape(0); ++i)
        {
            for (size_t j = 0; j < y.shape(1); ++j)
                EXPECT_NEAR(result.coefficients(i, j), y(i, j), 1e-8);
        }
    }
}
} // namespace
