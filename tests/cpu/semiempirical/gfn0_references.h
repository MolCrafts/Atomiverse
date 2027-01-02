/// @file tests/cpu/semiempirical/gfn0_references.h
/// @brief Molecular GFN0 reference cases shared by the two backends.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <gtest/gtest.h>
#include <initializer_list>
#include <numeric>

namespace atv_test::semiempirical
{
struct Gfn0Atom
{
    int number;
    double xyz[3], charge, gradient[3];
};

// xtb 6.8.0 mol.xyz --gfn 0 --chrg Q --uhf 0 --acc 1.0 --grad --json.
// XYZ [A], TOTAL ENERGY [Eh], xtbout.json partial charges [e], gradient
// file [Eh/Bohr]. All occupied levels doubly filled at 300 K.
// formamide_gfn0_offeq_grad, including -0.024625101177 Eh of short-range correction.
inline constexpr double kFormamideEnergy = -9.981047570876;
inline constexpr std::initializer_list<Gfn0Atom> kFormamide = {
    {6, {0.01, 0.02, -0.03}, 0.72139041, {-2.8876981519702E-02, -1.0560476738410E-02, -1.8461066498439E-02}},
    {8, {1.23, 0.03, 0.02}, -0.47056149, {2.7231898984196E-03, 4.1967239337382E-03, 8.9341325611376E-03}},
    {7, {-0.65, 1.19, 0.04}, -1.23218023, {-2.2995788537880E-03, 2.1118113793939E-02, 8.0284140599141E-03}},
    {1, {-0.52, -0.93, 0.05}, 0.03062679, {1.1757944082767E-02, -6.4409386235659E-03, 3.9827315582854E-03}},
    {1, {-0.1, 2.02, -0.12}, 0.49682307, {1.0072485771231E-02, 3.6461938630276E-03, -4.3197905995576E-03}},
    {1, {-1.64, 1.17, 0.11}, 0.45390145, {6.6229406210723E-03, -1.1959616228729E-02, 1.8355789186598E-03}},
};

template <class Check>
void gfn0_references(Check check)
{
    // ch3oh_gfn0
    check(0, -7.597234517339,
          {
              {6, {0., 0., 0.}, -0.06759133, {-1.1825709558918E-02, 6.4271543142364E-04, -8.0161140492515E-03}},
              {8, {1.427, 0., 0.}, -0.51066025, {2.7824032197326E-03, 2.4838605185025E-03, 6.0689717108154E-03}},
              {1, {-0.3639, 1.0297, 0.}, 0.09657212, {3.1652295623432E-03, -2.1732890145734E-03, -1.1797387322935E-04}},
              {1,
               {-0.3639, -0.51485, 0.89175},
               0.07554725,
               {5.0787123426484E-03, 4.1544533058924E-04, 3.4597979960685E-04}},
              {1,
               {-0.3639, -0.51485, -0.89175},
               0.11082079,
               {-3.0414652093435E-03, -1.9966787210999E-04, 4.0967823399733E-04}},
              {1, {1.7505, 0., 0.9059}, 0.29531141, {3.8408296435376E-03, -1.1690643938320E-03, 1.3094581780612E-03}},
          });
    // h2o_gfn0_offeq_grad
    check(0, -4.366816418333,
          {
              {8, {0., 0., 0.}, -0.70179664, {-3.4755571770244E-04, -9.4450117553080E-04, 1.8714314384957E-17}},
              {1, {0.96, 0., 0.}, 0.35099242, {-3.8500912998118E-03, 3.4420766736799E-03, -5.7956566084642E-17}},
              {1, {-0.24, 0.93, 0.}, 0.35080422, {4.1976470175142E-03, -2.4975754981491E-03, 3.9242251699685E-17}},
          });
    // nh3_gfn0_offeq_grad
    check(0, -4.573133309834,
          {
              {7, {0.02, -0.03, 0.32}, -1.36874754, {-1.1132095957432E-02, -5.9945469320883E-02, -1.4581968413813E-03}},
              {1, {0.96, 0.04, -0.07}, 0.45397689, {5.9181906431321E-03, 3.3654191744453E-03, -3.0890600472250E-03}},
              {1, {-0.49, 0.84, 0.01}, 0.43346789, {-1.2665011171094E-02, 2.3548063068473E-02, -1.0034138109156E-02}},
              {1, {-0.45, -0.8, -0.03}, 0.48130276, {1.7878916485394E-02, 3.3031987077964E-02, 1.4581394997762E-02}},
          });
    check(0, kFormamideEnergy, kFormamide);
    // nh4_gfn0_grad
    check(1, -3.343754380338,
          {
              {7, {0.01, -0.01, 0.02}, -1.58626790, {7.9673612188128E-03, -1.5421778466647E-02, 1.7751118352290E-02}},
              {1, {0.62, 0.6, 0.57}, 0.64566615, {-4.8273069717218E-03, -7.8293105251611E-04, -9.6824977457909E-03}},
              {1, {0.59, -0.58, -0.61}, 0.64752277, {-1.1140124124142E-03, 6.0252536739877E-03, -1.9396064700141E-04}},
              {1, {-0.57, 0.63, -0.58}, 0.62836537, {-1.4746456803839E-03, 8.6258411016432E-03, -5.9483037509547E-03}},
              {1, {-0.6, -0.59, 0.61}, 0.66471360, {-5.5139615429286E-04, 1.5536147435327E-03, -1.9263562085427E-03}},
          });
}

inline ATV::cpu::Frame gfn0_frame(std::initializer_list<Gfn0Atom> atoms)
{
    using namespace ATV;
    cpu::Frame f(static_cast<int>(atoms.size()));
    f.box = cpu::Box::cubic(50.);
    int i = 0;
    for (const auto& a : atoms)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = a.number;
        f.span(kAtom_mass)[i] = a.number == 1 ? 1.008 : 2. * a.number;
        int k = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            f.span(key)[i] = a.xyz[k++];
        ++i;
    }
    return f;
}

inline void check_gfn0(const ATV::cpu::Frame& f, int charge, double energy, std::initializer_list<Gfn0Atom> atoms)
{
    using namespace ATV;
    SCOPED_TRACE(energy);
    EXPECT_NEAR(f.meta.get(kEnergy), energy * units::kHartreeInEv, 1.e-3);
    const auto q = f.span(kAtom_charge);
    EXPECT_NEAR(std::accumulate(q.data(), q.data() + f.nlocal(), 0.), charge, 1.e-10);
    int i = 0;
    for (const auto& a : atoms)
        EXPECT_NEAR(q[i++], a.charge, 1.e-7);
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = f.span(key);
        EXPECT_NEAR(std::accumulate(force.data(), force.data() + f.nlocal(), 0.), 0., 1.e-9);
        i = 0;
        for (const auto& a : atoms)
            EXPECT_NEAR(force[i++], -a.gradient[axis] * 27.211386245988 / 0.52917726, 1.e-4);
        ++axis;
    }
}
} // namespace atv_test::semiempirical
