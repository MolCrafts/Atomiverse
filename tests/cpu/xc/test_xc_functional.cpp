/// @file tests/cpu/xc/test_xc_functional.cpp
/// @brief Unit tests of cpu/xc/xc_functional.h: the functional metadata
///        (`is_gga`, `hybrid_exchange_fraction`, `hybrid_pt2_fraction`,
///        `rsh_exchange_params`, `is_pbe_family`, `pbe_parameters`), the
///        point kernel `evaluate_xc` for LSDA, the PBE family, optB88-vdW,
///        GTH Padé and CAM-B3LYP, and the batch provider `BuiltinXc`.
///
/// Every functional is pinned against libxc values (`kLibxc`), CAM-B3LYP also
/// at the extremes of `oracle/cam_extremes.h`; the Padé value is the GTH [3/4]
/// formula (PRB 54, 1703 (1996)).
/// The live libxc comparison is the opt-in `oracle/test_xc_functional.cpp`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"
#include "oracle/cam_b3lyp_pins.h"
#include "oracle/cam_extremes.h"
#include "oracle/libxc_parity_helpers.h"

using namespace ATV::cpu::xc;

namespace
{

constexpr double kPi = std::numbers::pi;

constexpr XCType kAllTypes[] = {XCType::LSDA,   XCType::PADE,    XCType::PZ81,     XCType::PBE,       XCType::PBEsol,
                                XCType::RevPBE, XCType::RPBE,    XCType::BLYP,     XCType::OptB88VdW, XCType::B3LYP,
                                XCType::PBE0,   XCType::PW86PBE, XCType::CAMB3LYP, XCType::SlaterPW92};

// ── Slater exchange (spin-polarized uniform electron gas) ──
// E_x = -C_x_spin ∫ [ρ_α^{4/3} + ρ_β^{4/3}] dτ, C_x_spin = 2^{1/3} (3/4)(3/π)^{1/3}
struct SlaterRef
{
    double energy_density; // energy per volume
    double vrho_a;         // ∂(ε_x ρ)/∂ρ_α = -(4/3) C_x_spin ρ_α^{1/3}
    double vrho_b;

    static SlaterRef compute(double rho_a, double rho_b)
    {
        double Cx = (3.0 / 4.0) * std::cbrt(3.0 / kPi);
        double Cx_spin = std::cbrt(2.0) * Cx;
        double ra43 = std::pow(rho_a, 4.0 / 3.0);
        double rb43 = std::pow(rho_b, 4.0 / 3.0);
        double fx = -Cx_spin * (ra43 + rb43);

        SlaterRef ref{};
        ref.energy_density = fx;
        ref.vrho_a = -(4.0 / 3.0) * Cx_spin * std::cbrt(rho_a);
        ref.vrho_b = -(4.0 / 3.0) * Cx_spin * std::cbrt(rho_b);
        return ref;
    }
};

// PySCF 2.15.1 (dft.libxc.eval_xc, spin = 1, deriv = 1) with libxc 7.1.2.
// Energy per volume, dE/d(rho_a, rho_b), dE/d(sigma_aa, sigma_ab, sigma_bb).
// clang-format off
struct LibxcRow {
    XCType type;
    std::array<double, 6> output[5]; // at kLibxcInputs
};
constexpr std::array<double, 5> kLibxcInputs[] = { // rho_a, rho_b, sigmas
    {0.2, 0.2, 0, 0, 0},
    {0.3, 0.1, 0.2, -0.05, 0.12},
    {0.02, 0.4, 0.003, 0.0005, 0.05},
    {6e-5, 4e-5, 1e-10, 2e-11, 8e-11},
    {50, 30, 900, -100, 400},
};
constexpr LibxcRow kLibxc[] = {
    {XCType::LSDA, { // lda,vwn
        {-0.24330898102354551, -0.79767072206342837, -0.79767072206342837, 0, 0, 0},
        {-0.2535115968850194, -0.88493822037517689, -0.67664090895229601, 0, 0, 0},
        {-0.29697876184429978, -0.51995515556896521, -0.95466675986110205, 0, 0, 0},
        {-4.9695638208952616e-06, -0.065446674109785663, -0.063411391890656074, 0, 0, 0},
        {-266.84120000145248, -4.6754939293835589, -3.9952919812066128, 0, 0, 0},
    }},
    {XCType::PADE, { // lda_xc_teter93
        {-0.24304008496155963, -0.7970622461774135, -0.7970622461774135, 0, 0, 0},
        {-0.25331973334983238, -0.8845429528458677, -0.67642806483034046, 0, 0, 0},
        {-0.29678274630283819, -0.51431804152292571, -0.95450517640586996, 0, 0, 0},
        {-4.9678845228001961e-06, -0.065401896071688309, -0.063529601871779307, 0, 0, 0},
        {-266.93951776755375, -4.6774326505350876, -3.9936263450197216, 0, 0, 0},
    }},
    {XCType::PZ81, { // lda,lda_c_pz
        {-0.24303258776998793, -0.79654892981473435, -0.79654892981473435, 0, 0, 0},
        {-0.25282876621559475, -0.88089411323277866, -0.6796684636178828, 0, 0, 0},
        {-0.29632210316617208, -0.4963504416214829, -0.95378921037368158, 0, 0, 0},
        {-4.965583355776084e-06, -0.065284468117988936, -0.06363180457838849, 0, 0, 0},
        {-266.7593620221719, -4.6708628036293307, -4.0007183311547445, 0, 0, 0},
    }},
    {XCType::SlaterPW92, { // lda,lda_c_pw, libxc 7.2.2
        {-0.24318828480768406, -0.7972617660686411, -0.7972617660686411, 0, 0, 0},
        {-0.25336838752715124, -0.8844220316818867, -0.6764411584487944, 0, 0, 0},
        {-0.29690007811841845, -0.5162417325267197, -0.9546387836987507, 0, 0, 0},
        {-4.968822125657333e-06, -0.06537681415090062, -0.06354790385954126, 0, 0, 0},
        {-266.80124556093233, -4.675090254910581, -3.994715390139513, 0, 0, 0},
    }},
    {XCType::PBE, { // pbe,pbe
        {-0.24318820306205038, -0.79726150964446341, -0.79726150964446341, -0.014369066642821329, 0.028738133285642672, -0.014369066642821329},
        {-0.26088204941202325, -0.87829871945947624, -0.62645407069854719, -0.005084985209468474, 0.021860379730187229, -0.035397749618964601},
        {-0.29813120263125203, -0.48485404989595565, -0.95465676107326736, -0.28058448839466027, 0.02188783424573813, -0.00040205745182484744},
        {-5.0742251236741605e-06, -0.065288912173122118, -0.06204008426607218, -393.59386102737869, 1659.9839530507886, -899.10762570868326},
        {-266.81866106926162, -4.6748811451573564, -3.9942838412696675, -6.1114473312811848e-06, 2.4263562984212208e-05, -2.3911466759659523e-05},
    }},
    {XCType::PBEsol, { // pbesol,pbesol
        {-0.24318820306205038, -0.79726150964446341, -0.79726150964446341, -0.0062564766638337297, 0.019812109923407571, -0.0062564766638337297},
        {-0.25757422677680164, -0.88226734935822992, -0.63781971185513553, -0.0010960038381058069, 0.016170650745328349, -0.023212238315430983},
        {-0.29762458742348502, -0.48373435752259047, -0.95492511769429056, -0.21260017165936551, 0.015418625168041227, 0.0013138254274894937},
        {-5.011406456119926e-06, -0.065558735795640574, -0.062482897090545809, -144.59448609847061, 1182.5033597456129, -534.3273459367432},
        {-266.80931487825592, -4.6750018272497789, -3.9944992855094248, -1.8832631450551663e-06, 1.6755858457556405e-05, -1.1896720117373539e-05},
    }},
    {XCType::RevPBE, { // gga_x_pbe_r,gga_c_pbe
        {-0.24318820306205038, -0.79726150964446341, -0.79726150964446341, -0.014369066642821329, 0.028738133285642672, -0.014369066642821329},
        {-0.26143790895308167, -0.87796722252580617, -0.61003721403995448, -0.0053351352897397161, 0.021860379730187229, -0.042737960320715182},
        {-0.29829111541608461, -0.46449018091407562, -0.95465157421725155, -0.35805959860781422, 0.02188783424573813, -0.00042281960269012139},
        {-5.0878313886179391e-06, -0.065067367566602918, -0.061222671952505497, -461.57114368083592, 1659.9839530507886, -1114.7494076677581},
        {-266.81866281862659, -4.6748810897158624, -3.9942837004675313, -6.1129874231409348e-06, 2.4263562984212208e-05, -2.3916747139349486e-05},
    }},
    {XCType::RPBE, { // gga_x_rpbe,gga_c_pbe
        {-0.24318820306205038, -0.79726150964446341, -0.79726150964446341, -0.014369066642821325, 0.028738133285642672, -0.014369066642821325},
        {-0.26165531614564447, -0.87783125424393915, -0.6041070570126198, -0.0054377773571711793, 0.021860379730187229, -0.045453397845966803},
        {-0.2983480663825947, -0.45911252352101983, -0.95464944017121356, -0.3809598968074232, 0.02188783424573813, -0.00043136212288708356},
        {-5.0932752767064921e-06, -0.06497797577224998, -0.060912359322734526, -489.07298632648065, 1659.9839530507886, -1197.7214651579839},
        {-266.81866353859448, -4.67488106689843, -3.994283642519787, -6.1136212623441008e-06, 2.4263562984212208e-05, -2.3918920308434424e-05},
    }},
    {XCType::BLYP, { // b88,lyp
        {-0.23460640670102728, -0.77347180259764836, -0.77347180259764836, -0.033980292928252026, 0.002260126793073791, -0.033980292928252026},
        {-0.25493881277792968, -0.84099808286304834, -0.61564423213774622, -0.019155039681263052, 0.0064899264273355906, -0.038522898528553562},
        {-0.28578334052459831, -0.50401938872415641, -0.91465004449312781, -0.29983600770869012, 0.015008049971203323, -0.014459013821329417},
        {-4.3293102286771737e-06, -0.05158197498889168, -0.049014945653853191, -1245.7528545305734, 19.061980106969763, -1698.9502794196512},
        {-262.9840980253116, -4.6207589827520676, -3.9350784217156507, -2.296845069137486e-05, 5.0989923673534219e-07, -4.3927797194944194e-05},
    }},
    {XCType::OptB88VdW, { // The published formulas in 40 digits with the
        // parameters of gga_x_optb88_vdw and lda_c_pw. The same script gives the
        // library values for gga_x_b88 with any parameters plus lda_c_pw_mod.
        {-0.24318828480768411, -0.79726176606864115, -0.79726176606864115, -0.028801631356707885, 0, -0.028801631356707885},
        {-0.26237619917014181, -0.87226529837678624, -0.63236610296180272, -0.014598828897887377, 0, -0.038371559329198345},
        {-0.29855092309356305, -0.48395357491688445, -0.95280055168231877, -0.26178691705801527, 0, -0.011159154418736477},
        {-5.2278787644991962e-06, -0.063430911523595156, -0.060691301603681339, -1027.6215997046369, 0, -1417.4750300342501},
        {-266.83213406866969, -4.6746521599961722, -3.9940749967404407, -1.8265249752618018e-05, 0, -3.6060586190138705e-05},
    }},
    {XCType::B3LYP, { // b3lypg
        {-0.19421851894030867, -0.63681181660843389, -0.63681181660843389, -0.024292182732665188, 0.0018307027023897707, -0.024292182732665184},
        {-0.20907959836151077, -0.68789573749540223, -0.52128428021302542, -0.013892917770818487, 0.005256840406141829, -0.027051104361789268},
        {-0.2333857632903022, -0.44242981066008602, -0.74352592381200344, -0.21478480161928437, 0.012156520476674693, -0.010461754460020862},
        {-3.9469119227432749e-06, -0.047122236512788913, -0.045968796316464784, -896.17356072695395, 15.440203886645509, -1222.1703825379275},
        {-212.41253637698154, -3.7204720759560392, -3.1809284647914624, -1.6555068090234528e-05, 4.1301838175562722e-07, -3.1535746913631708e-05},
    }},
    {XCType::PBE0, { // pbe0
        {-0.18877072788308324, -0.615869925714573, -0.615869925714573, -0.0071845333214106636, 0.028738133285642672, -0.0071845333214106636},
        {-0.20080867653468937, -0.6741368298067929, -0.49637735297880803, -0.0010811914408279527, 0.021860379730187229, -0.023815764747950045},
        {-0.22784573292250107, -0.40856983822258242, -0.72658921253657827, -0.20770238701527793, 0.02188783424573813, 0.0024344361918486306},
        {-4.1352525939111257e-06, -0.053770378995216736, -0.05236357557306251, -87.697401639185387, 1659.9839530507886, -466.83272515016381},
        {-202.27467562870598, -3.5322952171507258, -3.0306573951502864, -1.5506401254343625e-06, 2.4263562984212208e-05, -1.4900654696718117e-05},
    }},
    {XCType::PW86PBE, { // gga_x_pw86,gga_c_pbe
        {-0.24318820306205038, -0.79726150964446341, -0.79726150964446341, 0.0030578805100051603, 0.028738133285642672, 0.0030578805100051603},
        {-0.26126616608968983, -0.8749871338754559, -0.6296492436866763, -0.0044507316021999178, 0.021860379730187229, -0.04016144504758485},
        {-0.29797729584423938, -0.50156046832427803, -0.95558232706574908, -0.26698460117793016, 0.02188783424573813, 0.0056036779269915005},
        {-5.122787126627086e-06, -0.063451129682146917, -0.061422820782321592, -875.30863514538726, 1659.9839530507886, -1233.0899053069702},
        {-266.80003335776712, -4.6751442590750907, -3.9946663319261617, 4.8857407377641605e-06, 2.4263562984212208e-05, -2.2794859392391359e-06},
    }},
};
// clang-format on

} // namespace

// ═════════════════════════════════════════════════════════════════════════
// Functional metadata
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, IsGgaHoldsForGradientDependentFunctionals)
{
    for (const auto type :
         {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE, XCType::OptB88VdW, XCType::CAMB3LYP})
    {
        EXPECT_TRUE(is_gga(type)) << static_cast<int>(type);
    }
}

TEST(XcFunctional, HybridExchangeFractionReturnsExactExchangeAdmixture)
{
    for (const auto type : {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE, XCType::OptB88VdW,
                            XCType::PW92, XCType::SlaterPW92})
    {
        EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(type), 0.0) << static_cast<int>(type);
    }
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::B3LYP), 0.20);
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::PBE0), 0.25);
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::CAMB3LYP), 0.19);
}

TEST(XcFunctional, HybridPt2FractionIsZeroForNonDoubleHybrids)
{
    for (const auto type : {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE, XCType::OptB88VdW,
                            XCType::CAMB3LYP, XCType::PW92, XCType::SlaterPW92})
    {
        EXPECT_DOUBLE_EQ(hybrid_pt2_fraction(type), 0.0) << static_cast<int>(type);
    }
}

TEST(XcFunctional, RshExchangeParamsReturnsYanaiSetForCamB3lyp)
{
    const auto p = rsh_exchange_params(XCType::CAMB3LYP);
    EXPECT_DOUBLE_EQ(p.alpha, 0.19);
    EXPECT_DOUBLE_EQ(p.beta, 0.46);
    EXPECT_DOUBLE_EQ(p.mu, 0.33);
}

TEST(XcFunctional, RshExchangeParamsIsZeroForPureFunctionals)
{
    for (auto t : {XCType::LSDA, XCType::PBE, XCType::BLYP})
    {
        const auto p = rsh_exchange_params(t);
        EXPECT_DOUBLE_EQ(p.alpha, 0.0) << static_cast<int>(t);
        EXPECT_DOUBLE_EQ(p.beta, 0.0) << static_cast<int>(t);
        EXPECT_DOUBLE_EQ(p.mu, 0.0) << static_cast<int>(t);
    }
}

TEST(XcFunctional, RshExchangeParamsPreservesGlobalHybridExchange)
{
    for (const auto& [type, alpha] : {std::pair{XCType::B3LYP, 0.20}, std::pair{XCType::PBE0, 0.25}})
    {
        SCOPED_TRACE(static_cast<int>(type));
        const auto p = rsh_exchange_params(type);
        EXPECT_DOUBLE_EQ(p.alpha, alpha);
        EXPECT_DOUBLE_EQ(p.beta, 0.0);
        EXPECT_DOUBLE_EQ(p.mu, 0.0);
    }
}

TEST(XcFunctional, IsPbeFamilyRejectsOtherFunctionals)
{
    // A hybrid's semi-local PBE contribution is not the complete hybrid.
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::BLYP, XCType::PBE0, XCType::Custom, static_cast<XCType>(-1)})
    {
        EXPECT_FALSE(is_pbe_family(type)) << static_cast<int>(type);
    }
}

TEST(XcFunctional, PbeParametersRejectsOtherFunctionals)
{
    // Device PBE-family admission must never silently accept a hybrid as pure PBE.
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::BLYP, XCType::PBE0, XCType::Custom, static_cast<XCType>(-1)})
    {
        EXPECT_THROW((void)pbe_parameters(type), std::invalid_argument) << static_cast<int>(type);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: density cutoff (all functionals)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcReturnsZeroBelowDensityCutoff)
{
    // Below ρ_min = 1e-12, all outputs are zero.
    for (const auto type : {XCType::LSDA, XCType::PADE, XCType::PZ81})
    {
        auto out = evaluate_xc(type, 1e-14, 1e-14);
        EXPECT_EQ(out.energy_density, 0.0) << static_cast<int>(type);
        EXPECT_EQ(out.vrho_alpha, 0.0) << static_cast<int>(type);
        EXPECT_EQ(out.vrho_beta, 0.0) << static_cast<int>(type);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: every functional
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcMatchesLibxc)
{
    for (const auto& row : kLibxc)
    {
        for (std::size_t k = 0; k < std::size(kLibxcInputs); ++k)
        {
            const auto& x = kLibxcInputs[k];
            SCOPED_TRACE(::testing::Message()
                         << "functional " << static_cast<int>(row.type) << " input " << ::testing::PrintToString(x));
            auto pin = row.output[k];
            const auto out = evaluate_xc(row.type, x[0], x[1], x[2], x[3], x[4]);
            // PW86 exchange drops its gradient correction below a gradient of
            // 1e-10, and with it dE/dsigma, which libxc keeps finite there.
            if (row.type == XCType::PW86PBE && x[2] == 0)
            {
                pin[3] = out.vsigma_aa;
                pin[5] = out.vsigma_bb;
            }
            atv_test::xc::compare_pin(out, pin, "libxc", x[0] + x[1]);
        }
    }
}

TEST(XcFunctional, EvaluateXcDerivativesMatchFiniteDifference)
{
    for (const auto type : kAllTypes)
    {
        for (const auto& x : kLibxcInputs)
        {
            const auto out = evaluate_xc(type, x[0], x[1], x[2], x[3], x[4]);
            const std::array<double, 5> derivative = {out.vrho_alpha, out.vrho_beta, out.vsigma_aa, out.vsigma_ab,
                                                      out.vsigma_bb};
            for (std::size_t k = 0; k < x.size(); ++k)
            {
                if (x[k] == 0)
                    continue;
                const double h = std::abs(x[k]) * 1e-5;
                const auto energy = [&](double shift) {
                    auto y = x;
                    y[k] += shift;
                    return evaluate_xc(type, y[0], y[1], y[2], y[3], y[4]).energy_density;
                };
                EXPECT_NEAR((energy(h) - energy(-h)) / (2 * h), derivative[k],
                            2e-7 * std::max(1.0, std::abs(derivative[k])))
                    << "functional " << static_cast<int>(type) << " rho_a " << x[0] << " variable " << k;
            }
        }
    }
}

TEST(XcFunctional, EvaluateXcSwapsSpinChannels)
{
    const auto expect_swapped = [](XCType type, const std::array<double, 5>& x) {
        const auto a = evaluate_xc(type, x[0], x[1], x[2], x[3], x[4]);
        const auto b = evaluate_xc(type, x[1], x[0], x[4], x[3], x[2]);
        const std::array first = {a.energy_density, a.vrho_alpha, a.vrho_beta, a.vsigma_aa, a.vsigma_ab, a.vsigma_bb};
        const std::array swapped = {b.energy_density, b.vrho_beta, b.vrho_alpha, b.vsigma_bb, b.vsigma_ab, b.vsigma_aa};
        for (std::size_t k = 0; k < first.size(); ++k)
        {
            EXPECT_NEAR(first[k], swapped[k], 1e-12 * std::max(1.0, std::abs(first[k])))
                << "functional " << static_cast<int>(type) << " input " << ::testing::PrintToString(x) << " channel "
                << k;
        }
    };
    for (const auto type : kAllTypes)
    {
        for (const auto& x : kLibxcInputs)
            expect_swapped(type, x);
        for (double b : {0.0, 5e-11}) // empty and nearly empty spin channel
            expect_swapped(type, {0.3, b, 0.11, 0, b * b});
    }
    for (const auto& p : cam_extremes::points)
        expect_swapped(XCType::CAMB3LYP, p.input);
}

TEST(XcFunctional, EvaluateXcStaysFiniteAcrossDensities)
{
    for (const auto type : kAllTypes)
    {
        for (double rho : {1e-11, 1e-6, 1e-3, 0.1, 1.0, 10.0, 1e3})
        {
            for (double b : {rho, 0.0})
            {
                const auto p = evaluate_xc(type, rho, b, 0.1 * rho * rho, 0, 0.1 * b * b);
                for (double x : {p.energy_density, p.vrho_alpha, p.vrho_beta, p.vsigma_aa, p.vsigma_ab, p.vsigma_bb})
                {
                    EXPECT_TRUE(std::isfinite(x))
                        << "functional " << static_cast<int>(type) << " rho_a " << rho << " rho_b " << b;
                }
            }
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: single functionals
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPz81UsesOriginalFitsAndFiniteSpinLimits)
{
    constexpr auto type = XCType::PZ81;
    EXPECT_FALSE(is_gga(type));
    EXPECT_EQ(hybrid_exchange_fraction(type), 0);
    EXPECT_EQ(hybrid_pt2_fraction(type), 0);
    // Original PZ81 Table XII. The rational fit includes r_s = 1.
    for (double r : {.5, 1., 2.})
    {
        const double n = .75 / std::acos(-1.) / (r * r * r);
        const double ex = -.75 * std::cbrt(3 * n / std::acos(-1.));
        const double p = r < 1 ? (.0311 + .002 * r) * std::log(r) - .048 - .0116 * r
                               : -.1423 / (1 + 1.0529 * std::sqrt(r) + .3334 * r);
        const double q = r < 1 ? (.01555 + .0007 * r) * std::log(r) - .0269 - .0048 * r
                               : -.0843 / (1 + 1.3981 * std::sqrt(r) + .2611 * r);
        const auto closed = evaluate_xc(type, n / 2, n / 2);
        EXPECT_NEAR(closed.energy_density / n, ex + p, 1e-14);
        EXPECT_EQ(closed.vrho_alpha, closed.vrho_beta);
        const auto edge = evaluate_xc(type, n, 0);
        EXPECT_NEAR(edge.energy_density / n, std::cbrt(2.) * ex + q, 1e-14);
        EXPECT_NEAR(edge.vrho_alpha - edge.vrho_beta, 4. / 3 * std::cbrt(2.) * (ex + (q - p) / (std::cbrt(2.) - 1)),
                    1e-13);
        for (double b : {0., 1e-20 * n, .3 * n})
        {
            const auto up = evaluate_xc(type, n - b, b);
            const auto down = evaluate_xc(type, b, n - b);
            EXPECT_EQ(up.energy_density, down.energy_density);
            EXPECT_EQ(up.vrho_alpha, down.vrho_beta);
            EXPECT_EQ(up.vrho_beta, down.vrho_alpha);
            if (b < 1e-19 * n)
            {
                EXPECT_NEAR(up.vrho_beta, edge.vrho_beta, 1e-6);
            }
            if (r != 1)
            {
                const double h = n * 1e-5;
                EXPECT_NEAR(
                    up.vrho_alpha,
                    (evaluate_xc(type, n - b + h, b).energy_density - evaluate_xc(type, n - b - h, b).energy_density) /
                        (2 * h),
                    1e-9);
            }
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: PBE family and optB88-vdW
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPbeSelectsActiveSideAtDensityCutoffs)
{
    for (double a : {0., std::nextafter(1e-12, 0.)})
    {
        const auto p = evaluate_xc(XCType::PBE, a, 0., .02, 0., 0.);
        for (double x : {p.energy_density, p.vrho_alpha, p.vrho_beta, p.vsigma_aa, p.vsigma_ab, p.vsigma_bb})
            EXPECT_EQ(x, 0.);
    }
    EXPECT_LT(evaluate_xc(XCType::PBE, 1e-12, 0.).energy_density, 0.);
    for (double b : {0., std::nextafter(5e-13, 0.), 5e-13, std::nextafter(5e-13, 1.)})
    {
        const auto p = evaluate_xc(XCType::PBE, .2, b, .02, 0., 0.);
        const auto q = evaluate_xc(XCType::PBE, b, .2, 0., 0., .02);
        EXPECT_NEAR(p.energy_density, q.energy_density, 1e-12);
        EXPECT_NEAR(p.vrho_alpha, q.vrho_beta, 1e-12);
        EXPECT_NEAR(p.vrho_beta, q.vrho_alpha, 1e-12);
        EXPECT_NEAR(p.vsigma_aa, q.vsigma_bb, 1e-12);
        EXPECT_NEAR(p.vsigma_ab, q.vsigma_ab, 1e-12);
        EXPECT_DOUBLE_EQ(p.vsigma_bb, q.vsigma_aa);
        // Correlation depends only on aa + 2 ab + bb.
        if (b < 5e-13)
        {
            EXPECT_EQ(p.vsigma_bb, .5 * p.vsigma_ab);
        }
        else
        {
            EXPECT_LT(p.vsigma_bb, 0.);
        }
    }
}

TEST(XcFunctional, EvaluateXcUsesQePw92OnlyOnRequest)
{
    // QE 7.6 XClib pw(rs=2, iflag=1), Ha per electron.
    constexpr double rho = 3.0 / (32.0 * kPi);
    const auto exchange = SlaterRef::compute(rho / 2, rho / 2);
    const auto qe = evaluate_xc(XCType::PBE, rho / 2, rho / 2, 0, 0, 0, true);
    EXPECT_NEAR((qe.energy_density - exchange.energy_density) / rho, -0.044759590030785945, 1e-12);
    constexpr auto analytic = ATV::electronic::PbeEndpoint::LowDensity;
    EXPECT_EQ(evaluate_xc(XCType::PBE, rho, 0, 0, 0, 0, true, analytic).vrho_beta,
              evaluate_xc(XCType::PBE, rho, 0, 0, 0, 0, false, analytic).vrho_beta);
    const auto native = evaluate_xc(XCType::PBE, rho / 2, rho / 2);
    EXPECT_GT(std::abs(qe.energy_density - native.energy_density), 1e-10);
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: GTH Padé LDA
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPadeEnergyMatchesPadeFormula)
{
    // Unpolarized rho=1 => x=0 => paramagnetic coefficients only.
    const double rs = std::cbrt(3.0 / (4.0 * M_PI)); // rho_total = 1
    const double a0 = 0.4581652932831429;
    const double a1 = 0.2217058676663745e+1;
    const double a2 = 0.7405551735357053;
    const double a3 = 0.1968227878617998e-1;
    const double b1 = 1.0;
    const double b2 = 0.4504130959426697e+1;
    const double b3 = 0.1110667363742916e+1;
    const double b4 = 0.2359291751427506e-1;
    const double p = a0 + (a1 + (a2 + a3 * rs) * rs) * rs;
    const double q = (b1 + (b2 + (b3 + b4 * rs) * rs) * rs) * rs;
    const double expected = -p / q;

    EXPECT_NEAR(evaluate_xc(XCType::PADE, 0.5, 0.5).energy_density, expected, 1e-12);
    // Coarse literal guard so a shared constant error is still caught.
    EXPECT_NEAR(evaluate_xc(XCType::PADE, 0.5, 0.5).energy_density, -0.8097, 2e-3);
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: CAM-B3LYP (pins: PySCF / libxc ID 433, oracle/cam_b3lyp_pins.h)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcCamB3lypMatchesLibxcPins)
{
    // Independent reference for the normal domain.
    for (const auto& [x, pin] : cam_b3lyp_pin::points)
    {
        atv_test::xc::compare_pin(evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]), pin, "historical CAM",
                                  x[0] + x[1]);
    }
    for (const auto& p : cam_extremes::points)
    {
        const auto& x = p.input;
        SCOPED_TRACE(::testing::PrintToString(x));
        atv_test::xc::compare_pin(evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]), p.cam, "CAM",
                                  x[0] + x[1]);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// BuiltinXc
// ═════════════════════════════════════════════════════════════════════════

TEST(BuiltinXc, EvaluateBatchM062XMatchesSpinAndRestrictedPartials)
{
    using namespace ATV::electronic;
    const BuiltinXc functional(XCType::M062X);
    // PySCF 2.15.1, Libxc 7.2.2, eval_xc("450,236", deriv=1). Input rows
    // (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b) in au.
    // Output rho*eps, vrho, vsigma, vtau. Restricted partials are pulled
    // back through the total density, gradient product and kinetic density.
    const auto check = [&](XcSpin spin, std::array<double, 7> input, std::array<double, 8> expected) {
        auto col = [&](int i) { return std::span(input.data() + i, 1); };
        XcBatch batch{spin, col(0), col(1), col(2), col(3), col(4), col(5), col(6)};
        std::array<double, 8> actual{};
        auto lane = [&](int i) { return std::span(actual.data() + i, 1); };
        XcOutput output{lane(0), lane(1), lane(2), lane(3), lane(4), lane(5), lane(6), lane(7)};
        functional.evaluate(batch, XcOrder::Energy, output);
        EXPECT_NEAR(actual[0], expected[0], 1e-12);
        for (std::size_t j = 1; j < actual.size(); ++j)
            EXPECT_EQ(actual[j], 0);
        functional.evaluate(batch, XcOrder::First, output);
        for (std::size_t j = 0; j < actual.size(); ++j)
            EXPECT_NEAR(actual[j], expected[j], 1e-12 * std::max(1.0, std::abs(expected[j]))) << "component " << j;
        return actual;
    };
    check(XcSpin::Restricted, {0.37, 0.37, 0.0281, 0.0281, 0.0281, 0.28, 0.28},
          {-0.2128796229818306, -0.3013653969008425, -0.3013653969008425, 0.0068375730676098374, 0.013675146135219675,
           0.0068375730676098374, -0.058541857379626076, -0.058541857379626076});
    check(XcSpin::Collinear, {0.37, 0.19, 0.0281, -0.0107, 0.0134, 0.28, 0.13},
          {-0.15151821737540463, -0.26117459754369965, -0.27769980078580514, 0.011602064470476986, 0,
           0.03139208361926617, -0.06584446177414305, -0.08619505133643326});
    check(XcSpin::Collinear, {0.19, 0.37, 0.0134, -0.0107, 0.0281, 0.13, 0.28},
          {-0.15151821737540463, -0.27769980078580514, -0.26117459754369965, 0.03139208361926617, 0,
           0.011602064470476986, -0.08619505133643326, -0.06584446177414305});
    check(XcSpin::Collinear, {0.2, 0.1, 0, 0, 0, 0.1, 0.05},
          {-0.06846422736206315, -0.21013809288030832, -0.2522635649991581, 0.054464138586375166, 0, 0.2517129786888156,
           -0.08495902319657475, -0.08680840527708367});
    // Nonzero minority spin (rho, grad, tau) = (n, (n/2, 0, 0), n/2).
    // The opposite-spin PW92 difference enters the large sigma partial.
    check(XcSpin::Collinear, {0.37, 1e-5, 0.0281, 7e-7, 2.5e-11, 0.28, 5e-6},
          {-0.08166386167068634, -0.19898146839121142, -2.455982108911602, 0.009058969186755094, 0, 259137.94506934224,
           -0.07968576749509271, -0.05999490120726182});
    check(XcSpin::Collinear, {1e-6, 0.37, 2.5e-13, 7e-8, 0.0281, 5e-7, 0.28},
          {-0.08165580178861552, -1.27567567512976, -0.19897844923260616, 2497553.915443008, 0, 0.009058802472436338,
           0.0015061035308858858, -0.07968576673313027});
    check(XcSpin::Collinear, {0.37, 1e-8, 0.0281, 7e-10, 2.5e-17, 0.28, 5e-9},
          {-0.08165619462053582, -0.19897861685368098, 1.082045645632221, 0.0090587989358272, 0, 19045449.538842455,
           -0.07968576673683014, 8.390408104133746e-05});
    // Same minority input at the spin floor and its binary64 neighbours.
    // PySCF 2.15.1 / Libxc 7.2.2 eval_xc("450,236", spin=1, deriv=1).
    // Both spin orders retain the opposite-spin derivatives at the floor.
    const auto check_orders = [&](std::array<double, 7> input, std::array<double, 8> expected) {
        SCOPED_TRACE(input[1]);
        check(XcSpin::Collinear, input, expected);
        std::swap(input[0], input[1]);
        std::swap(input[2], input[4]);
        std::swap(input[5], input[6]);
        std::swap(expected[1], expected[2]);
        std::swap(expected[3], expected[5]);
        std::swap(expected[6], expected[7]);
        check(XcSpin::Collinear, input, expected);
    };
    const auto check_floor = [&](double n, double vrho, double vsigma, double vtau) {
        const double grad = n / 2;
        constexpr double energy = -0.08165620675996678;
        constexpr double majority_rho = -0.19897862151937212;
        constexpr double majority_sigma = 0.009058798935702547;
        constexpr double majority_tau = -0.07968576673683031;
        check_orders({0.37, n, 0.0281, 0.14 * grad, grad * grad, 0.28, grad},
                     {energy, majority_rho, vrho, majority_sigma, 0, vsigma, majority_tau, vtau});
    };
    check_floor(std::nextafter(1e-15, 0.0), 1.278014107541826, 4206924387.3906612, 1.3880939351696815e-08);
    check_floor(1e-15, 1.278014107541826, 4206924387.3906546, 1.3880939351696815e-08);
    check_floor(std::nextafter(1e-15, 1.0), 1.2779129287388815, 10152991292.432945, -2.9591995290007863e-06);
    // Libxc 7.2.2 binary128 xc_mgga_exc_vxc(450) + (236), XC_POLARIZED.
    // Keep binary64 constants and thresholds (oracle/README.md). The absolute
    // density screen and 2 n / (12 + n) <= epsilon are distinct here.
    const auto check_dense = [&](double n, double vrho, double vsigma, double vtau) {
        const double grad = n / 2;
        constexpr double energy = -12.35343666440019;
        constexpr double majority_rho = -0.81100860788001483;
        constexpr double majority_sigma = 0.00014218850309689912;
        constexpr double majority_tau = -0.013780754181803035;
        check_orders({12, n, 36, 6 * grad, grad * grad, 288, grad},
                     {energy, majority_rho, vrho, majority_sigma, 0, vsigma, majority_tau, vtau});
    };
    check_dense(0, -0.20259961514534056, -6.0055971137640326e23, -2103.5106882629625);
    check_dense(std::nextafter(1e-15, 0.0), 1.9645482727585128, 9142988935.7971268, 3.0167709764241597e-08);
    check_dense(1e-15, 1.9645482727585128, 9142988935.7971191, 3.0167709764241637e-08);
    check_dense(std::nextafter(1e-15, 1.0), 1.9644796328768042, 15089136388.129337, -2.9429124928187897e-06);
    constexpr double boundary = 6 * std::numeric_limits<double>::epsilon();
    check_dense(boundary, 1.9644716928373849, 12608533772.620712, -3.2341553188214299e-06);
    check_dense(std::nextafter(boundary, 1.0), 1.9644310545746411, 10782915340.222105, -3.2421805145748189e-06);
    // Low kinetic density, with tau_W = tau/2 in the affected spin.
    check(XcSpin::Collinear, {0.37, 0.1, 0.0281, 8.854377448471462e-8, 4e-13, 0.28, 1e-12},
          {-0.15017842646472157, -0.24438816236795433, -0.7220995258642414, 0.012231407023799427, 0, -4660784396.581889,
           -0.06964705272179206, 1545676789.9319885});
    check(XcSpin::Restricted, {0.05, 0.05, 1e-13, 1e-13, 1e-13, 5e-13, 5e-13},
          {-0.04080192939558856, -0.5150818906529483, -0.5150818906529483, -3935546978.7522273, -7871093957.504455,
           -3935546978.7522273, 1376961210.8750958, 1376961210.8750958});
    // Zero gradient in the minority spin.
    check(XcSpin::Collinear, {0.37, 0.001, 0.0281, 0, 0, 0.28, 1e-16},
          {-0.08223566352754481, -0.1994895000628753, -0.5860464469455204, 0.009121942914057952, 0, -25576456365544.203,
           -0.07948596760536511, -3277768047.6859345});
    // Stationary restricted density with both gradient and tau at their floors.
    check(XcSpin::Restricted, {5e-6, 5e-6, 0, 0, 0, 0, 0},
          {-2.015526293444483e-7, -0.026825306812053303, -0.026825306812053303, -8.396568001070966e16,
           -1.6793136002141933e17, -8.396568001070966e16, -12945063682.419321, -12945063682.419321});
    // Restricted, stationary densities. The last two entries of each row are
    // the 95-digit central differences of the Zhao–Truhlar energy
    // (doi:10.1007/s00214-007-0310-x). Check both spins independently against
    // Libxc 7.2.2 binary128 xc_mgga_exc_vxc(450) + (236), see oracle/README.md.
    const auto check_stationary = [&](double n, double tau, std::array<double, 8> expected, double libxc_vtau) {
        const auto actual = check(XcSpin::Restricted, {n, n, 0, 0, 0, tau, tau}, expected);
        for (double vtau : {actual[6], actual[7]})
            EXPECT_NEAR(vtau, libxc_vtau, 1e-12 * std::max(1.0, std::abs(libxc_vtau)));
    };
    check_stationary(0.0005, 5e-21,
                     {-8.960328713529588e-5, -0.11802741471246109, -0.11802741471246109, -2.2668771693282848e17,
                      -4.5337543386565696e17, -2.2668771693282848e17, -755651.082108719, -755651.082108719},
                     -755651.08210871881);
    check_stationary(0.05, 5e-21,
                     {-0.03852174294147353, -0.5081416950954445, -0.5081416950954445, -4.818006583007947e17,
                      -9.636013166015894e17, -4.818006583007947e17, -13.953801487797293, -13.953801487797293},
                     -13.953801487797252);
    check_stationary(0.05, 5e-12,
                     {-0.03931854832042305, -0.5172168522772885, -0.5172168522772885, -382199959.7391254,
                      -764399919.4782507, -382199959.7391254, 20.647190255353813, 20.647190255353813},
                     20.647190255353845);
    // At and below the von Weizsäcker bound in the alpha channel.
    check(XcSpin::Collinear, {0.25, 0.19, 0.25, -0.015, 0.0134, 0.125, 0.13},
          {-0.11563913213630986, -0.3365680530766445, -0.23297524497398922, -0.01611733441888795, 0,
           0.03286034367285697, 0.052371691900697404, -0.10252451381298558});
    check(XcSpin::Collinear, {0.25, 0.19, 0.49, -0.021, 0.0134, 0.125, 0.13},
          {-0.12259036894288398, -0.26024630108473423, -0.21327866547288632, -0.02364239267883853, 0,
           0.030625038419569407, 0, -0.11026672362325968});
    check(XcSpin::Collinear, {}, {});
    check(XcSpin::Restricted, {5e-25, 5e-25, 0, 0, 0, 0, 0}, {});
}

TEST(BuiltinXc, EvaluateBatchM062XAtFullPolarization)
{
    using namespace ATV::electronic;
    // PySCF 2.15.1 / Libxc 7.2.2 eval_xc("450,236", spin=1, deriv=1).
    // Alpha (rho, grad, tau) = (0.37, (0.14,-0.07,0.06), 0.28), beta empty.
    // The empty spin still has opposite-spin correlation partials.
    const std::array<double, 1> rho{0.37};
    const std::array<double, 1> sigma{0.0281};
    const std::array<double, 1> tau{0.28};
    const std::array<double, 1> zero{};
    const XcBatch in{XcSpin::Collinear, rho, zero, sigma, zero, zero, tau, zero};
    std::array<double, 1> f{};
    std::array<double, 1> va{};
    std::array<double, 1> vb{};
    std::array<double, 1> aa{};
    std::array<double, 1> ab{};
    std::array<double, 1> bb{};
    std::array<double, 1> ta{};
    std::array<double, 1> tb{};
    XcOutput out{f, va, vb, aa, ab, bb, ta, tb};
    BuiltinXc(XCType::M062X).evaluate(in, XcOrder::First, out);
    EXPECT_NEAR(f[0], -0.08165620675996811, 1e-12);
    EXPECT_NEAR(va[0], -0.19897862151937262, 1e-12);
    EXPECT_NEAR(aa[0], 0.009058798935702158, 1e-12);
    EXPECT_NEAR(ta[0], -0.07968576673683031, 1e-12);
    EXPECT_NEAR(vb[0], -0.17911628927866136, 1e-12);
    EXPECT_NEAR(bb[0], -2.7448065845816804e+23, 1e-12 * 2.7448065845816804e+23);
    EXPECT_NEAR(tb[0], -967.9231886552434, 1e-12 * 967.9231886552434);
    EXPECT_EQ(ab[0], 0);
}

TEST(BuiltinXc, IngredientsM062XRequiresKineticDensity)
{
    using I = ATV::electronic::XcIngredients;
    EXPECT_EQ(BuiltinXc(XCType::M062X).ingredients(), I::Rho | I::Sigma | I::Tau);
    EXPECT_THROW(evaluate_xc(XCType::M062X, 1.0, 1.0), std::invalid_argument);
    EXPECT_TRUE(is_gga(XCType::M062X));
    // Zhao and Truhlar, Theor. Chem. Acc. 120, 215 (2008).
    const auto params = rsh_exchange_params(XCType::M062X);
    EXPECT_DOUBLE_EQ(params.alpha, 0.54);
    EXPECT_EQ(params.beta, 0);
    EXPECT_EQ(params.mu, 0);
    EXPECT_EQ(hybrid_pt2_fraction(XCType::M062X), 0);
}

TEST(BuiltinXc, EvaluateBatchRestrictedLsdaMatchesLibxcAtVacuumBoundary)
{
    // PySCF 2.15.1 / libxc 7.2.2.
    using namespace ATV::electronic;
    std::array<double, 5> half{5e-17, 5e-16, 5e-15, 0.005, 0.25};
    const double energy[] = {0, -6.612341540046649e-21, -3.009057492787764e-19, -0.001967628529542297,
                             -0.3260442506571605};
    const double potential[] = {0, -8.805361364697336e-06, -4.008572357053007e-05, -0.25602954003680467,
                                -0.8555796894483217};
    XcBatch in;
    in.spin = XcSpin::Restricted;
    in.rho_alpha = in.rho_beta = half;
    std::array<double, 5> e{};
    std::array<double, 5> va{};
    std::array<double, 5> vb{};
    XcOutput out{e, va, vb};
    BuiltinXc(XCType::LSDA).evaluate(in, XcOrder::First, out);
    for (std::size_t i = 0; i < half.size(); ++i)
    {
        EXPECT_NEAR(e[i], energy[i], 1e-12);
        EXPECT_NEAR(va[i], potential[i], 1e-12);
        EXPECT_EQ(va[i], vb[i]);
    }
}

TEST(BuiltinXc, IngredientsPw92UsesOnlyDensity)
{
    EXPECT_EQ(BuiltinXc(XCType::PW92).ingredients(), ATV::electronic::XcIngredients::Rho);
}

TEST(XcFunctional, EvaluateXcPw92IgnoresGradients)
{
    const auto p = evaluate_xc(XCType::PW92, 0.4, 0.1, 0.2, 0.1, 0.3);
    EXPECT_NEAR(p.energy_density, -0.028582306367624582, 1e-12);
    EXPECT_EQ(p.vsigma_aa, 0);
    EXPECT_EQ(p.vsigma_ab, 0);
    EXPECT_EQ(p.vsigma_bb, 0);
}

TEST(BuiltinXc, EvaluateBatchPw92MatchesLibxcAcrossSpinAndDensityLimits)
{
    using namespace ATV::electronic;
    // PySCF 2.15.1 / LibXC 7.2.2.
    struct Pin
    {
        XcSpin spin;
        double a, b, e, va, vb;
    };
    const Pin pins[] = {
        {XcSpin::Restricted, 0.3, 0.3, -0.04021917961277862, -0.07509344888750319, -0.07509344888750319},
        {XcSpin::Restricted, 0.0, 0.0, 0.0, 0.0, 0.0},
        {XcSpin::Restricted, 4.999999999999999e-16, 4.999999999999999e-16, 0.0, 0.0, 0.0},
        {XcSpin::Restricted, 5e-16, 5e-16, -6.896026162869543e-21, -9.179473475881279e-06, -9.179473475881279e-06},
        {XcSpin::Restricted, 5.000000000000001e-16, 5.000000000000001e-16, -6.896026162869546e-21,
         -9.179473475881282e-06, -9.179473475881282e-06},
        {XcSpin::Restricted, 7.5e-16, 7.5e-16, -1.1830008401090396e-20, -1.0496938912339802e-05,
         -1.0496938912339802e-05},
        {XcSpin::Collinear, 0.3, 0.3, -0.04021917961277862, -0.07509344888750319, -0.07509344888750319},
        {XcSpin::Collinear, 0.4, 0.1, -0.028582306367624582, -0.051945158062609645, -0.11333145053042877},
        {XcSpin::Collinear, 0.1, 0.4, -0.028582306367624582, -0.11333145053042877, -0.051945158062609645},
        {XcSpin::Collinear, 0.5, 0, -0.017276963266600064, -0.03863420339027736, -0.28238763638495806},
        {XcSpin::Collinear, 0, 0.5, -0.017276963266600064, -0.28238763638495806, -0.03863420339027736},
        {XcSpin::Collinear, 100, 0, -5.836953662498222, -0.06317991381619875, -0.5158049069839522},
        {XcSpin::Collinear, 0, 100, -5.836953662498222, -0.5158049069839522, -0.06317991381619875},
        {XcSpin::Collinear, 0, 0, 0.0, 0.0, 0.0},
        {XcSpin::Collinear, 1e-15, 0, -8.674368527038774e-21, -1.154434230228021e-05, -1.154434230228021e-05},
        {XcSpin::Collinear, 1e-13, 1e-13, -7.916227219139922e-18, -5.256556101421853e-05, -5.256556101421853e-05},
    };
    const BuiltinXc functional(XCType::PW92);
    for (auto p : pins)
    {
        SCOPED_TRACE(::testing::Message() << p.a << ", " << p.b);
        XcBatch in;
        in.spin = p.spin;
        in.rho_alpha = {&p.a, 1};
        in.rho_beta = {&p.b, 1};
        std::array<double, 1> e{};
        std::array<double, 1> va{};
        std::array<double, 1> vb{};
        XcOutput out{e, va, vb};
        functional.evaluate(in, XcOrder::First, out);
        EXPECT_NEAR(e[0], p.e, 1e-12);
        EXPECT_NEAR(va[0], p.va, 1e-12);
        EXPECT_NEAR(vb[0], p.vb, 1e-12);
    }
}

TEST(BuiltinXc, EvaluateBatchOptB88MatchesOriginalPwLibxc)
{
    using namespace ATV::electronic;
    // PySCF 2.15.1 / LibXC 7.2.2.
    struct Pin
    {
        double a, b, ga, gb, e, va, vb, saa, sab, sbb;
    };
    const Pin pins[] = {{0.3, 0.3, 0, 0, -0.41397393289971524, -0.905659567302918, -0.905659567302918,
                         -0.016773695003837623, 0.0, -0.016773695003837623},
                        {0.3, 0.3, 0.1, 0.1, -0.4143075341424559, -0.9049262173524049, -0.9049262173524049,
                         -0.016590218011788976, 0.0, -0.016590218011788976},
                        {0.4, 0.1, 0.2, -0.1, -0.34714714077772413, -0.9646212782850198, -0.6812479077505523,
                         -0.011208300175201889, 0.0, -0.06358000189255554},
                        {0.1, 0.4, -0.1, 0.2, -0.34714714077772413, -0.6812479077505523, -0.9646212782850198,
                         -0.06358000189255554, 0.0, -0.011208300175201889},
                        {0.5, 0, 0.1, 0, -0.38664110608406593, -1.0231538599211056, -0.28238763638495806,
                         -0.008463580920299826, 0.0, 0.0},
                        {1e-16, 1e-16, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    BuiltinXc functional(XCType::OptB88VdW);
    for (auto p : pins)
    {
        XcBatch in;
        in.spin = p.a == p.b ? XcSpin::Restricted : XcSpin::Collinear;
        in.rho_alpha = {&p.a, 1};
        in.rho_beta = {&p.b, 1};
        double aa = p.ga * p.ga;
        double ab = p.ga * p.gb;
        double bb = p.gb * p.gb;
        in.sigma_aa = {&aa, 1};
        in.sigma_ab = {&ab, 1};
        in.sigma_bb = {&bb, 1};
        std::array<double, 1> e{};
        std::array<double, 1> va{};
        std::array<double, 1> vb{};
        std::array<double, 1> sa{};
        std::array<double, 1> sab{};
        std::array<double, 1> sb{};
        std::array<double, 1> energy{};
        XcOutput out{e, va, vb, sa, sab, sb};
        functional.evaluate(in, XcOrder::First, out);
        XcOutput only{energy};
        functional.evaluate(in, XcOrder::Energy, only);
        EXPECT_DOUBLE_EQ(e[0], energy[0]);
        EXPECT_NEAR(e[0], p.e, 1e-12);
        EXPECT_NEAR(va[0], p.va, 1e-12);
        EXPECT_NEAR(vb[0], p.vb, 1e-12);
        EXPECT_NEAR(sa[0], p.saa, 1e-12);
        EXPECT_NEAR(sab[0], p.sab, 1e-12);
        EXPECT_NEAR(sb[0], p.sbb, 1e-12);
    }
}

TEST(BuiltinXc, EvaluateBatchMatchesEvaluateXc)
{
    using namespace ATV::electronic;
    std::array<double, 4> a{0.3, 0.7, 1.0, 0.0};
    std::array<double, 4> b{0.2, 0.1, 0.0, 0.0};
    std::array<double, 4> aa{0.1, 0.2, 0.3, 0.0};
    std::array<double, 4> ab{0.02, 0.01, 0, 0};
    std::array<double, 4> bb{0.04, 0.03, 0, 0};
    for (auto type : {XCType::LSDA, XCType::PBE, XCType::PW86PBE, XCType::BLYP, XCType::B3LYP, XCType::OptB88VdW})
    {
        BuiltinXc functional(type);
        XcBatch in;
        in.rho_alpha = a;
        in.rho_beta = b;
        in.sigma_aa = aa;
        in.sigma_ab = ab;
        in.sigma_bb = bb;
        std::array<double, 4> e{};
        std::array<double, 4> va{};
        std::array<double, 4> vb{};
        std::array<double, 4> sa{};
        std::array<double, 4> sab{};
        std::array<double, 4> sb{};
        XcOutput out{e, va, vb, sa, sab, sb};
        functional.evaluate(in, XcOrder::First, out);
        std::array<double, 4> energy_only{};
        XcOutput energy_output;
        energy_output.energy_density = energy_only;
        functional.evaluate(in, XcOrder::Energy, energy_output);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const auto ref = evaluate_xc(type, a[i], b[i], aa[i], ab[i], bb[i]);
            EXPECT_NEAR(e[i], ref.energy_density, 1e-12);
            EXPECT_DOUBLE_EQ(e[i], energy_only[i]);
            EXPECT_NEAR(va[i], ref.vrho_alpha, 1e-12);
            EXPECT_NEAR(vb[i], ref.vrho_beta, 1e-12);
            if (is_gga(type))
            {
                EXPECT_NEAR(sa[i], ref.vsigma_aa, 1e-12);
                EXPECT_NEAR(sab[i], ref.vsigma_ab, 1e-12);
                EXPECT_NEAR(sb[i], ref.vsigma_bb, 1e-12);
            }
        }
    }
}

TEST(BuiltinXc, ConstructorRejectsCustomType) { EXPECT_THROW((BuiltinXc(XCType::Custom)), std::invalid_argument); }

TEST(XcFunctional, EvaluateXcPw86PbeMatchesOriginalExchange)
{
    // Subtract PBE at identical invariants to cancel the common correlation.
    // Evaluate unpolarized exchange directly in s (QE 7.6 PW86).
    const auto difference = [](double n, double g) {
        const double s = std::sqrt(g) / (6.18733545256027 * std::pow(n, 4.0 / 3));
        const double f = std::pow(1 + 1.296 * s * s + 14 * std::pow(s, 4) + 0.2 * std::pow(s, 6), 1.0 / 15);
        const double pbe = 1.804 - 0.804 / (1 + 0.2195149727645171 * s * s / 0.804);
        return -0.738558766382022 * std::pow(n, 4.0 / 3) * (f - pbe);
    };
    for (const double g : {0.01, 1.0, 1e6})
    {
        const auto pw = evaluate_xc(XCType::PW86PBE, 0.2, 0.2, g, g, g);
        const auto pbe = evaluate_xc(XCType::PBE, 0.2, 0.2, g, g, g);
        EXPECT_NEAR(pw.energy_density - pbe.energy_density, difference(0.4, 4 * g), 1e-12);
        EXPECT_EQ(pw.vsigma_ab, pbe.vsigma_ab);
        EXPECT_EQ(pw.vrho_alpha, pw.vrho_beta);
        EXPECT_EQ(pw.vsigma_aa, pw.vsigma_bb);
    }
}

TEST(XcFunctional, EvaluateXcPw86PbeMasksOnlyGradientCorrection)
{
    for (double g : {0.0, 1e-20, 1.01e-20})
    {
        const auto x = evaluate_xc(XCType::PW86PBE, 0.2, 0.2, g, g, g);
        const auto local = evaluate_xc(XCType::PBE, 0.2, 0.2, 0, 0, 0);
        EXPECT_NEAR(x.energy_density, local.energy_density, 1e-14);
        EXPECT_NEAR(x.vrho_alpha, local.vrho_alpha, 1e-14);
        const double exchange = x.vsigma_aa - 0.5 * x.vsigma_ab;
        if (g <= 1e-20)
        {
            EXPECT_NEAR(exchange, 0.0, 1e-14);
        }
        else
        {
            EXPECT_LT(exchange, -1e-4);
        }
    }
}

TEST(BuiltinXc, ConstructorSelectsPw86PbeGga)
{
    using I = ATV::electronic::XcIngredients;
    const BuiltinXc functional(XCType::PW86PBE);
    EXPECT_EQ(functional.type(), XCType::PW86PBE);
    EXPECT_EQ(functional.ingredients(), I::Rho | I::Sigma);
}

TEST(XcFunctional, EvaluateXcLibxc722ScreensBeforeFlooringAndSwapsSpins)
{
    using ATV::electronic::PbeEndpoint;
    constexpr auto analytic = PbeEndpoint::LowDensity;
    auto point = [&](double a, double b, double aa = 0, double bb = 0) {
        return evaluate_xc(XCType::PBE, a, b, aa, 0, bb, false, analytic);
    };
    constexpr double d = 1e-15;
    EXPECT_EQ(point(std::nextafter(d, 0.), 0).vsigma_ab, 0.);
    EXPECT_GT(point(d, 0).vsigma_ab, 0.);
    EXPECT_LT(point(std::nextafter(d, 1.), 0).energy_density, 0.);
    const auto x = point(.2, 0, .02);
    const auto y = point(0, .2, 0, .02);
    EXPECT_NEAR(x.vrho_beta, 118.17896142791409, 1.18e-10);
    EXPECT_NEAR(x.vrho_beta, y.vrho_alpha, 1.18e-10);
    EXPECT_NEAR(x.vsigma_aa, y.vsigma_bb, 1e-12 * std::abs(y.vsigma_bb));
    EXPECT_DOUBLE_EQ(x.vsigma_ab, 2 * x.vsigma_bb);
    EXPECT_DOUBLE_EQ(evaluate_xc(XCType::PBE, .2, 0, .02).vrho_beta,
                     evaluate_xc(XCType::PBE, .2, 0, .02, 0, 0, false, PbeEndpoint::Native).vrho_beta);
}

TEST(XcFunctional, EvaluateXcRejectsUnsupportedEndpoint)
{
    using ATV::electronic::PbeEndpoint;
    EXPECT_THROW(evaluate_xc(XCType::PBEsol, .2, 0, 0, 0, 0, false, PbeEndpoint::LowDensity), std::invalid_argument);
    EXPECT_THROW(evaluate_xc(XCType::PBE, .2, 0, 0, 0, 0, false, static_cast<PbeEndpoint>(99)), std::invalid_argument);
}

TEST(XcFunctional, RshExchangeParamsWb97x)
{
    // Chai & Head-Gordon, JCP 128, 084106 (2008), original ωB97X.
    constexpr auto type = XCType::WB97X;
    const auto params = rsh_exchange_params(type);
    EXPECT_NEAR(params.alpha, 0.157706, 1e-15);
    EXPECT_NEAR(params.beta, 0.842294, 1e-15);
    EXPECT_DOUBLE_EQ(params.mu, 0.3);
    EXPECT_DOUBLE_EQ(hybrid_pt2_fraction(type), 0.);
    EXPECT_TRUE(is_gga(type));
    using I = ATV::electronic::XcIngredients;
    EXPECT_EQ(BuiltinXc(type).ingredients(), I::Rho | I::Sigma);
}

TEST(BuiltinXc, EvaluateBatchWb97x)
{
    using namespace ATV::electronic;
    // PySCF 2.15.1 / LibXC 7.2.2, eval_xc(464, spin=1, deriv=1).
    // Each input is (n_up,n_down,aa,ab,bb), followed by n*exc, vrho and vsigma.
    struct Pin
    {
        double a, b, aa, ab, bb;
        std::array<double, 6> expected;
    };
    const Pin pins[] = {
        {0.4,
         0.4,
         0.0509,
         0.0509,
         0.0509,
         {-0.4066574274282925, -0.7133920187345605, -0.7133920187345605, 0.027428495417303363, 0,
          0.027428495417303363}},
        {0.7,
         0.12,
         0.14,
         -0.02,
         0.059,
         {-0.4677818634627085, -0.8483198740006631, -0.47478061037784913, 0.02221830113432309, 0,
          -0.036284331429034984}},
        {0.3,
         0.2,
         0,
         0,
         0,
         {-0.2174400606549708, -0.6317839995408139, -0.5623425640526795, 0.19668887786143285, 0, 0.36676328062362773}},
        {0, 0, 0, 0, 0, {}}};
    const BuiltinXc functional(XCType::WB97X);
    for (const auto& p : pins)
    {
        XcBatch in;
        in.spin = p.a == p.b ? XcSpin::Restricted : XcSpin::Collinear;
        in.rho_alpha = {&p.a, 1};
        in.rho_beta = {&p.b, 1};
        in.sigma_aa = {&p.aa, 1};
        in.sigma_ab = {&p.ab, 1};
        in.sigma_bb = {&p.bb, 1};
        std::array<double, 6> values{};
        XcOutput out{{values.data(), 1}, {&values[1], 1}, {&values[2], 1},
                     {&values[3], 1},    {&values[4], 1}, {&values[5], 1}};
        functional.evaluate(in, XcOrder::First, out);
        double energy = 0;
        XcOutput only{{&energy, 1}};
        functional.evaluate(in, XcOrder::Energy, only);
        EXPECT_DOUBLE_EQ(energy, values[0]);
        const auto swap = evaluate_xc(XCType::WB97X, p.b, p.a, p.bb, p.ab, p.aa);
        const std::array swapped{swap.energy_density, swap.vrho_beta, swap.vrho_alpha,
                                 swap.vsigma_bb,      swap.vsigma_ab, swap.vsigma_aa};
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            EXPECT_NEAR(values[i], p.expected[i], 1e-12);
            EXPECT_NEAR(swapped[i], p.expected[i], 1e-12);
        }
        if (p.a == 0.4)
        {
            // Unpolarized eval_xc(464) at (0.8,0.2,-0.4,0.06).
            EXPECT_NEAR((values[1] + values[2]) / 2, -0.7133920187345605, 1e-12);
            EXPECT_NEAR((values[3] + values[4] + values[5]) / 4, 0.013714247708651681, 1e-12);
        }
    }
}

TEST(XcFunctional, EvaluateXcWb97xPolarizedAndDiluteLimits)
{
    // PySCF 2.15.1 / LibXC 7.2.2, eval_xc(464, spin=1, deriv=1).
    // Gradients (0.15,0.04,0) and zero, then (1e-6,0,0) and (0,2e-6,0).
    // The absent-spin derivative exceeds 1e22. Use the common XC parity
    // check on all six raw channels, including that derivative.
    constexpr auto type = XCType::WB97X;
    atv_test::xc::compare_pin(evaluate_xc(type, 0.4, 0, 0.0241, 0, 0),
                              {-0.19017231005721252, -0.6780661094967013, -0.2712864729499108, 0.06729686755623739, 0,
                               -1.8615469551477714e22},
                              "empty beta", 0.4);
    atv_test::xc::compare_pin(evaluate_xc(type, 0.4, 1e-14, 0.0241, 0, 0),
                              {-0.19017231005721547, -0.6780661094967022, -0.27434579611849197, 0.06729686755623719, 0,
                               -4.133358241340001e20},
                              "minority beta", 0.4 + 1e-14);
    atv_test::xc::compare_pin(
        evaluate_xc(type, 1e-5, 2e-5, 1e-12, 0, 4e-12),
        {-1.9833666657661825e-7, -0.012908136141144267, -0.011161827989701634, 928.3363487023526, 0, 8957.674395605698},
        "dilute", 3e-5);
}
