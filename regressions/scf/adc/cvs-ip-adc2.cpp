// Standalone public client. See REFERENCE.md for the PySCF inputs and output.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/rhf.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/scf/adc.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace {
struct Pin {
    double rhf, mp2;
    std::vector<double> roots;
};
const Pin water{-74.96302313846287,
                -0.03554565164691782,
                {8.277183500342145, 10.773204990643405, 16.44528069046676,
                 32.43470835648742, 38.19808960679681}};
const Pin waterCore{
    -74.96302313846287, -0.03554565164691782, {542.5514639411591}};
const Pin h2co{-112.35399036952246,
               -0.11721403041668992,
               {6.911517388565868, 12.341209826820375, 12.423038594837184,
                15.418822316217435, 19.964030904510054}};
const Pin h2coCore{
    -112.35399036952246, -0.11721403041668992, {541.5132868441248}};
const Pin both{-112.35399036952246,
               -0.11721403041668992,
               {294.6220893961317,  320.1266751601593,  320.12667516016023,
                322.66860810721903, 324.5283845931433,  325.35662737833184,
                325.356627378333,   327.7823552435866,  327.78235524358854,
                329.093017893513,   329.0930178935133,  331.634951081178,
                331.63495108117974, 332.2873697877074,  332.3564277791736,
                332.35642777917514, 332.46614631979025, 334.32296975421565,
                334.42170635533495, 334.82930377337397, 334.82930377337414,
                336.7486979769413,  336.7486979769426,  337.43323288069524,
                337.43323288069524, 337.51732280388137, 337.5173228038821,
                339.9430504949082,  339.975166068361,   339.97516606836234,
                340.50447807385774, 341.32277049219067, 342.142098720488,
                342.66318362068245, 344.51712320472444, 344.517123204725,
                345.0889129641232,  345.0889129641241,  346.6158282861087,
                347.0330365657616,  347.03303656576276, 349.66298540741,
                349.668138285623,   355.99937927508176, 356.1604678362231,
                359.193731991312,   359.1937319913124,  364.3395941790732,
                364.6460320717716,  541.5132900309477,  570.0977497152907,
                570.0977497152911,  572.6396831788721,  575.3277019334641,
                575.3277019334662,  576.9150906849293,  577.7534297987202,
                577.7534297987213,  579.0640924486427,  579.0640924486463,
                581.6060256363091,  581.6060256363105,  582.2584451447485,
                582.3275023343051,  582.3275023343059,  583.5881963562277,
                584.2940447047567,  584.800378328507,   584.8003783285072,
                585.261436156555,   586.7197725320744,  586.7197725320758,
                587.4043074358269,  587.4043074358275,  587.488397359013,
                587.4883973590133,  589.9141252727181,  589.9277466941578,
                589.9462406234908,  589.946240623492,   591.2938450844636,
                591.3116524928198,  592.6342599915652,  594.4881977598566,
                594.488197759859,   595.059987519256,   595.0599875192586,
                595.093404858006,   597.0041111208917,  597.0041111208928,
                599.6340603308591,  599.6632025672378,  605.970453865902,
                606.0781853950908,  609.1648065464454,  609.1648065464459,
                613.28545870546,    614.3106689374752,  616.2699248230607,
                622.4136429366979,  625.4461541310088,  630.6315341427008,
                863.2565332605859,  863.2565332605875,  872.2228862412205,
                872.2231088642562,  875.4172286861373,  875.4172286861403,
                880.5632534727014,  880.5639248784044,  1113.2276078157258,
                1122.196353144705,  1125.38830324127,   1130.5914161994165}};

bool compare(const auto& hf, const IPADC2Result& result, const Pin& pin) {
    if (!hf.converged() || !std::isfinite(hf.energy())
        || !std::isfinite(result.e_corr_mp2_ha)
        || std::abs(hf.energy() - pin.rhf) > 1e-6
        || std::abs(result.e_corr_mp2_ha - pin.mp2) > 1e-6
        || result.energy_ev.size() != pin.roots.size()
        || !std::is_sorted(result.energy_ev.begin(), result.energy_ev.end()))
        throw std::runtime_error("Invalid reference, MP2 or root count/order");
    std::printf("RHF %.15g MP2 %.15g Ha\n", hf.energy(), result.e_corr_mp2_ha);
    for (size_t i = 0; i < pin.roots.size(); ++i) {
        double value = result.energy_ev[i];
        std::printf("root %zu %.15g eV PySCF %.15g\n", i + 1, value,
                    pin.roots[i]);
        if (!std::isfinite(value) || std::abs(value - pin.roots[i]) >= 1e-4)
            return false;
    }
    return true;
}

void invalid(auto call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted invalid dimensions");
}
} // namespace

int main(int argc, char** argv) {
    const bool negative =
        argc == 2 && std::string_view(argv[1]) == "--ordinary-as-cvs";
    for (bool formal : {false, true}) {
        struct Atom {
            int z;
            double y, height;
        };
        constexpr Atom waterAtoms[] = {
            {8, 0, .1173}, {1, .7572, -.4692}, {1, -.7572, -.4692}};
        constexpr Atom h2coAtoms[] = {
            {6, 0, 0}, {8, 0, 1.21}, {1, .943, -.587}, {1, -.943, -.587}};
        const auto* atoms = formal ? h2coAtoms : waterAtoms;
        const int n = formal ? 4 : 3;
        cpu::Frame frame(n);
        for (int i = 0; i < n; ++i) {
            frame.span(kAtom_atomic_number)[i] = atoms[i].z;
            frame.span(kAtom_x)[i] = 0;
            frame.span(kAtom_y)[i] = atoms[i].y;
            frame.span(kAtom_z)[i] = atoms[i].height;
        }
        frame.box = cpu::Box::cubic(30.);
        RHF hf{BasisSet::STO3G, 0, 1e-12, 200};
        // Resolve orbital energies as well as the total RHF energy.
        hf.conv_tol_grad = 1e-12;
        hf.run(std::as_const(frame));
        ADC adc{hf};
        const auto& all = formal ? h2co : water;
        const auto& core = formal ? h2coCore : waterCore;
        const int occ = formal ? 8 : 5;
        if (negative)
            return compare(hf, adc.ip_adc2(), core) ? 0 : 2;
        if (!compare(hf, adc.ip_adc2(5), all)
            || !compare(hf, adc.cvs_ip_adc2(1), core)
            || !compare(hf, adc.cvs_ip_adc2(occ, 5), all)
            || !compare(hf, adc.cvs_ip_adc2(1), core))
            return 1;
        if (formal
            && (!compare(hf, adc.cvs_ip_adc2(2, 114), both)
                || !compare(
                    hf, adc.cvs_ip_adc2(2, 2),
                    Pin{both.rhf, both.mp2, {both.roots[0], both.roots[1]}})))
            return 1;
#ifdef ATV_HAS_CUDA
        ATV::cuda::scf::RHF gpu{BasisSet::STO3G, 0, 1e-12, 200};
        ATV::cuda::scf::ADC device{gpu};
        auto paired = [&](int c, int count, const Pin& pin) {
            auto ref = c ? adc.cvs_ip_adc2(c, count) : adc.ip_adc2(count);
            auto got = c ? device.cvs_ip_adc2(frame, c, count)
                         : device.ip_adc2(frame, count);
            if (!compare(gpu, got, pin) || !gpu.last_scf_on_device()
                || std::abs(gpu.energy() - hf.energy())
                       > 1e-9 * std::abs(hf.energy())
                || std::abs(got.e_corr_mp2_ha - ref.e_corr_mp2_ha)
                       > 1e-9 * std::abs(ref.e_corr_mp2_ha))
                throw std::runtime_error("CUDA reference or MP2 mismatch");
            for (int j = 0; j < count; ++j)
                if (std::abs(got.energy_ev[j] - ref.energy_ev[j])
                    > 1e-9 * std::abs(ref.energy_ev[j])) {
                    std::fprintf(stderr, "root %d CPU %.16g CUDA %.16g eV\n",
                                 j + 1, ref.energy_ev[j], got.energy_ev[j]);
                    throw std::runtime_error("CUDA ionization mismatch");
                }
        };
        paired(0, 5, all);
        paired(1, 1, core);
        paired(occ, 5, all);
        if (formal) {
            paired(2, 114, both);
            paired(2, 2,
                   Pin{both.rhf, both.mp2, {both.roots[0], both.roots[1]}});
        }
#endif
        invalid([&] { adc.ip_adc2(occ + 1); });
        invalid([&] { adc.cvs_ip_adc2(occ + 1); });
        invalid([&] { adc.cvs_ip_adc2(1, 0); });
        invalid([&] { adc.cvs_ip_adc2(1, formal ? 62 : 20); });
    }
}
