// PySCF 2.15.1, pin_rhf_high_l.py. Standalone public RHF client.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/rhf.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/scf/rhf.cuh"
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string_view>
#include <utility>

int main() {
    using namespace ATV;
    using namespace units;
    using cpu::scf::BasisSet;
    constexpr double zinc[][3] = {
        {0, 0, 0}, {2.50, 1.13, -0.91}, {-2.39, -0.86, 1.26}};
    constexpr double water[][3] = {
        {0, 0, .1173}, {0, .7572, -.4692}, {0, -.7572, -.4692}};
    constexpr double hydrogen[][3] = {{0, 0, 0}, {0, 0, .74}};
    struct Pin {
        BasisSet basis;
        int charge;
        double energy;
        double gradient[3][3];
        const char* control = nullptr;
        double positions[3][3] = {};
    };
    constexpr Pin pins[] = {
        {BasisSet::Def2TZVPPD,
         1,
         -1778.0701799049725,
         {{0.004145385808896673, 0.0018737143856155658, -0.0015089204344327367},
          {-0.004145385808896229, -0.0018737143856140115,
           0.0015089204344316265}}},
        {BasisSet::Def2TZVPPD,
         0,
         -1778.9280277849118,
         {{-0.00828862028799196, -0.005563058798747911,
           -0.00019951934991224718},
          {-0.010678586477558483, -0.0030844355843964166, 0.00697199293819506},
          {0.018967206765573508, 0.0086474943831516, -0.0067724735882988}}},
        {BasisSet::STO3G,
         0,
         -74.9630231384629,
         {{-2.5310057185711377e-16, 9.54097911787244e-16,
           -0.061427759156956085},
          {6.614298087071339e-16, -0.023641338733582984, 0.030713879578478487},
          {-4.0832923685002137e-16, 0.023641338733582984,
           0.03071387957847671}}},
        {BasisSet::Pople631G,
         0,
         -75.98397447272194,
         {{-3.8623913334287273e-17, 1.5308934675495323e-16,
           0.023818684961889325},
          {5.191330746742042e-16, -0.004413880601116471, -0.011909342480946883},
          {-4.8050916133992e-16, 0.004413880601118247, -0.011909342480946439}}},
        {BasisSet::Pople631Gs,
         0,
         -76.0105049882571,
         {{1.2550338199645633e-16, 4.510890901261722e-16, 0.015545101375016301},
          {-1.4742668177160283e-16, 0.007957415487555686,
           -0.007772550687508595},
          {2.1923299775139308e-17, -0.007957415487555242,
           -0.007772550687509039}}},
        {BasisSet::Pople631pGs,
         0,
         -76.01744136076431,
         {{-3.4797714731690076e-17, 2.1421124422882364e-16,
           0.017604673120394043},
          {5.037790639585331e-16, 0.006254947290651458, -0.008802336560197244},
          {-4.689813492268514e-16, -0.006254947290651014,
           -0.008802336560197022}}},
        {BasisSet::Def2SVP,
         0,
         -75.96098398708025,
         {{8.054176920248083e-17, -3.285158717723149e-16, 0.018044507756141304},
          {-4.0726183333200045e-16, 0.01107031919626067, -0.009022253878069542},
          {3.26720064129527e-16, -0.011070319196259781,
           -0.009022253878067543}}},
        {BasisSet::Def2TZVP,
         0,
         -76.059004760577,
         {{-3.5062911184462393e-16, -9.343949559576934e-18,
           0.023934125447261145},
          {1.02979807105069e-16, 0.011504746198378157, -0.011967062723629907},
          {2.47649304739579e-16, -0.011504746198381266,
           -0.011967062723631017}}},
        {BasisSet::AugCcPVDZ,
         0,
         -76.04139351998703,
         {{-4.300356102660222e-16, 3.194091056844066e-17, 0.021164733155239812},
          {7.974265984998183e-17, 0.011030356993726453, -0.010582366577619906},
          {3.5029295041598754e-16, -0.011030356993727342,
           -0.01058236657762368}}},
        {BasisSet::CcPVDZ,
         0,
         -1.1287000935564417,
         {{9.867099271203221e-17, -2.04303093483738e-18, 0.006174140850469967},
          {-9.867099271203201e-17, 2.0430309348373784e-18,
           -0.006174140850469967}}},
        {BasisSet::Pople631Gs,
         0,
         -76.01050498825707,
         {{2.7647179333174132e-17, -7.013771616444509e-16,
           -0.01554510137501719},
          {8.009858475388988e-16, 0.00795741548755613, 0.007772550687507707},
          {-8.286330268720854e-16, -0.007957415487556574,
           0.007772550687509261}},
         "reflected",
         {{0, 0, -0.1173}, {0, 0.7572, 0.4692}, {0, -0.7572, 0.4692}}},
        {BasisSet::Pople631Gs,
         0,
         -76.0105049882572,
         {{0.006662186303572959, 0.013324372607141477, 0.004441457535715898},
          {-0.0010575458696281057, -0.010072507226808192, 0.004599913078613849},
          {-0.00560464043394493, -0.003251865380336727, -0.009041370614326638}},
         "rotated",
         {{0.050271428571429, 0.100542857142857, 0.033514285714286},
          {0.015257142857143, -0.726685714285714, 0.514971428571429},
          {-0.417428571428571, -0.077657142857143, -0.783085714285714}}},
        {BasisSet::Pople631Gs,
         0,
         -76.01018556395957,
         {{-0.000415246486374532, 0.012578414263591922, 0.013302345332085075},
          {-0.000642732763752818, -0.009314386306077171,
           -0.0017049868402871926},
          {0.0010579792501261669, -0.003264027957517346,
           -0.011597358491791665}},
         "displaced",
         {{0, 0, 0.1173}, {0.135, 0.71, -0.49}, {0, -0.7572, -0.4692}}},
        {BasisSet::Def2TZVPPDCartesian,
         0,
         -1778.929818608181,
         {{-0.00829263258765315, -0.005534713916604039, -0.000144658661474395},
          {-0.010807660924111229, -0.003151522086450198, 0.007003491915823723},
          {0.019100293511768562, 0.008686236003069503,
           -0.0068588332543466635}}},
    };
    bool ok = true;
    auto evaluate = [&](const Pin& pin, double shift) {
        const auto& [basis, charge, energy, grad, control, positions] = pin;
        const bool zn = basis == BasisSet::Def2TZVPPD
                        || basis == BasisSet::Def2TZVPPDCartesian;
        const bool h2 = basis == BasisSet::CcPVDZ;
        const int n = h2 ? 2 : 3 - charge;
        const auto* pos = control ? positions
                          : zn    ? zinc
                                  : (h2 ? hydrogen : water);
        std::printf("%s %s shift %.1f Ha\n", cpu::scf::basis_set_name(basis),
                    control ? control : "original", shift);
        cpu::Frame frame(n);
        frame.box = cpu::Box::cubic(20.);
        for (int a = 0; a < n; ++a) {
            frame.span(kAtom_atomic_number)[a] = a || h2 ? 1 : (zn ? 30 : 8);
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                frame.span(key)[a] =
                    convert(pos[a][d++], zn ? Length::Bohr : Length::Angstrom,
                            Length::Angstrom);
        }
#ifdef __CUDACC__
        ATV::cuda::scf::RHF rhf{basis, charge, 1e-12, 200, shift};
#else
        cpu::scf::RHF rhf{basis, charge, 1e-12, 200};
        rhf.level_shift = shift;
        rhf.conv_tol_grad = 1e-11;
#endif
        auto check = [&](const char* entry) {
            std::printf("charge %d %s %.17g Ha converged %d iterations %d\n",
                        charge, entry, rhf.energy(), int(rhf.converged()),
                        rhf.iterations());
            ok &= rhf.converged() && std::abs(rhf.energy() - energy) <= 1e-8;
        };
        frame.meta.get(kEnergy) = 42.;
        rhf.run(std::as_const(frame));
        check("const");
        ok &= frame.meta.get(kEnergy) == 42.;
        rhf.run(frame);
        check("mutable");
        ok &= std::abs(frame.meta.get(kEnergy) / kHartreeInEv - energy) <= 1e-8;
        const auto start = std::chrono::steady_clock::now();
        const auto result = rhf.forces(frame);
        std::printf("forces_seconds %.9g\n",
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count());
#ifdef __CUDACC__
        ok &= rhf.last_scf_on_device() && rhf.last_force_on_device();
#endif
        check("forces");
        ok &= std::abs(result.energy / kHartreeInEv - energy) <= 1e-8
              && result.energy == frame.meta.get(kEnergy);
        int d = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
            double sum = 0.;
            for (int a = 0; a < n; ++a) {
                double g = -convert(result.forces(a, d), Force::eVPerAngstrom,
                                    Force::HartreePerBohr);
                std::printf("gradient[%d,%d] %.17g Ha/Bohr\n", a, d, g);
                ok &= result.forces(a, d) == frame.span(key)[a]
                      && std::abs(g - grad[a][d]) <= 1e-6;
                if (control && std::string_view(control) == "displaced"
                    && d == 0)
                    ok &= g * grad[a][d] > 0;
                sum += g;
            }
            ok &= std::abs(sum) <= 1e-8;
            ++d;
        }
    };
    for (const auto& pin : pins) {
        try {
            evaluate(pin, 0.);
            if (pin.basis == BasisSet::STO3G)
                evaluate(pin, 0.5);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s charge %d failed, %s\n",
                         cpu::scf::basis_set_name(pin.basis), pin.charge,
                         e.what());
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
