/// Standalone public UHF-TDA replay. Pass o2 or water. See REFERENCE.md.
#include <iomanip>
#include <iostream>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"

int main(int argc, char** argv) {
    using namespace ATV;
    using namespace cpu::scf;
    if (argc != 2
        || (std::string_view(argv[1]) != "o2"
            && std::string_view(argv[1]) != "water"))
        return 2;
    const bool oxygen = std::string_view(argv[1]) == "o2";
    cpu::Frame f(oxygen ? 2 : 3);
    constexpr double y[] = {0., 0.7572, -0.7572};
    constexpr double z[] = {0.1173, -0.4692, -0.4692};
    for (int i = 0; i < (oxygen ? 2 : 3); ++i) {
        f.span(kAtom_atomic_number)[i] = oxygen || i == 0 ? 8 : 1;
        f.span(kAtom_mass)[i] = oxygen || i == 0 ? 15.999 : 1.008;
        f.span(kAtom_x)[i] = 0.;
        f.span(kAtom_y)[i] = oxygen ? 0. : y[i];
        f.span(kAtom_z)[i] = oxygen ? 1.2075 * i : z[i];
    }
    f.box = cpu::Box::cubic(20.);
    UHF mf(BasisSet::STO3G, oxygen ? 9 : 5, oxygen ? 7 : 4, oxygen ? 0 : 1,
           1e-12, 200);
    mf.init_guess = InitGuess::MINAO;
    mf.conv_tol_grad = 1e-10;
    mf.run(f);
    TDA<UHF> td(mf);
    const auto result = td.run(oxygen ? 30 : 22);
    if (!result.tda || result.alda)
        return 1;
    std::cout << std::setprecision(17) << mf.energy() << '\n';
    auto print = [](const auto& values) {
        for (double x : values)
            std::cout << x << ' ';
        std::cout << '\n';
    };
    using Spin = SlaterDeterminant::Spin;
    for (auto spin : {Spin::alpha, Spin::beta}) {
        print(mf.determinant().occupations(spin));
        print(mf.determinant().coefficients(spin));
    }
    print(result.energy_ev);
    print(result.oscillator_strength);
    print(result.transition_dipole_au);
    for (const auto& x : td.amplitudes())
        print(x);
}
