#include "../../../../tools/postg_oracle/atom_input.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/xdm.h"
#ifdef XDM_CUDA
#include "atomiverse/cuda/scf/xdm.cuh"
#endif
#include <iomanip>
#include <iostream>
using namespace ATV;
using namespace ATV::cpu::scf;
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
#ifdef XDM_CUDA
    using Model = ATV::cuda::scf::XDM;
#else
    using Model = XDM;
#endif
    Model model(BasisSet::STO3G, std::stod(argv[2]), 1.102,
                postg_oracle::read_atoms(argv[1]));
    int n, nao, no;
    std::cin.exceptions(std::ios::failbit);
    std::cin >> n >> nao >> no;
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i) {
        std::cin >> f.span(kAtom_atomic_number)[i];
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            double x;
            std::cin >> x;
            f.span(key)[i] =
                units::convert(x, units::Length::Bohr, units::Length::Angstrom);
        }
    }
    RealMatrix c = xt::zeros<double>({nao, no});
    RealVector eps = xt::zeros<double>({no});
    for (auto& e : eps)
        std::cin >> e;
    for (int i = 0; i < nao; ++i)
        for (int j = 0; j < no; ++j)
            std::cin >> c(i, j);
    SlaterDeterminant d(std::move(c), std::move(eps), xt::ones<double>({no}),
                        no);
    double energy = model.run(f, d);
    std::cout << std::setprecision(17) << energy << '\n';
    for (auto a : model.atoms())
        std::cout << a.m1 << ' ' << a.m2 << ' ' << a.m3 << ' ' << a.volume
                  << ' ' << a.alpha << ' ' << a.population << '\n';
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            auto p = model.pair(i, j);
            std::cout << p.c6 << ' ' << p.c8 << ' ' << p.c10 << ' ' << p.radius
                      << '\n';
        }
    for (auto v : model.forces())
        std::cout << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
}
