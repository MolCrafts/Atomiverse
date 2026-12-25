/// Public GPW participant for benchmarks/periodic/isolated.py.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ATV;

template <class Method>
int measure(bool isolated) {
    int n, with_forces;
    double relative, eps, tol;
    if (!(std::cin >> n >> with_forces >> relative >> eps >> tol)
        || (n != 2 && n != 3))
        throw std::invalid_argument("Expected H2 or water MT parameters");

    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(10);
    std::vector<cpu::gpw::Kind> kinds;
    for (int i = 0; i < n; ++i) {
        std::string symbol;
        double x, y, z;
        const bool oxygen = n == 3 && i == 0;
        if (!(std::cin >> symbol >> x >> y >> z)
            || symbol != (oxygen ? "O" : "H"))
            throw std::invalid_argument("Unexpected MT atom order");
        const auto element = oxygen ? molrs::Element::O : molrs::Element::H;
        if (oxygen || i == n - 2)
            kinds.push_back(
                {element, cpu::gpw::GaussianBasis(element, "DZVP-MOLOPT-GTH"),
                 cpu::gpw::GthPotential(element,
                                        oxygen ? "GTH-PBE-q6" : "GTH-PBE-q1")});
        frame.span(kAtom_atomic_number)[i] = oxygen ? 8 : 1;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    }
    Method method{kinds, 400., cpu::xc::XCType::PBE};
    method.n_occ = n == 2 ? 1 : 4;
    method.nonperiodic = isolated;
    method.ngrids = 4;
    method.rel_cutoff = relative;
    method.eps_default = eps;
    method.max_iter = 200;
    method.tol = tol;
    method.local_pp_on_grid = true;
    method.use_ot = false;
    method.build(frame);
    const auto& result = with_forces ? method.forces(frame) : method.run(frame);
    if (!result.converged)
        throw std::runtime_error("GPW SCF did not converge");

    const auto grids =
        cpu::gpw::make_multigrid(method.cell_bohr().data(), method.cutoff_ry,
                                 method.ngrids, method.progression_factor);
    std::cout << std::setprecision(17) << "ATV_ISOLATED_RESULT "
              << frame.meta.get(kEnergy) / units::kHartreeInEv;
    for (const auto& level : grids.levels)
        for (int points : level.n)
            std::cout << ' ' << points;
    if (with_forces)
        for (int i = 0; i < n; ++i)
            for (double f : {frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                             frame.span(kAtom_fz)[i]})
                std::cout << ' ' << f / units::kHartreePerBohrInEvPerAngstrom;
    std::cout << '\n';
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2
        || (std::string(argv[1]) != "mt" && std::string(argv[1]) != "periodic"))
        return 2;
    return measure<cpu::gpw::GpwDft>(std::string(argv[1]) == "mt");
}
