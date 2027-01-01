// Print one JSON record per geometry and electronic model.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

#include "atomiverse/core/log.h"
#include "rhf.h"

namespace
{
using namespace curves;

void matrix(const RealMatrix& values)
{
    std::cout << '[';
    for (std::size_t i = 0; i < values.shape(0); ++i)
    {
        std::cout << (i == 0 ? "[" : ",[");
        for (std::size_t j = 0; j < values.shape(1); ++j)
            std::cout << (j == 0 ? "" : ",") << values(i, j);
        std::cout << ']';
    }
    std::cout << ']';
}

template <std::size_t N>
void calculate(std::string_view series, std::string_view scan, const std::array<examples::Atom, N>& atoms, bool freeze)
{
    const auto frame = examples::molecule(atoms, 60);
    const auto result = freeze ? frozen_space(frame) : all_electron(frame);
    double nuclear = 0;
    int electrons = 0;
    for (std::size_t i = 0; i < N; ++i)
    {
        const auto& u = atoms[i];
        electrons += u.number;
        for (std::size_t j = 0; j < i; ++j)
        {
            const auto& v = atoms[j];
            nuclear += u.number * v.number * ATV::units::kBohrInAngstrom / std::hypot(u.x - v.x, u.y - v.y, u.z - v.z);
        }
    }
    RealMatrix s;
    RHF step{BasisSet::STO3G, 0, energy_tol, 1};
    step.set_threads(1);
    step.set_diis(0);
    const auto initial = step.initial_density(frame, &s);
    const auto& p = result.density;
    const RealMatrix ps = dot(p, s);
    if (!(std::isfinite(result.total) && result.residual < residual_tol &&
          std::abs(xt::sum(p * s)() - electrons) < 1e-9 && xt::norm_l2(dot(ps, p) - 2 * p)() < 1e-9 &&
          (!freeze || xt::norm_l2(dot(ps, result.core) - 2 * result.core)() < 1e-9)))
        throw std::runtime_error("Invalid RHF density or residual");
    // Rebuild the AO functional independently after the solve. Project
    // both commutator indices off the core before testing stationarity.
    const auto f = physical_fock(step, frame, s, p);
    const auto& eps = step.determinant().orbital_energies(alpha);
    const int pairs = electrons / 2;
    const double gap = freeze ? result.active_gap : eps(pairs) - eps(pairs - 1);
    RealMatrix x = linalg::sym_power(s, -0.5);
    if (freeze)
        x -= 0.5 * dot(result.core, dot(s, x));
    const double rebuilt = xt::norm_l2(linalg::diis_error(f, p, s, x))();
    if (!(std::abs(result.total - step.energy()) < 1e-9 && gap > 0 && rebuilt < residual_tol))
        throw std::runtime_error("Energy, gap or residual check failed at the returned density");
    std::cout << R"({"series":")" << series << R"(","scan":")" << scan << R"(","model":")"
              << (freeze ? "frozen" : "all") << R"(","E_Ha":)" << result.total << R"(,"Enn_Ha":)" << nuclear
              << R"(,"cycles":)" << result.cycles << R"(,"gap_Ha":)" << gap << R"(,"residual_Ha":)" << result.residual
              << R"(,"ao_Ha":)" << step.energy() << R"(,"ao_residual_Ha":)" << rebuilt << R"(,"pairs":)" << pairs
              << R"(,"P":)";
    matrix(p);
    std::cout << R"(,"S":)";
    matrix(s);
    std::cout << R"(,"minao":)";
    matrix(initial);
    if (freeze)
    {
        std::cout << R"(,"offset_Ha":)" << result.offset << R"(,"core_Ha":)" << result.offset - nuclear
                  << R"(,"active_Ha":)" << result.active << R"(,"core_levels_Ha":[)" << result.levels[0] << ','
                  << result.levels[1] << R"(],"Pc":)";
        matrix(result.core);
    }
    std::cout << "}\n";
}

template <std::size_t N>
void chains(bool quick)
{
    for (const std::string_view scan : {"0.5", "0.9", "1.3", "1.7", "2.1", "2.5"})
    {
        if (!quick || scan == "0.9")
            calculate("H" + std::to_string(N), scan, chain<N>(std::stod(std::string(scan))), false);
    }
}
} // namespace

int main(int argc, char** argv)
try
{
    const std::string_view mode = argc == 2 ? argv[1] : "";
    const bool quick = mode == "--quick";
    if (!quick && mode != "--full")
        throw std::invalid_argument("Usage: hf_hydrogen_diazene --quick | --full");
    ATV::log_init({.console = false});
    std::cout << std::setprecision(17);
    chains<6>(quick);
    if (!quick)
    {
        chains<8>(false);
        chains<10>(false);
        chains<12>(false);
    }
    for (const auto& row : curves::diazene)
    {
        if (quick && row.degrees != "95.641" && row.degrees != "182.0")
            continue;
        const auto atoms = curves::molecule_atoms(row);
        calculate(row.table, row.degrees, atoms, true);
        calculate(row.table, row.degrees, atoms, false);
    }
    std::cout.flush();
    return std::cout ? 0 : 1;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
