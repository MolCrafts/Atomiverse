/// Native participant for the periodic E/full-F/stress benchmark.
#include "atomiverse/core/units.h"
#ifdef ATV_HAS_GPW
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "gpw_spectra.h"
#include <xtensor-blas/xlinalg.hpp>
#endif
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#ifdef ATV_HAS_GPW
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace ATV;
using cpu::xc::XCType;

#ifndef ATV_HAS_CUDA
int cuda_unavailable(const std::string& representation) {
    std::cerr << representation
              << " requires a CUDA-enabled benchmark binary\n";
    return 69; // EX_UNAVAILABLE, distinguished from solver errors by the adapter.
}
#endif

XCType functional(const std::string& name) {
    if (name == "SLATERPW92")
        return XCType::SlaterPW92;
    if (name == "PZ81")
        return XCType::PZ81;
    if (name == "LSDA")
        return XCType::LSDA;
    if (name == "BLYP")
        return XCType::BLYP;
    if (name == "PW86PBE")
        return XCType::PW86PBE;
    if (name == "PADE")
        return XCType::PADE;
    if (name == "PBE")
        return XCType::PBE;
    if (name == "PBEsol")
        return XCType::PBEsol;
    if (name == "RevPBE")
        return XCType::RevPBE;
    if (name == "RPBE")
        return XCType::RPBE;
    throw std::invalid_argument("Unsupported periodic benchmark functional");
}

void require_close(double value, double expected, double tolerance,
                   const char* message) {
    if (!(std::abs(value - expected) <= tolerance))
        throw std::runtime_error(message);
}

template <class Result>
void check_quadrature(const Result& result,
                      std::span<const std::array<double, 4>> reference) {
    if (result.k_weights.size() != reference.size()
        || result.k_frac.size() != reference.size())
        throw std::runtime_error("Incomplete GPW k-point quadrature");
    for (std::size_t k = 0; k < reference.size(); ++k) {
        require_close(result.k_weights[k], reference[k][0], 1e-12,
                      "Incorrect GPW quadrature weight");
        for (int d = 0; d < 3; ++d)
            require_close(result.k_frac[k][d], reference[k][d + 1], 1e-12,
                          "Incorrect GPW fractional k point");
    }
}

#ifdef ATV_HAS_GPW
void print_levels(const cpu::gpw::GpwResult& result, const char* source) {
    if (!result.converged || result.eps.size() < 2
        || result.eps_beta.size() != result.eps.size())
        throw std::runtime_error("Incomplete Gamma UKS spectrum");
    std::cout << std::setprecision(17) << "ATV_UKS_" << source << ' '
              << result.e_total;
    for (const auto* spin : {&result.eps, &result.eps_beta}) {
        if (!std::is_sorted(spin->begin(), spin->end()))
            throw std::runtime_error("Unordered Gamma UKS spectrum");
        for (double e : *spin)
            std::cout << ' ' << e;
    }
    std::cout << '\n';
}

// Rebuild H[P] at the published densities to check the finite-SCF fixed point.
template <class Method>
void check_eigenpairs(Method& method, cpu::gpw::GpwDft& probe,
                      const cpu::Frame& frame) {
    using Access = cpu::gpw::internal::GpwDftAccess;
    const auto& r = method.last_result();
    probe.max_iter = 0;
    probe.build(frame);
    const auto& h = Access::run(probe, Access::atoms_from_frame(probe, frame),
                                nullptr, &r.P, &r.P_beta);
    auto check = [&](const auto& H, const auto& C, const auto& eps) {
        const auto n = r.S.shape(0);
        if (C.shape(0) != n || C.shape(1) != eps.size()
            || H.shape() != r.S.shape())
            throw std::runtime_error("Incomplete Gamma UKS eigenvectors");
        const auto sc = xt::linalg::dot(r.S, C);
        const auto hc = xt::linalg::dot(H, C);
        const auto gram = xt::linalg::dot(xt::transpose(C), sc);
        for (std::size_t k = 0; k < eps.size(); ++k) {
            for (std::size_t i = 0; i < n; ++i)
                require_close(hc(i, k), eps[k] * sc(i, k), method.residual_tol,
                              "Gamma UKS eigenpair residual");
            for (std::size_t j = 0; j <= k; ++j)
                require_close(gram(j, k), j == k, 1e-8, "Gamma UKS C^T S C");
        }
    };
    check(h.H_ks, r.C, r.eps);
    check(h.H_ks_beta, r.C_beta, r.eps_beta);
    if constexpr (!std::is_same_v<Method, cpu::gpw::GpwDft>) {
        // run replaces last_result(), so retain both unequal spin densities.
        const auto pa = r.P, pb = r.P_beta;
        method.max_iter = 0;
        const auto& frozen = method.run(frame, nullptr, &pa, &pb);
        if (!frozen.converged || frozen.iters != 0)
            throw std::runtime_error("Expected frozen Gamma UKS result");
        auto compare = [](const auto& actual, const auto& expected) {
            if (actual.shape() != expected.shape())
                throw std::runtime_error("Incomplete frozen UKS Hamiltonian");
            for (std::size_t i = 0; i < expected.size(); ++i)
                require_close(actual.data()[i], expected.data()[i],
                              1e-9 * std::abs(expected.data()[i]),
                              "Frozen UKS Hamiltonian differs from CPU");
        };
        compare(frozen.H_ks, h.H_ks);
        compare(frozen.H_ks_beta, h.H_ks_beta);
    }
}
#endif

template <class Method, class Energy>
void measure(Method& method, cpu::Frame& frame, Energy energy,
             double publication_scale, int stress_size, int spin,
             int expected_electrons, const char* record = "ATV_PERIODIC_RESULT",
             int expected_kpoints = 0,
             std::span<const std::array<double, 4>> reference_quadrature = {},
             bool levels = false) {
    std::array<double, 6> sigma{};
    using cpu::pw::internal::Derivatives;
    constexpr bool is_pw =
        std::is_same_v<std::remove_cvref_t<decltype(method.last_result())>,
                       cpu::pw::PWResult>;
    const bool local_pw = is_pw
                          && (cpu::xc::internal::is_slater_lsda(method.xc)
                              || method.xc == cpu::xc::XCType::SlaterPW92);
    const bool separate_stress = !is_pw || local_pw;
    if (separate_stress)
        method.forces(frame);
    else if constexpr (is_pw)
        sigma = Derivatives::evaluate(method, frame, Derivatives::both);
    const auto& force_result = method.last_result();
    if (!force_result.converged)
        throw std::runtime_error("Force SCF did not converge");
    const double e = energy(force_result);
    require_close(frame.meta.get(kEnergy), e * publication_scale,
                  stress_size == 6 ? 1e-9 : 1e-10,
                  "Force call did not publish its energy to Frame");

    if constexpr (is_pw) {
        require_close(force_result.n_elec_occ, expected_electrons, 1e-8,
                      "Incorrect occupied electron count");
        if (method.smearing == electronic::Smearing::none) {
            require_close(force_result.e_entropy, 0, 0,
                          "Unexpected fractional occupations");
        } else if (!std::isfinite(force_result.e_entropy)
                   || !(force_result.e_entropy < -1e-5)
                   || (spin
                       && (!std::isfinite(force_result.magnetization)
                           || !(std::abs(force_result.magnetization) > 0.1))))
            throw std::runtime_error("Expected nontrivial entropy and spin");
        if (local_pw)
            std::cout << std::setprecision(17) << "ATV_PW_OCCUPATIONS "
                      << force_result.n_elec_occ << ' '
                      << force_result.e_entropy << ' '
                      << force_result.magnetization << '\n';
    } else if (expected_kpoints) {
        if (force_result.n_kpts != expected_kpoints
            || force_result.k_weights.size()
                   != static_cast<std::size_t>(expected_kpoints))
            throw std::runtime_error(
                "GPW did not use the requested k-point mesh");
        if (method.k_gamma_centered
            && std::none_of(force_result.k_frac.begin(),
                            force_result.k_frac.end(), [](const auto& k) {
                                return k[0] == 0 && k[1] == 0 && k[2] == 0;
                            }))
            throw std::runtime_error("GPW Gamma-centered mesh omitted Gamma");
        if (!reference_quadrature.empty()) {
            check_quadrature(force_result, reference_quadrature);
        } else {
            const auto& weights = method.k_point_weights;
            const long double total =
                std::accumulate(weights.begin(), weights.end(), 0.0L);
            for (std::size_t k = 0; k < force_result.k_weights.size(); ++k) {
                const double expected = weights.empty() ? 1.0 / expected_kpoints
                                                        : weights.at(k) / total;
                require_close(force_result.k_weights[k], expected, 1e-12,
                              "Incorrect GPW k-point weight");
                if (!weights.empty())
                    for (int d = 0; d < 3; ++d)
                        require_close(force_result.k_frac.at(k)[d],
                                      method.k_points.at(k)[d], 1e-12,
                                      "Incorrect explicit GPW k point");
            }
        }
        require_close(force_result.n_elec_occ, expected_electrons, 1e-8,
                      "Incorrect occupied electron count");
        if (spin) {
            const auto count = static_cast<std::size_t>(expected_kpoints);
            if (force_result.C_k.size() != count
                || force_result.C_occ_k.size() != count
                || force_result.C_occ_k_beta.size() != count)
                throw std::runtime_error("Missing UKS Bloch occupations");
            for (std::size_t k = 0; k < count; ++k) {
                const auto nb = force_result.C_k[k].shape(0);
                if (force_result.C_occ_k[k].size() != method.n_alpha * nb
                    || force_result.C_occ_k_beta[k].size()
                           != method.n_beta * nb)
                    throw std::runtime_error(
                        "Incorrect occupied Bloch orbital counts");
            }
        }
    } else if (spin) {
#ifdef ATV_HAS_GPW
        if (levels)
            print_levels(force_result, "FORCES");
#endif
        const auto& s = force_result.S;
        const auto& pa = force_result.P;
        const auto& pb = force_result.P_beta;
        if (s.size() == 0 || s.shape()[0] != s.shape()[1]
            || pa.shape() != s.shape() || pb.shape() != s.shape())
            throw std::runtime_error("Missing Gamma UKS density payload");
        double alpha = 0, beta = 0;
        for (std::size_t i = 0; i < s.shape()[0]; ++i)
            for (std::size_t j = 0; j < s.shape()[1]; ++j) {
                alpha += pa(i, j) * s(j, i);
                beta += pb(i, j) * s(j, i);
            }
        const double electrons = frame.nlocal();
        require_close(alpha, (electrons + spin) / 2, 1e-8,
                      "Incorrect alpha count");
        require_close(beta, (electrons - spin) / 2, 1e-8,
                      "Incorrect beta count");
        require_close(force_result.e_entropy, 0, 0,
                      "Unexpected fractional occupations");
        if (!force_result.mulliken_spin.empty()) {
            if (force_result.mulliken_spin.size() != frame.nlocal())
                throw std::runtime_error("Incomplete GPW Mulliken spin output");
            require_close(std::accumulate(force_result.mulliken_spin.begin(),
                                          force_result.mulliken_spin.end(), 0.),
                          alpha - beta, 1e-8,
                          "Inconsistent GPW spin population");
        }
    }

    std::vector<std::array<double, 3>> forces(frame.nlocal());
    for (std::size_t i = 0; i < forces.size(); ++i)
        forces[i] = {frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                     frame.span(kAtom_fz)[i]};
    if constexpr (!is_pw) {
        if (stress_size == 0) {
            std::cout << std::setprecision(17) << record << ' ' << e << ' '
                      << force_result.e_dftu;
            for (const auto& atom : forces)
                for (double f : atom)
                    std::cout << ' '
                              << f / units::kHartreePerBohrInEvPerAngstrom;
            for (const auto& q : force_result.plus_u_occupations)
                for (const auto* block : {&q.alpha, &q.beta})
                    for (double v : *block)
                        std::cout << ' ' << v;
            std::cout << '\n';
            return;
        }
    }
    if (separate_stress)
        sigma = method.stress(frame);
    if (!method.last_result().converged)
        throw std::runtime_error("Stress reference SCF did not converge");
    if constexpr (requires { method.last_result().k_frac; }) {
        if (expected_kpoints && method.last_result().n_kpts != expected_kpoints)
            throw std::runtime_error(
                "GPW stress used a different k-point mesh");
        if (!reference_quadrature.empty())
            check_quadrature(method.last_result(), reference_quadrature);
    }
    require_close(energy(method.last_result()), e, 1e-8,
                  "Force and stress SCFs disagree on energy");
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        require_close(frame.meta.get(kStress)[i], sigma[i] * frame.box.volume(),
                      1e-10, "Stress call did not publish its virial to Frame");
        if (i >= static_cast<std::size_t>(stress_size))
            require_close(sigma[i], 0, 0, "Unexpected GPW shear");
    }

    // A single structured record on the native solver's ordinary log stream.
    std::cout << std::setprecision(17) << record << ' ' << e;
    for (const auto& atom : forces)
        for (const double f : atom)
            std::cout << ' ' << f / units::kHartreePerBohrInEvPerAngstrom;
    for (int i = 0; i < stress_size; ++i)
        std::cout << ' '
                  << (stress_size == 6
                          ? sigma[i]
                          : sigma[i] / units::kHartreePerBohr3InEvPerAngstrom3);
    std::cout << '\n';
}

} // namespace

int main() {
    try {
        std::cin.exceptions(std::ios::badbit | std::ios::failbit);
        std::string representation, xc, cutoff_token;
        double tol = 0;
        int max_iter = 0, spin = 0, n = 0;
        std::cin >> representation >> xc >> cutoff_token >> tol >> max_iter
            >> spin >> n;
        if (n <= 0)
            throw std::invalid_argument("Expected a nonempty periodic Frame");
        cpu::Frame frame(n);
        Mat3 cell{};
        for (int vector = 0; vector < 3; ++vector)
            for (int axis = 0; axis < 3; ++axis)
                std::cin >> cell(axis, vector);
        frame.box.set_cell(cell);
        for (int i = 0; i < n; ++i) {
            int atomic_number = 0;
            double mass = 0, x = 0, y = 0, z = 0;
            std::cin >> atomic_number >> mass >> x >> y >> z;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = atomic_number;
            frame.span(kAtom_mass)[i] = mass;
            frame.span(kAtom_x)[i] = x;
            frame.span(kAtom_y)[i] = y;
            frame.span(kAtom_z)[i] = z;
        }
        if (representation == "pw" || representation == "pw.cuda") {
            const double cutoff = std::stod(cutoff_token);
            int expected_electrons = 0, extra_bands = 0;
            int fermi_dirac = 0, n_potentials = 0;
            double degauss = 0, mix_beta = 0;
            std::cin >> expected_electrons >> degauss >> extra_bands >> mix_beta
                >> fermi_dirac >> n_potentials;
            std::vector<
                std::shared_ptr<const electronic::NormConservingPotential>>
                potentials;
            for (int i = 0; i < n_potentials; ++i) {
                int z = 0;
                std::string kind, source;
                std::cin >> z >> kind >> source;
                if (kind == "gth") {
                    potentials.push_back(
                        std::make_shared<cpu::pw::GthPseudopotential>(
                            static_cast<molrs::Element>(z), source));
                } else if (kind == "upf") {
                    potentials.push_back(
                        std::make_shared<cpu::pw::UpfPseudopotential>(source));
                    if (potentials.back()->atomic_number() != z)
                        throw std::invalid_argument(
                            "UPF element does not match the deck");
                } else {
                    throw std::invalid_argument("Expected gth or upf provider");
                }
            }
            // PW.fft_grid: the deck's explicit nr1/nr2/nr3, or 0 0 0 for
            // automatic sizing.
            std::array<int, 3> fft_grid{};
            std::cin >> fft_grid[0] >> fft_grid[1] >> fft_grid[2];
            auto run_pw = [&](auto& method) {
                method.fft_grid = fft_grid;
                method.spin_polarized = spin != 0;
                method.multiplicity = spin + 1;
                if (fermi_dirac)
                    method.smearing = electronic::Smearing::fermi_dirac;
                method.max_iter = max_iter;
                method.tol = tol;
                method.degauss = degauss;
                method.extra_bands = extra_bands;
                method.mix_beta = mix_beta;
                measure(
                    method, frame, [](const auto& r) { return r.energy_ha; },
                    2 * cpu::pw::qe_units::rydberg_to_ev, 6, spin,
                    expected_electrons);
            };
            if (representation == "pw") {
                cpu::pw::PW method{std::move(potentials), cutoff, 1,
                                   functional(xc)};
                run_pw(method);
            } else {
#ifdef ATV_HAS_CUDA
                cuda::pw::PW method{std::move(potentials), cutoff, 1,
                                    functional(xc)};
                run_pw(method);
#else
                return cuda_unavailable(representation);
#endif
            }
#ifdef ATV_HAS_GPW
        } else if (representation == "gpw" || representation == "gpw.cuda") {
            const auto element =
                static_cast<molrs::Element>(frame.span(kAtom_atomic_number)[0]);
            std::string potential, basis, rel_cutoff, progression_factor;
            double eps_default, strain_step, seed_shift_bohr;
            int diis_depth, ngrids = 0, expected_electrons;
            const bool default_grid = cutoff_token == "default";
            bool commensurate;
            int k_mesh[3];
            std::array<int, 3> first_atom_image{};
            std::cin >> potential >> basis >> eps_default >> diis_depth
                >> strain_step;
            if (!default_grid)
                std::cin >> ngrids;
            std::cin >> rel_cutoff >> progression_factor >> commensurate;
            int count;
            if (!(std::cin >> count) || count < 0
                || (count && count != ngrids - 1))
                throw std::invalid_argument(
                    "Invalid number of GPW subgrid cutoffs");
            std::vector<double> subgrid_cutoffs(count);
            for (double& cutoff_value : subgrid_cutoffs)
                if (!(std::cin >> cutoff_value))
                    throw std::invalid_argument("Missing GPW subgrid cutoff");
            for (int& subdivision : k_mesh)
                std::cin >> subdivision;
            std::cin >> expected_electrons;
            for (int& image : first_atom_image)
                std::cin >> image;
            std::cin >> seed_shift_bohr;
            std::vector<std::array<double, 3>> points;
            std::vector<double> weights;
            bool spectra = false, grid_local = true;
            int samples = 0, spectral_levels = 0, alpha = 2, beta = 1;
            double degauss = 0, mix = 0;
            int extra_bands = 0;
            std::string projector;
            double u_ev = 0;
            bool gamma_centered = false, inversion = false, levels = false;
            std::vector<std::array<double, 4>> reference_quadrature;
            while (!std::cin.eof()) {
                std::cin >> std::ws;
                if (std::cin.eof())
                    break;
                std::string option;
                std::cin >> option;
                if (option == "spectra") {
                    std::cin >> samples >> spectral_levels >> alpha >> beta
                        >> degauss >> extra_bands >> mix;
                    if (representation == "gpw.cuda")
                        throw std::invalid_argument(
                            "CUDA GPW spectra require resident SCF and "
                            "occupations");
                    if (!std::cin || spectra || samples < 0 || samples == 1
                        || spectral_levels < 0 || degauss < 0 || extra_bands < 0
                        || !(mix > 0 && mix <= 1)
                        || alpha + beta != expected_electrons
                        || (!spin && alpha != beta) || seed_shift_bohr != 0)
                        throw std::invalid_argument(
                            "Invalid GPW spectral case");
                    spectra = true;
                } else if (option == "analytic_local") {
                    grid_local = false;
                } else if (option == "levels") {
                    levels = true;
                } else if (option == "plus_u") {
                    std::cin >> projector >> u_ev;
                    if (projector != "net" && projector != "gross"
                        && projector != "none")
                        throw std::invalid_argument("Unknown H s projector");
                } else if (option == "gamma_centered") {
                    gamma_centered = true;
                } else if (option == "general") {
                    int count;
                    std::cin >> count;
                    if (count < 1)
                        throw std::invalid_argument(
                            "An explicit GPW mesh needs at least one k point");
                    for (int i = 0; i < count; ++i) {
                        std::array<double, 3> point;
                        double weight;
                        std::cin >> point[0] >> point[1] >> point[2] >> weight;
                        points.push_back(point);
                        weights.push_back(weight);
                    }
                } else if (option == "inversion" || option == "full") {
                    int count;
                    std::cin >> count;
                    if (count < 1 || !reference_quadrature.empty())
                        throw std::invalid_argument(
                            "Invalid GPW reference quadrature");
                    inversion = option == "inversion";
                    reference_quadrature.resize(count);
                    for (auto& point : reference_quadrature)
                        for (double& value : point)
                            std::cin >> value;
                } else {
                    throw std::invalid_argument("Unknown GPW mesh option: "
                                                + option);
                }
            }
            if (spectra && !projector.empty())
                throw std::invalid_argument("GPW spectra with +U unavailable");
            const bool szv =
                element == molrs::Element::H && basis == "SZV-GTH-PADE";
            cpu::gpw::GaussianBasis orbital(element,
                                            szv ? "DZV-GTH-PADE" : basis);
            if (szv) {
                // The first DZV column is the complete H SZV contraction.
                auto set = orbital.sets.at(0);
                for (int i = 0; i < set.nexp(); ++i)
                    set.coef[i] = set.coef_at(i, 0);
                set.coef.resize(set.nexp());
                set.nshell[0] = set.ncoef = 1;
                orbital = cpu::gpw::GaussianBasis(element, basis, {set});
            }
            const std::vector<cpu::gpw::Kind> kinds{
                {element, std::move(orbital),
                 cpu::gpw::GthPotential(element, potential)}};
            const auto energy = [](const auto& r) { return r.e_total; };
            const auto xc_type = functional(xc);
            auto configure = [&](auto& method) {
                if (spin && spectra) {
                    method.n_alpha = alpha;
                    method.n_beta = beta;
                } else if (spin) {
                    // The UKS decks use neutral hydrogen with one electron per atom.
                    if (element != molrs::Element::H || spin < 0 || spin > n
                        || (n - spin) % 2 != 0)
                        throw std::invalid_argument(
                            "Invalid neutral hydrogen spin");
                    method.n_beta = (n - spin) / 2;
                    method.n_alpha = n - method.n_beta;
                }
                method.max_iter = max_iter;
                method.tol = tol;
                method.nonperiodic = false;
                method.local_pp_on_grid = grid_local;
                method.use_ot = false;
                if (!default_grid)
                    method.ngrids = ngrids;
                if (rel_cutoff != "default")
                    method.rel_cutoff = std::stod(rel_cutoff);
                if (progression_factor != "default")
                    method.progression_factor = std::stod(progression_factor);
                method.commensurate = commensurate;
                std::copy_n(k_mesh, 3, method.k_mesh);
                method.k_time_reversal = inversion;
                method.k_gamma_centered = gamma_centered;
                method.k_points = points;
                method.k_point_weights = weights;
                method.eps_default = eps_default;
                method.diis_depth = diis_depth;
                method.stress_strain_h = strain_step;
                method.stress_axes = {true, true, true};
            };
            auto run_gpw = [&]<class Method>(bool run_only) {
                Method method = default_grid
                                    ? Method{kinds, xc_type}
                                    : Method{kinds, std::stod(cutoff_token),
                                             xc_type, subgrid_cutoffs};
                configure(method);
                if constexpr (std::is_same_v<Method, cpu::gpw::GpwDft>) {
                    if (spectra) {
                        if (!spin)
                            method.n_occ = alpha;
                        method.extra_bands = extra_bands;
                        method.mix = mix;
                        if (degauss > 0) {
                            method.smearing = electronic::Smearing::fermi_dirac;
                            method.degauss = degauss;
                        }
                        method.build(frame);
                        measure_spectrum<cpu::gpw::Bands, cpu::gpw::Dos>(
                            method, frame, samples, spectral_levels);
                        if (!reference_quadrature.empty())
                            check_quadrature(method.last_result(),
                                             reference_quadrature);
                        return;
                    }
                }
                if (!projector.empty()) {
                    if constexpr (requires { method.plus_u; }) {
                        using enum cpu::gpw::PlusUProjector;
                        if (projector != "none")
                            method.plus_u.emplace_back(
                                molrs::Element::H, 0, u_ev,
                                projector == "net" ? NetMulliken
                                                   : GrossMulliken);
                        method.residual_tol = tol;
                        method.build(frame);
                        method.run(frame);
                        const double initial = method.last_result().e_total;
                        if (!method.last_result().converged)
                            throw std::runtime_error(
                                "Net/gross SCF did not converge");
                        require_close(frame.meta.get(kEnergy),
                                      initial * units::kHartreeInEv, 1e-10,
                                      "Run energy publication");
                        measure(method, frame, energy, units::kHartreeInEv, 0,
                                spin, expected_electrons);
                        require_close(method.last_result().e_total, initial,
                                      1e-8, "Run and forces disagree");
                        return;
                    } else
                        throw std::invalid_argument("GPW +U unavailable");
                }
                auto& first_x = frame.span(kAtom_x)[0];
                const auto target_x = first_x;
                first_x += seed_shift_bohr * units::kBohrInAngstrom;
                method.build(frame);
                if (run_only) {
                    require_close(method.residual_tol, 1e-5, 0,
                                  "Unexpected GPW residual threshold");
                    print_levels(method.run(frame), "RUN");
                    cpu::gpw::GpwDft probe{kinds, method.cutoff_ry, xc_type,
                                           subgrid_cutoffs};
                    configure(probe);
                    check_eigenpairs(method, probe, frame);
                    first_x = target_x;
                    return;
                }
                if (seed_shift_bohr != 0) {
                    measure(method, frame, energy, units::kHartreeInEv, 3, spin,
                            0, "ATV_PERIODIC_INITIAL");
                    first_x = target_x;
                }
                int nk = k_mesh[0] * k_mesh[1] * k_mesh[2];
                if (!points.empty())
                    nk = static_cast<int>(points.size());
                if (!reference_quadrature.empty())
                    nk = static_cast<int>(reference_quadrature.size());
                const bool bloch =
                    nk > 1 || !points.empty() || !reference_quadrature.empty();
                measure(method, frame, energy, units::kHartreeInEv, 3, spin,
                        expected_electrons, "ATV_PERIODIC_RESULT",
                        bloch ? nk : 0, reference_quadrature, levels);
                if (first_atom_image != std::array<int, 3>{}) {
                    frame.span(kAtom_x)[0] += first_atom_image[0] * cell(0, 0);
                    frame.span(kAtom_y)[0] += first_atom_image[1] * cell(1, 1);
                    frame.span(kAtom_z)[0] += first_atom_image[2] * cell(2, 2);
                    method.build(frame);
                    measure(method, frame, energy, units::kHartreeInEv, 3, spin,
                            0, "ATV_PERIODIC_TRANSLATED");
                }
            };
            // Probe levels on a fresh method before the independent forces call.
            for (bool run_only : {true, false}) {
                if (run_only && !levels)
                    continue;
                if (representation == "gpw")
                    run_gpw.operator()<cpu::gpw::GpwDft>(run_only);
                else
#ifdef ATV_HAS_CUDA
                    run_gpw.operator()<cuda::gpw::GpwDft>(run_only);
#else
                    return cuda_unavailable(representation);
#endif
            }
#endif
        } else {
            throw std::invalid_argument("Unsupported periodic method");
        }
    } catch (const std::exception& error) {
        std::cerr << "periodic DFT: " << error.what() << '\n';
        return 1;
    }
}
