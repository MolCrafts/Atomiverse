#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"

#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/mp1_fill.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/electronic/smearing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <stdexcept>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::pw::internal
{
namespace
{
using Complex = std::complex<AccReal>;
struct Layout
{
    int rank = 0, size = 1;
};
Layout layout()
{
    Layout value;
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &value.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &value.size);
    }
#endif
    return value;
}
void reduce_sum([[maybe_unused]] AccReal* values, [[maybe_unused]] int n, [[maybe_unused]] const Layout& mpi)
{
#ifdef ATV_HAS_MPI
    if (mpi.size > 1)
        MPI_Allreduce(MPI_IN_PLACE, values, n, sizeof(AccReal) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT, MPI_SUM,
                      MPI_COMM_WORLD);
#endif
}
std::vector<Complex> copy(const xt::xarray<Complex>& values) { return {values.begin(), values.end()}; }
// Only the frozen input density and trial orbitals are copied into scratch.
void scratch_from_reference(PWWorkspace& out, PWGridView grid, std::span<const Vec3> positions, PWDensityView reference,
                            const xt::xarray<Complex>& trial, bool spin)
{
    out.bind({grid.modes});
    out.fft_nx = grid.modes.nx;
    out.fft_ny = grid.modes.ny;
    out.fft_nz = grid.modes.nz;
    out.omega = grid.volume;
    out.atom_pos_bohr = positions;
    out.V_loc_G = grid.local_potential;
    out.core_G = grid.core_density;
    out.wfc = trial;
    out.nspin = spin ? 2 : 1;
    out.fft = std::make_unique<FFTPlan3D>(out.fft_nx, out.fft_ny, out.fft_nz);
    out.nr = out.fft->nr();
    out.nc = out.fft->nc();
    const auto n = static_cast<std::size_t>(out.n_g);
    out.rho_G.resize({n});
    std::ranges::copy(reference.total, out.rho_G.begin());
    out.V_H_G = xt::zeros<Complex>({n});
    out.V_xc_G = xt::zeros<Complex>({n});
    out.V_eff_G = xt::zeros<Complex>({n});
    if (spin)
    {
        out.rho_spin_G.assign(reference.spin.begin(), reference.spin.end());
        out.V_xc_spin_G.resize(2);
        for (auto& channel : out.V_xc_spin_G)
            channel = xt::zeros<Complex>({n});
    }
}

/// Bands filled, needed by the SCF filling and solved here.
struct FinalBandCounts
{
    std::array<int, 2> occupied; // Of each spin channel; closed shells use the first.
    int scf;
    int solved;
};

FinalBandCounts count_final_bands(PWGridView grid, const PWIons& ions, const PWKMesh& mesh, PWDensityView density_ref,
                                  const PW& method, int final_band_count)
{
    const bool spin = method.spin_polarized();
    const bool smear = method.smearing() != electronic::Smearing::none;
    const int nk = static_cast<int>(mesh.kg.kpoints.size());
    if (nk < 1 || mesh.gv_k.size() != static_cast<std::size_t>(nk) ||
        mesh.kg.weights.size() != static_cast<std::size_t>(nk) || ions.species.empty() ||
        density_ref.total.size() != grid.modes.g.size() || grid.modes.nx < 1 || grid.modes.ny < 1 ||
        grid.modes.nz < 1 || grid.local_potential.size() != grid.modes.g.size() || !(grid.volume > 0))
        throw std::invalid_argument("PW final bands: incomplete accepted geometry");
    int na = ions.n_elec / 2;
    int nb = na;
    if (spin)
    {
        const auto occupied = collinear_occupations(ions.n_elec, method.multiplicity(), "PW final bands");
        if (density_ref.spin.size() != 2)
            throw std::invalid_argument("PW final bands: incompatible spin state");
        na = occupied[0];
        nb = occupied[1];
        for (const auto& channel : density_ref.spin)
        {
            if (channel.size() != grid.modes.g.size())
                throw std::invalid_argument("PW final bands: spin density shape");
        }
    }
    else if (!smear)
    {
        require_closed_shell(ions.n_elec, "PW final bands");
    }
    int bands = std::max(spin ? std::max(na, nb) : ions.n_elec / 2, 1);
    if (smear)
        bands = std::max(bands, std::max((ions.n_elec + 1) / 2, 1) + method.extra_bands());
    if (final_band_count < 0 || (final_band_count && final_band_count < bands))
        throw std::invalid_argument("PW final bands: requested bands omit filling states");
    const int solved = std::max(bands, final_band_count);
    for (const auto& gv : mesh.gv_k)
    {
        if (gv.count() < solved)
            throw std::invalid_argument("PW final bands: bands exceed full G basis");
    }
    return {{na, nb}, bands, solved};
}

/// Copy the finite eigenpairs of the solver into the block.
void store_eigenpairs(const PWWorkspace& orbitals, int bands, FinalBandBlock& block)
{
    if (orbitals.eigenvalues.size() != static_cast<std::size_t>(bands) || orbitals.wfc.dimension() != 2 ||
        orbitals.wfc.shape(0) != static_cast<std::size_t>(bands) ||
        orbitals.wfc.shape(1) != static_cast<std::size_t>(orbitals.n_g))
        throw std::runtime_error("PW final bands: incomplete eigenspectrum");
    block.coefficients = orbitals.wfc;
    block.epsilon_ha.assign(orbitals.eigenvalues.begin(), orbitals.eigenvalues.end());
    for (const auto eigenvalue : block.epsilon_ha)
    {
        if (!std::isfinite(eigenvalue))
            throw std::runtime_error("PW final bands: nonfinite eigenvalue");
    }
    for (const auto coefficient : block.coefficients)
    {
        if (!std::isfinite(coefficient.real()) || !std::isfinite(coefficient.imag()))
            throw std::runtime_error("PW final bands: nonfinite coefficient");
    }
}

/// Apply H independently to every orbital and check norm and residual.
/// @return Largest residual norm [Ha].
AccReal certify_orbitals(const PWWorkspace& check, const PWWorkspace& orbitals, std::span<const AccReal> energies,
                         AccReal target, fftw_complex* work)
{
    AccReal worst = 0;
    // Recompute H on the full sphere, independently of the Ritz images.
    // Contract β D (β† Ψ) for all bands together so each pass reuses β.
    std::vector<Complex> images(orbitals.wfc.size());
    pw_apply_h(check, orbitals.wfc.data(), images.data(), work, static_cast<int>(energies.size()));
    for (std::size_t b = 0; b < energies.size(); ++b)
    {
        const auto* c = orbitals.wfc.data() + b * orbitals.n_g;
        const auto* hpsi = images.data() + b * orbitals.n_g;
        AccReal norm2 = 0;
        AccReal coefficient_norm2 = 0;
        for (int g = 0; g < orbitals.n_g; ++g)
        {
            norm2 += std::norm(hpsi[g] - energies[b] * c[g]);
            coefficient_norm2 += std::norm(c[g]);
        }
        if (!std::isfinite(coefficient_norm2) ||
            std::abs(coefficient_norm2 - static_cast<AccReal>(1)) > static_cast<AccReal>(1e-8))
            throw std::runtime_error("PW final bands: orbital normalization incomplete");
        if (!std::isfinite(norm2))
            throw std::runtime_error("PW final bands: nonfinite orbital residual");
        if (std::sqrt(norm2) > target)
        {
            throw std::runtime_error("PW final bands: auxiliary "
                                     "eigenproblem incomplete");
        }
        worst = std::max(worst, std::sqrt(norm2));
    }
    return worst;
}

/// Common Fermi level and occupations of all spin channels and k points.
void fill_smeared_bands(FinalBandState& result, std::vector<AccReal> spectrum, int n_elec, const PWKMesh& mesh,
                        const PW& method, int bands, const Layout& mpi)
{
    const bool spin = method.spin_polarized();
    const int ns = spin ? 2 : 1;
    const int nk = static_cast<int>(mesh.kg.kpoints.size());
    reduce_sum(spectrum.data(), static_cast<int>(spectrum.size()), mpi);
    std::vector<AccReal> weights(spectrum.size());
    for (int s = 0; s < ns; ++s)
    {
        for (int ik = 0; ik < nk; ++ik)
            std::fill_n(weights.begin() + static_cast<std::ptrdiff_t>(s * nk + ik) * bands, bands, mesh.kg.weights[ik]);
    }
    const AccReal width = method.degauss() * rounded_units::rydberg_to_hartree;
    const AccReal degeneracy = spin ? 1 : 2;
    result.auxiliary_mu_ha = electronic::find_fermi_level(spectrum, weights, static_cast<AccReal>(n_elec), width,
                                                          method.smearing(), method.mp_order(), degeneracy);
    if (!spin && method.smearing() == electronic::Smearing::fermi_dirac)
    {
        result.auxiliary_mu_ha = RestrictedBands::refine_mu(spectrum, weights, n_elec, width, result.auxiliary_mu_ha);
    }
    auto fill = fill_pw_spectrum(spectrum, weights, result.auxiliary_mu_ha, width, method.smearing(), method.mp_order(),
                                 degeneracy, n_elec);
    result.auxiliary_entropy = fill.entropy;
    result.auxiliary_electron_count = fill.n_occ;
    for (auto& block : result.local_blocks)
    {
        const auto begin = fill.occ.begin() + static_cast<std::ptrdiff_t>(block.spin * nk + block.ik) * bands;
        block.occupations.assign(begin, begin + bands);
    }
    if (spin)
    {
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int b = 0; b < bands; ++b)
            {
                const auto beta = fill.occ[(nk + ik) * bands + b];
                result.minority.observe(beta);
                result.auxiliary_magnetization += mesh.kg.weights[ik] * (fill.occ[ik * bands + b] - beta);
            }
        }
    }
    if (spin)
    {
        result.eigenvalues_ha = std::move(spectrum);
        result.occupations = std::move(fill.occ);
    }
}

/// Occupied density of every spin channel, summed over the ranks.
void accumulate_orbital_density(FinalBandState& result, PWWorkspace& orbitals, DensityBuilder& density,
                                const GVectorList& modes, const PWKMesh& mesh, int ns, const Layout& mpi)
{
    result.orbital_density_G.assign(modes.g.size(), Complex{});
    for (int s = 0; s < ns; ++s)
    {
        if (s == 1 && result.minority.empty())
        {
            result.orbital_spin_density_G.emplace_back(modes.g.size(), Complex{});
            continue;
        }
        orbitals.bind({modes});
        density.begin(orbitals);
        for (const auto& block : result.local_blocks)
        {
            if (block.spin != s || block.occupations.empty())
                continue;
            orbitals.bind(mesh.point(block.ik));
            orbitals.wfc = block.coefficients;
            orbitals.eigenvalues.resize({block.epsilon_ha.size()});
            std::ranges::copy(block.epsilon_ha, orbitals.eigenvalues.begin());
            density.accumulate_kpoint(orbitals, block.k_weight, static_cast<int>(block.occupations.size()),
                                      block.occupations.data());
        }
        reduce_sum(density.accumulation(), orbitals.nr, mpi);
        orbitals.bind({modes});
        xt::xarray<Complex> rho;
        density.extract(orbitals, rho);
        if (ns == 2)
            result.orbital_spin_density_G.push_back(copy(rho));
        for (std::size_t g = 0; g < result.orbital_density_G.size(); ++g)
            result.orbital_density_G[g] += rho[g];
    }
}

/// ‖n_orbital − n_reference‖₂ over the density sphere, summed over the spins.
AccReal density_mismatch(const FinalBandState& result)
{
    AccReal mismatch2 = 0;
    if (!result.orbital_spin_density_G.empty())
    {
        for (int s = 0; s < 2; ++s)
        {
            for (std::size_t g = 0; g < result.orbital_density_G.size(); ++g)
                mismatch2 += std::norm(result.orbital_spin_density_G[s][g] - result.reference_spin_density_G[s][g]);
        }
    }
    else
    {
        for (std::size_t g = 0; g < result.orbital_density_G.size(); ++g)
            mismatch2 += std::norm(result.orbital_density_G[g] - result.reference_density_G[g]);
    }
    return std::sqrt(mismatch2);
}

void step_xc(XCBuilder& xc, PWWorkspace& ws, const PW& method)
{
    if (method.spin_polarized())
    {
        xc.step_spin(ws, method.xc());
    }
    else
    {
        xc.step(ws, method.xc());
    }
}

void load_seed(PWWorkspace& orbitals, const xt::xarray<Complex>& seed, int scf_bands)
{
    if (seed.dimension() != 2 || seed.shape(0) < static_cast<std::size_t>(scf_bands) ||
        seed.shape(1) != static_cast<std::size_t>(orbitals.n_g))
        throw std::invalid_argument("PW final bands: invalid local seed shape");
    orbitals.wfc = seed;
}

/// Throw on every rank when the band solve of one rank failed.
void synchronize_failure(const std::exception_ptr& failure, const Layout& mpi)
{
    int failed = failure ? 1 : 0;
#ifdef ATV_HAS_MPI
    if (mpi.size > 1)
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (failed)
    {
        if (mpi.size == 1 && failure)
            std::rethrow_exception(failure);
        throw std::runtime_error("PW final bands: auxiliary completion failed on at least one rank");
    }
}

/// V_xc[n + ρ_c] of the final orbital density n for the core force; the
/// Hamiltonian used the reference density.
std::vector<Complex> final_core_potential(const FinalBandState& state, XCBuilder& xc, PWWorkspace& ws, const PW& method)
{
    if (method.spin_polarized())
    {
        for (int s = 0; s < 2; ++s)
            std::ranges::copy(state.orbital_spin_density_G[s], ws.rho_spin_G[s].begin());
    }
    else
    {
        std::ranges::copy(state.orbital_density_G, ws.rho_G.begin());
    }
    step_xc(xc, ws, method);
    return copy(ws.V_xc_G);
}
} // namespace

FinalBandState extract_final_bands(PWGridView grid, const PWIons& ions, const PWKMesh& mesh, PWDensityView density_ref,
                                   const xt::xarray<Complex>& trial, const PW& method, const PWResult& reference,
                                   int final_band_count, std::span<const xt::xarray<Complex>> trial_k)
{
    const AccReal target = band_residual_target(method.tol());
    if (!(target > 0) || !std::isfinite(target))
        throw std::invalid_argument("PW final bands: positive finite tolerance required");
    const bool spin = method.spin_polarized();
    const bool smear = method.smearing() != electronic::Smearing::none;
    const int nk = static_cast<int>(mesh.kg.kpoints.size());
    const int ns = spin ? 2 : 1;
    const auto counts = count_final_bands(grid, ions, mesh, density_ref, method, final_band_count);
    const int bands = counts.solved;
    if (!trial_k.empty() && trial_k.size() != ns * mesh.kg.kpoints.size())
        throw std::invalid_argument("PW final bands: invalid spin/k seed count");
    const auto mpi = layout();
    FinalBandState result;
    if (!smear && spin)
        result.fixed_spin_occupations = FixedSpinOccupations{counts.occupied[0], counts.occupied[1]};
    result.reference_result = reference;
    result.reference_density_G.assign(density_ref.total.begin(), density_ref.total.end());
    if (spin)
    {
        for (const auto& channel : density_ref.spin)
            result.reference_spin_density_G.push_back(copy(channel));
    }
    PWWorkspace ws;
    PWWorkspace compact;
    PoissonSolver poisson;
    XCBuilder xc(method.rounded_pw92());
    xc.configure_spin(method);
    VeffBuilder veff;
    // The independent recheck below rejects any band above `target`; solve
    // with the shared final-solve margin (convergence.h). Fixed spin
    // also solves virtual minority bands up to the majority count.
    // Retain clustered roots across restarts for spin and smeared fillings.
    DavidsonSolver davidson(bands, final_band_solve_target(target, !spin && !smear), kFinalSolveSweeps, spin || smear);
    DensityBuilder density;
    std::vector<AccReal> spectrum(smear ? ns * nk * bands : 0, static_cast<AccReal>(0));
    std::exception_ptr failure;
    try
    {
        scratch_from_reference(ws, grid, ions.positions, density_ref, trial, spin);
        xc.prepare(ws);
        veff.prepare(ws);
        auto& orbitals = prepare_band_workspace(ws, compact, mesh.gv_k);
        if (compact.fft)
            compact.wfc = std::move(ws.wfc);
        davidson.prepare(orbitals);
        density.prepare(orbitals);
        poisson.step(ws);
        step_xc(xc, ws, method);
        // Fixed closed shells certify against the requested density grid.
        // Other paths reuse the alias-free orbital grid for the scalar FFT.
        auto& check = !spin && !smear ? ws : orbitals;
        device::FftBuffer<fftw_complex> residual_work(static_cast<std::size_t>(check.nr));
        for (int s = 0; s < ns; ++s)
        {
            ws.bind({grid.modes});
            if (spin)
                ws.V_xc_G = ws.V_xc_spin_G[s];
            // The orbital grid resolves every V_eff(G - G') matrix element.
            // Reapply H independently below with the unpruned scalar FFT.
            if (&check != &orbitals)
                veff.step(ws);
            veff.step(ws, &orbitals);
            for (int ik = mpi.rank; ik < nk; ik += mpi.size)
            {
                FinalBandBlock block;
                block.spin = s;
                block.ik = ik;
                block.k_weight = mesh.kg.weights[ik];
                if (!smear && counts.occupied[s] == 0)
                {
                    block.coefficients = xt::zeros<Complex>({static_cast<std::size_t>(0), mesh.gv_k[ik].g.size()});
                    result.local_blocks.push_back(std::move(block));
                    continue;
                }
                orbitals.bind(mesh.point(ik));
                if (!trial_k.empty())
                {
                    load_seed(orbitals, trial_k[s * nk + ik], counts.scf);
                }
                davidson.step(orbitals);
                ++result.local_band_solves;
                store_eigenpairs(orbitals, bands, block);
                if (smear)
                {
                    std::ranges::copy(block.epsilon_ha,
                                      spectrum.begin() + static_cast<std::ptrdiff_t>(s * nk + ik) * bands);
                }
                else
                {
                    block.occupations.assign(bands, 0);
                    std::fill_n(block.occupations.begin(), counts.occupied[s], spin ? 1 : 2);
                }
                check.bind(mesh.point(ik));
                result.max_local_eigen_residual_ha =
                    std::max(result.max_local_eigen_residual_ha,
                             certify_orbitals(check, orbitals, block.epsilon_ha, target, residual_work.data()));
                result.local_blocks.push_back(std::move(block));
            }
        }
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    synchronize_failure(failure, mpi);
    if (smear)
    {
        fill_smeared_bands(result, std::move(spectrum), ions.n_elec, mesh, method, bands, mpi);
    }
    else
    {
        if (spin && counts.occupied[1] > 0)
            result.minority.observe(1);
        result.auxiliary_electron_count = ions.n_elec;
        result.auxiliary_magnetization = spin ? counts.occupied[0] - counts.occupied[1] : 0;
    }
    auto& orbitals = compact.fft ? compact : ws;
    accumulate_orbital_density(result, orbitals, density, grid.modes, mesh, ns, mpi);
    ws.bind({grid.modes});
    if (!ws.core_G.empty())
        result.core_potential_G = final_core_potential(result, xc, ws, method);
    result.density_mismatch_l2 = density_mismatch(result);
    return result;
}
} // namespace ATV::cpu::pw::internal
