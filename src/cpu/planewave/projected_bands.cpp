#include "atomiverse/cpu/planewave/projected_bands.h"

#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/lowdin_projection.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"

#include <limits>
#include <stdexcept>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::pw
{
namespace
{
// Global real harmonics in order 0,+1,-1,+2,-2 within each shell.
constexpr std::array<int, 5> magnetic{0, 1, -1, 2, -2};
constexpr std::array<const char*, 9> labels{"s", "pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy"};
} // namespace

ProjectedBandsResult ProjectedBands::compute(const PW& method, const Frame& frame) const
{
    internal::require_secondary_scf(method);
#ifdef ATV_HAS_MPI
    // All ranks must agree before the collective final solve, even for a single k point.
    int active = 0;
    int ranks = 1;
    MPI_Initialized(&active);
    if (active)
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1)
        throw std::invalid_argument("ProjectedBands requires one process");
#endif
    PW solver = internal::copy_pw_params(method);
    const auto& scf = solver.calc_energy(frame);
    if (!scf.converged)
        throw std::runtime_error("ProjectedBands: SCF did not converge");
    if (scf.n_kpts_local != scf.n_kpts)
        throw std::invalid_argument("ProjectedBands requires the entire integration mesh");
    const auto& setup = *solver.setup_;
    const auto& ions = setup.ions;
    const auto& mesh = setup.mesh;
    const auto& ws = *solver.workspace_;
    for (std::size_t i = 0; i < ions.positions.size(); ++i)
    {
        const auto& nc = *ions.species[ions.atom_species[i]];
        if (!nc.nwfc)
        {
            throw std::invalid_argument("ProjectedBands: atom " + std::to_string(i) +
                                        " (Z=" + std::to_string(nc.atomic_number) +
                                        ") requires a potential with atomic orbitals (PP_CHI)");
        }
    }
    auto grid = setup.grid();
    grid.local_potential = ws.V_loc_G;
    const auto state = internal::extract_final_bands(grid, ions, mesh, ws.density(), ws.wfc, solver, scf, 0, ws.wfc_k);
    return internal::project_bands(setup, state, method.spin_polarized());
}

ProjectedBandsResult internal::project_bands(const PWSetup& setup, const FinalBandState& state, bool spin_polarized)
{
    const auto& ions = setup.ions;
    const auto& mesh = setup.mesh;
    const auto& scf = state.reference_result;
    ProjectedBandsResult out;
    out.energy_ha = scf.energy_ha;
    out.e_entropy_ha = scf.e_entropy / 2;
    out.scf_converged = scf.converged;
    out.spins = spin_polarized ? std::vector<std::string>{"up", "down"} : std::vector<std::string>{"restricted"};
    out.k_weights = mesh.kg.weights;
    for (const auto& k : mesh.kg.kpoints)
        out.kfrac.push_back({k[0], k[1], k[2]});

    const auto atoms = ions.positions.size();
    std::vector<int> components;
    for (std::size_t i = 0; i < atoms; ++i)
    {
        const auto& nc = *ions.species[ions.atom_species[i]];
        for (int iw = 0; iw < nc.nwfc; ++iw)
        {
            const int l = nc.lchi[iw];
            for (int j = 0; j < internal::n_m_for_l(l); ++j)
            {
                out.atom_indices.push_back(i);
                out.atomic_numbers.push_back(nc.atomic_number);
                out.radial_ordinals.push_back(iw + 1);
                out.angular_momenta.push_back(l);
                out.harmonics.emplace_back(labels[l * l + j]);
                components.push_back(l + magnetic[j]);
            }
        }
    }
    const auto ns = out.spins.size();
    const auto nk = out.kfrac.size();
    const auto na = components.size();
    std::vector<const internal::FinalBandBlock*> blocks(ns * nk);
    for (const auto& block : state.local_blocks)
        blocks.at(block.spin * nk + block.ik) = &block;
    for (const auto* block : blocks)
    {
        if (!block)
            throw std::runtime_error("ProjectedBands: missing spin or k point");
    }
    const auto nb = blocks.front()->epsilon_ha.size();
    for (std::size_t s = 0; s < ns; ++s)
        out.band_counts.push_back(blocks[s * nk]->epsilon_ha.size());
    out.eigenvalues_ha.resize({ns, nk, nb});
    out.eigenvalues_ha.fill(std::numeric_limits<double>::quiet_NaN());
    out.occupations = xt::zeros<double>({ns, nk, nb});
    out.weights = xt::zeros<double>({ns, nk, nb, na});
    out.populations = xt::zeros<double>({ns, atoms});

    std::vector<std::complex<double>> basis;
    for (std::size_t k = 0; k < nk; ++k)
    {
        const auto& modes = mesh.gv_k[k];
        const auto ng = modes.g.size();
        if (na > ng)
            throw std::invalid_argument("ProjectedBands: more atomic orbitals than plane waves, increase the cutoff");
        basis.assign(ng * na, {});
        // Only channels whose projection prefix differs from the Davidson
        // mesh need new radial integrals. Evaluate once per species and k.
        std::vector<std::vector<std::vector<double>>> radial(ions.species.size());
        for (std::size_t a = 0; a < na; ++a)
        {
            const auto i = out.atom_indices[a];
            const auto kind = ions.atom_species[i];
            const auto& nc = *ions.species[kind];
            const int iw = out.radial_ordinals[a] - 1;
            const auto& seed = mesh.atom_wfc_k[k][i][iw].chi_G;
            std::span<const double> chi(seed.data(), seed.size());
            const auto points = nc.cutoff_points();
            if (points != nc.r.size())
            {
                if (radial[kind].empty())
                    radial[kind].resize(nc.nwfc);
                auto& channel = radial[kind][iw];
                if (channel.empty())
                    channel = internal::atomic_radial_transform(modes, nc, iw, ions.vol_bohr, points);
                chi = channel;
            }
            internal::fill_atomic_orbital(modes, chi, out.angular_momenta[a], components[a], ions.positions[i],
                                          std::span(basis).subspan(a * ng, ng));
        }
        internal::LowdinProjection projection(basis, modes.count(), static_cast<int>(na));
        for (std::size_t s = 0; s < ns; ++s)
        {
            const auto& block = *blocks[s * nk + k];
            const auto n = block.epsilon_ha.size();
            if (n != out.band_counts[s] || n > nb)
                throw std::runtime_error("ProjectedBands: inconsistent band count");
            if (!n)
                continue;
            projection.weights({block.coefficients.data(), block.coefficients.size()},
                               {&out.weights(s, k, 0, 0), n * na});
            for (std::size_t b = 0; b < n; ++b)
            {
                out.eigenvalues_ha(s, k, b) = block.epsilon_ha[b];
                out.occupations(s, k, b) = block.occupations[b];
                const auto electrons = block.k_weight * block.occupations[b];
                for (std::size_t a = 0; a < na; ++a)
                    out.populations(s, out.atom_indices[a]) += electrons * out.weights(s, k, b, a);
            }
        }
    }
    return out;
}
} // namespace ATV::cpu::pw
