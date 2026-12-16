/// @file cpu/planewave/internal/pw_forces.cpp
/// @brief Analytic plane-wave ionic forces (local HF + Ewald + KB nonlocal).

#include "atomiverse/cpu/planewave/internal/pw_forces.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/electronic/smearing.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <span>
#include <stdexcept>
#include <vector>
#include <xtensor-blas/xblas.hpp>
#include <xtensor/containers/xarray.hpp>

namespace ATV {
namespace cpu {
namespace pw {

namespace internal {
namespace {

#ifdef ATV_HAS_MPI
MPI_Datatype mpi_real_type() {
    return sizeof(AccReal) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
}
#endif

struct MpiLayout {
    int rank = 0;
    int nprocs = 1;
    bool active = false;
};

MpiLayout mpi_layout() {
    MpiLayout layout;
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &layout.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &layout.nprocs);
        layout.active = (layout.nprocs > 1);
    }
#endif
    return layout;
}

/// Local Hellmann–Feynman forces [Hartree/Bohr] from rho(G), the
/// canonical NC radial form factor and each atomic phase.
void accumulate_local_forces(std::span<const Vec3> positions,
                             const GVectorList& gv, AccReal omega,
                             std::span<const std::complex<AccReal>> rho,
                             std::span<const std::size_t> atom_species,
                             const std::vector<std::vector<AccReal>>& nc_vg,
                             std::vector<Vec3>& F_ha_bohr) {
    for (int ig = 0; ig < gv.count(); ++ig) {
        AccReal g2 = gv.g[ig].norm_squared();
        if (g2 < AccReal(1e-16))
            continue;
        AccReal Gx = gv.g[ig][0], Gy = gv.g[ig][1], Gz = gv.g[ig][2];
        AccReal rho_r = rho[ig].real();
        AccReal rho_i = rho[ig].imag();

        for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
            AccReal ax = positions[static_cast<std::size_t>(ia)][0];
            AccReal ay = positions[static_cast<std::size_t>(ia)][1];
            AccReal az = positions[static_cast<std::size_t>(ia)][2];
            AccReal phase = Gx * ax + Gy * ay + Gz * az;
            AccReal cosph = std::cos(phase);
            AccReal sinph = std::sin(phase);

            const AccReal vg_atom = nc_vg[atom_species[ia]][ig];
            AccReal scale = omega * vg_atom * (rho_r * sinph + rho_i * cosph);
            F_ha_bohr[static_cast<std::size_t>(ia)] =
                F_ha_bohr[static_cast<std::size_t>(ia)]
                + Vec3{scale * Gx, scale * Gy, scale * Gz};
        }
    }
}

} // namespace

// Nonlocal KB forces for one k-point (declared in pw_forces.h). The
// force+stress path contracts the same moments in nonlocal_frozen_virial
// (frozen_operator_virial.cpp) to reuse the virial's overlaps.
//
// E_nl = Σ_{b,a,lm} w_k f_b D_l |c_lm|^{2} with f_b = `occ_b` (scalar `occ`
// for fixed closed shell / spin, or per-band metallic occupations in
// \([0,2]\)), c = Σ_G β* ψ, β ∝ exp(−i q·R).
// F_Iα = −∂E/∂R_Iα = −Σ 2 D Re(c* ∂c/∂R_α),  ∂c/∂R_α = i Σ q_α β* ψ.
void accumulate_nl_forces_k(const GVectorList& modes,
                            KBProjectorView projectors,
                            const FinalBandBlock& bands,
                            std::vector<Vec3>& F_ha_bohr) {
    if (projectors.empty())
        return;

    using Complex = std::complex<AccReal>;
    using Index = xt::blas_index_t;
    const Index ng = modes.count();
    const Index nb = static_cast<Index>(bands.occupations.size());
    if (projectors.size() != F_ha_bohr.size() || ng <= 0)
        throw std::invalid_argument("PW forces: inconsistent KB geometry");
    std::vector<Complex> derivative, weighted, gradient;
    for (std::size_t atom = 0; atom < projectors.size(); ++atom) {
        for (const auto& projector : projectors[atom]) {
            if (projector.d == 0)
                continue;
            const Index channels = n_m_for_l(projector.l);
            const auto& beta = projector.beta_G;
            if (projector.l < 0 || projector.l > kMaxProjectorAngular
                || beta.dimension() != 2
                || beta.shape(0) != static_cast<std::size_t>(channels)
                || beta.shape(1) != static_cast<std::size_t>(ng))
                throw std::invalid_argument("PW forces: unprepared KB panel");
            derivative.resize(beta.size());
            weighted.resize(channels * nb);
            gradient.resize(channels * nb);
            const auto overlaps = [&](const Complex* panel, Complex* result) {
                cxxblas::gemm<Index>(
                    cxxblas::ColMajor, cxxblas::ConjTrans, cxxblas::NoTrans,
                    channels, nb, ng, Complex{1}, panel, ng,
                    bands.coefficients.data(), ng, Complex{}, result, channels);
            };
            overlaps(beta.data(), weighted.data());
            for (Index band = 0; band < nb; ++band) {
                const AccReal scale =
                    -2 * bands.k_weight * bands.occupations[band] * projector.d;
                for (Index channel = 0; channel < channels; ++channel)
                    weighted[band * channels + channel] *= scale;
            }
            // One derivative panel is rebuilt per axis (O(channels·ng), cheap
            // next to its GEMM) so the scratch stays one panel, not three.
            for (int axis = 0; axis < 3; ++axis) {
                for (Index channel = 0; channel < channels; ++channel)
                    for (Index mode = 0; mode < ng; ++mode) {
                        const auto offset = channel * ng + mode;
                        const auto momentum =
                            modes.g[mode][axis] + modes.kvec[axis];
                        derivative[offset] =
                            Complex(0, -momentum) * beta.data()[offset];
                    }
                overlaps(derivative.data(), gradient.data());
                AccReal force = 0;
                for (std::size_t lane = 0; lane < weighted.size(); ++lane)
                    force +=
                        std::real(std::conj(gradient[lane]) * weighted[lane]);
                F_ha_bohr[atom][axis] += force;
            }
        }
    }
}

std::vector<std::array<double, 3>> pw_forces_from_bands(
    const cpu::Frame& frame, const PWIons& ions,
    const GVectorList& density_modes, std::span<const GVectorList> modes,
    std::span<const KBProjectors> projectors, const FinalBandState& bands,
    const EwaldSummation* ionic, std::vector<Vec3> nonlocal) {
    const int n = frame.nlocal();
    if (n <= 0 || ions.atom_species.size() != static_cast<std::size_t>(n)
        || ions.positions.size() != static_cast<std::size_t>(n)
        || (!projectors.empty() && projectors.size() != modes.size())
        || (!nonlocal.empty()
            && (!projectors.empty()
                || nonlocal.size() != ions.positions.size()))
        || bands.orbital_density_G.size() != density_modes.g.size())
        throw std::invalid_argument(
            "PW band forces: inconsistent geometry/density");

    std::unique_ptr<EwaldSummation> local_ionic;
    if (!ionic) {
        std::vector<Vec3> positions(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            positions[i] = {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
                            frame.span(kAtom_z)[i]};
        local_ionic = std::make_unique<EwaldSummation>(
            positions, ions.ionic_charges, frame.box);
        ionic = local_ionic.get();
    }
    if (ionic->forces_bohr().size() != static_cast<std::size_t>(n))
        throw std::invalid_argument(
            "PW band forces: inconsistent ionic geometry");

    // Only the distributed band contribution is reduced. Orbital density and
    // ionic geometry are already replicated on every participating rank.
    if (nonlocal.empty())
        nonlocal.assign(static_cast<std::size_t>(n), Vec3::zeros());
    for (const auto& block : bands.local_blocks) {
        if (block.occupations.empty())
            continue;
        if (block.ik < 0 || block.ik >= static_cast<int>(modes.size()))
            throw std::invalid_argument("PW band forces: invalid k block");
        const auto& gv = modes[block.ik];
        if (block.coefficients.dimension() != 2
            || block.coefficients.shape(0) != block.occupations.size()
            || block.coefficients.shape(1) != gv.g.size())
            throw std::invalid_argument("PW band forces: coefficient shape");
        if (!projectors.empty())
            accumulate_nl_forces_k(gv, projectors[block.ik], block, nonlocal);
    }
#ifdef ATV_HAS_MPI
    const auto mpi = mpi_layout();
    if (mpi.active) {
        std::vector<AccReal> packed(static_cast<std::size_t>(n * 3));
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d)
                packed[3 * i + d] = nonlocal[i][d];
        MPI_Allreduce(MPI_IN_PLACE, packed.data(), n * 3, mpi_real_type(),
                      MPI_SUM, MPI_COMM_WORLD);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d)
                nonlocal[i][d] = packed[3 * i + d];
    }
#endif
    auto forces = ionic->forces_bohr();
    const auto vloc =
        nc_vloc_to_gspace(ions.species, density_modes, ions.vol_bohr);
    accumulate_local_forces(ions.positions, density_modes, ions.vol_bohr,
                            bands.orbital_density_G, ions.atom_species, vloc,
                            forces);
    // NLCC: the same local contraction with V_xc and the core form factors
    // (QE force_cc).
    if (!ions.core.empty()) {
        if (bands.core_potential_G.size() != density_modes.g.size())
            throw std::invalid_argument(
                "PW band forces: missing final NLCC potential");
        accumulate_local_forces(ions.positions, density_modes, ions.vol_bohr,
                                bands.core_potential_G, ions.atom_species,
                                ions.core.form_factors(), forces);
    }
    const double conversion = units::convert(1.0, units::Force::HartreePerBohr,
                                             units::Force::eVPerAngstrom);
    std::vector<std::array<double, 3>> result(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d)
            result[i][d] = (forces[i][d] + nonlocal[i][d]) * conversion;
    return result;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
