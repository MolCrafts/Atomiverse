/// @file cpu/scf/internal/sap_guess.cpp
/// @brief SapGuess — V_SAP quadrature on the molecular grid + F = T + V_SAP.

#include "atomiverse/cpu/scf/internal/sap_guess.h"

#include <array>
#include <cmath>
#include <stdexcept>

#include <omp.h>

#include <xsimd/xsimd.hpp>
#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/sap_data.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace ATV::cpu::scf::internal
{

SapGuess::SapGuess(const std::vector<native::Shell>& shells, const RealMatrix& T,
                   const std::vector<native::Atom>& atoms, const MolecularGrid& grid, const xt::xtensor<double, 2>& c2s)
{
    const int n_cart = static_cast<int>(shells.size());
    const int n_work = static_cast<int>(T.shape()[0]);
    const bool spherical = (c2s.size() > 0);
    if (spherical && (static_cast<int>(c2s.shape()[0]) != n_cart || static_cast<int>(c2s.shape()[1]) != n_work))
    {
        throw std::invalid_argument("SapGuess: c2s dimensions do not bridge the Cartesian shell "
                                    "list to the working dimension of T");
    }
    if (!spherical && n_work != n_cart)
    {
        throw std::invalid_argument("SapGuess: T dimension does not match the Cartesian AO count "
                                    "(and no c2s transform was supplied)");
    }

    // Table rows for every atom up front — throws on unsupported Z.
    std::vector<SapAtomicPotential> pots;
    pots.reserve(atoms.size());
    for (const auto& at : atoms)
        pots.emplace_back(at.Z);

    // Each compact block contributes Φᵀ diag(w V) Φ in O(ng m²) for m active
    // Cartesian AOs. Scale one factor only, since the weights can be signed.
    XCGridBasis basis;
    basis.build(grid, shells, n_cart, false);
    const auto n = static_cast<std::size_t>(n_cart);
    RealMatrix V_cart = xt::zeros<double>({n, n});
    std::vector<RealMatrix> partial(omp_get_max_threads(), V_cart);
#pragma omp parallel
    { // NOLINT(openmp-exception-escape): a failed allocation ends the program
        auto& local = partial[omp_get_thread_num()];
        std::array<double, XCGridBasis::kBlockSize> weights{};
        std::vector<double> scaled;
        std::vector<double> product;
#pragma omp for schedule(static)
        for (const auto& block : basis.blocks)
        { // NOLINT(openmp-exception-escape): a failed allocation ends the program
            const int m = static_cast<int>(block.ao.size());
            if (m == 0)
                continue;
            const int ng = block.ng;
            // Independent grid points occupy SIMD lanes. Each lane retains
            // the atom and term order of SapAtomicPotential::value, including
            // the nuclear clamp. Only the last block can have a scalar tail.
            using Batch = xsimd::batch<double>;
            constexpr int width = Batch::size;
            int offset = 0;
            for (; offset + width <= ng; offset += width)
            {
                std::array<double, width> x{};
                std::array<double, width> y{};
                std::array<double, width> z{};
                std::array<double, width> w{};
                for (int lane = 0; lane < width; ++lane)
                {
                    const auto& gp = grid.points[block.g0 + offset + lane];
                    x[lane] = gp.x;
                    y[lane] = gp.y;
                    z[lane] = gp.z;
                    w[lane] = gp.weight;
                }
                Batch v(0.0);
                for (std::size_t a = 0; a < atoms.size(); ++a)
                {
                    const Batch dx = Batch::load_unaligned(x.data()) - atoms[a].pos[0];
                    const Batch dy = Batch::load_unaligned(y.data()) - atoms[a].pos[1];
                    const Batch dz = Batch::load_unaligned(z.data()) - atoms[a].pos[2];
                    const Batch r = xsimd::max(xsimd::sqrt(dx * dx + dy * dy + dz * dz), Batch(1e-12));
                    const auto& pot = pots[a];
                    Batch q(static_cast<double>(pot.Z));
                    for (int k = 0; k < pot.n; ++k)
                    {
                        const Batch t = std::sqrt(pot.alpha[k]) * r;
                        // erfc(6) < exp(-36)/(6 sqrt(pi)) < 2^-54, so erf rounds to one.
                        q += pot.coeff[k] * (xsimd::all(t >= Batch(6.0)) ? Batch(1.0) : xsimd::erf(t));
                    }
                    v -= q / r;
                }
                (Batch::load_unaligned(w.data()) * v).store_unaligned(weights.data() + offset);
            }
            for (int g = offset; g < ng; ++g)
            {
                const auto& gp = grid.points[block.g0 + g];
                double v = 0.0;
                for (std::size_t a = 0; a < atoms.size(); ++a)
                {
                    const double dx = gp.x - atoms[a].pos[0];
                    const double dy = gp.y - atoms[a].pos[1];
                    const double dz = gp.z - atoms[a].pos[2];
                    v += pots[a].value(std::sqrt(dx * dx + dy * dy + dz * dz));
                }
                weights[g] = gp.weight * v;
            }
            scaled.resize(block.phi.size());
            product.resize(block.ao.size() * block.ao.size());
            const double* phi = block.phi.data();
            for (int k = 0; k < m; ++k)
            {
                for (int g = 0; g < ng; ++g)
                    scaled[k * ng + g] = weights[g] * phi[k * ng + g];
            }
            linalg::internal::gemm('T', 'N', m, m, ng, 1.0, phi, ng, scaled.data(), ng, 0.0, product.data(), m);
            for (int j = 0; j < m; ++j)
            {
                for (int i = 0; i <= j; ++i)
                    local(block.ao[i], block.ao[j]) += product[j * m + i];
            }
        }
    }
    for (const auto& local : partial)
        V_cart += local;
    for (int i = 0; i < n_cart; ++i)
    {
        for (int j = 0; j < i; ++j)
            V_cart(i, j) = V_cart(j, i);
    }

    V = spherical ? RealMatrix(xt::linalg::dot(xt::transpose(c2s), xt::linalg::dot(V_cart, c2s))) : std::move(V_cart);
    F = T + V;
}

} // namespace ATV::cpu::scf::internal
