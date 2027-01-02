#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"
#include "atomiverse/cpu/semiempirical/slater_koster_set.h"

#include <stdexcept>

namespace ATV::cpu::semiempirical::internal
{
using basis_data::Dftb3obElement;
using basis_data::Dftb3obPair;
void build_density(const linalg::RealMatrix& C, int n_ao, int n_occ, double fill, linalg::RealMatrix& P);
/// Build only the energy-weighted density when SCC already supplied P.
void weighted_density(const linalg::RealMatrix& C, const linalg::RealVector& eps_orb, int n_ao, int n_occ, double fill,
                      linalg::RealMatrix& W, std::vector<double>& scaled);
void ps_diagonal(const linalg::RealMatrix& P, const linalg::RealMatrix& S, int n_ao, std::vector<double>& out);
double trace_product(const linalg::RealMatrix& a, const linalg::RealMatrix& b);
// Only third order has spd workspaces and the corresponding parameter set.
inline constexpr Dftb3obElement k3obSpdElements[] = {{15, "P", 9, 5., -.51063909, -.20276532, .2894, 17.98, .52019087},
                                                     {16, "S", 9, 6., -.63000872, -.25802653, .3288, 16.98, .32140766}};
const Dftb3obElement& element_3ob(int z, bool include_d = false);
bool uses_spd_3ob(const Frame& frame);
double spd_cutoff_3ob();
const Dftb3obPair& pair_3ob(int za, int zb, const SlaterKosterSet* tables = nullptr);
// Pair grids can extend beyond both homoatomic grids (N-H, N-O).
inline double sk_cutoff_3ob(int a, int b, const SlaterKosterSet* tables = nullptr)
{
    const auto& pair = pair_3ob(a, b, tables);
    return pair.grid * pair.n_grid + 1.;
}
double rep_3ob_dr(const Dftb3obPair& p, double r_bohr);
double rep_3ob(const Dftb3obPair& p, double r_bohr);
void fill_sk_block_3ob(const Dftb3obElement& ea, const Dftb3obElement& eb, int za, int zb, double dx, double dy,
                       double dz, double r, linalg::RealMatrix& H0, linalg::RealMatrix& S, int ia0, int ib0,
                       const SlaterKosterSet* tables = nullptr);
void fill_sk_block_deriv_3ob(const Dftb3obElement& ea, const Dftb3obElement& eb, int za, int zb, double dx, double dy,
                             double dz, double r, linalg::RealMatrix dH0[3], linalg::RealMatrix dS[3], int ia0, int ib0,
                             const SlaterKosterSet* tables = nullptr);
// Weighted density and the three Cartesian derivatives of one s+p+d block.
struct ForceScratch3ob
{
    linalg::RealMatrix W, dH0[3], dS[3];
    std::vector<double> scaled;
    ForceScratch3ob(int orbitals, int occupied);

    [[nodiscard]] bool fits(int orbitals, int occupied) const
    {
        const auto m = static_cast<std::size_t>(orbitals);
        return W.shape(0) == m && scaled.size() == m * occupied;
    }
};

// Combine both spin channels after the band energy has consumed H0.
void spin_force_densities_3ob(ForceScratch3ob& scratch, const linalg::RealMatrix& alpha, const linalg::RealMatrix& beta,
                              const linalg::RealVector& eps, const linalg::RealVector& eps_beta, int n_alpha,
                              int n_beta, const std::vector<double>& magnetic, linalg::RealMatrix& density,
                              const linalg::RealMatrix& density_beta, linalg::RealMatrix& work);

// Open positions are already unwrapped. Ignore periodic copies and visit
// each owned pair once, including distant partners in the 1/R charge tail.
template <class Visit>
void molecular_bonds_3ob(const PairList& list, int a, Visit&& visit)
{
    int count = 0;
    for (int j = 0; j < list.numneigh[a]; ++j)
    {
        const int b = list.neighbors[list.firstneigh[a] + j];
        if (b >= list.inum)
            continue;
        ++count;
        if (b > a)
            visit(b);
    }
    if (count != list.inum - 1)
        throw std::runtime_error("DFTB: register a full NeighborList covering the entire molecule");
}

class DftbImages;
class Dftb3Lattice;
class Dftb3KMesh;
void analytic_forces_3ob(ForceScratch3ob& scratch, int n_at, const std::vector<const Dftb3obElement*>& el,
                         const std::vector<int>& ao0, const std::vector<int>& Z, const std::vector<double>& x_b,
                         const std::vector<double>& y_b, const std::vector<double>& z_b, const std::vector<double>& dq,
                         AccReal* fx, AccReal* fy, AccReal* fz, bool want_forces,
                         double* stress_voigt /* nullable, length 6 */, double vol_a3, const Dftb3Scc* third,
                         const std::vector<double>& dV, const linalg::RealMatrix& P, Dftb3Lattice* lattice = nullptr,
                         const Dftb3KMesh* mesh = nullptr, const DftbImages* images = nullptr,
                         const PairList* molecule = nullptr, const SlaterKosterSet* tables = nullptr);
} // namespace ATV::cpu::semiempirical::internal
