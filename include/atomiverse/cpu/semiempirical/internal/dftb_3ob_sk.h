#pragma once
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"
#include "atomiverse/cpu/semiempirical/slater_koster_set.h"
#include <span>

namespace ATV::cpu::semiempirical::internal
{
using basis_data::Dftb3obElement;
using basis_data::Dftb3obPair;
// Distinct molecular partners from a full list, plus their cached SCC kernel.
class MolecularSkRows
{
  public:
    struct Partner
    {
        int atom;
        double gamma;
    };
    void resize(int n);
    void refresh(const LaunchContext& ctx);
    void refresh(const Frame& frame, const LaunchContext* mounted);
    std::span<Partner> row(int a) { return std::span(partners_).subspan(static_cast<std::size_t>(a) * width_, width_); }

  private:
    std::size_t width_ = 0;
    std::vector<Partner> partners_;
    std::vector<int> seen_;
};

void build_density(const linalg::RealMatrix& C, int n_ao, int n_occ, double fill, linalg::RealMatrix& P);
/// Build only the energy-weighted density when SCC already supplied P.
void weighted_density(const linalg::RealMatrix& C, const linalg::RealVector& eps_orb, int n_ao, int n_occ, double fill,
                      linalg::RealMatrix& W, std::vector<double>& scaled);
void ps_diagonal(const linalg::RealMatrix& P, const linalg::RealMatrix& S, int n_ao, std::vector<double>& out);
double trace_product(const linalg::RealMatrix& a, const linalg::RealMatrix& b);
const Dftb3obElement& element_3ob(int z);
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
// Weighted density and the three Cartesian derivatives of one s+p block.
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
                         const SlaterKosterSet* tables = nullptr, MolecularSkRows* molecular = nullptr);
} // namespace ATV::cpu::semiempirical::internal
