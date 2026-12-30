#pragma once

#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/tdhf_pack.h"
#include "atomiverse/cpu/scf/internal/transition_space.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/scf/tdhf.h"

namespace ATV::cpu::scf::internal
{

/// Dense occupied-major singles, alpha followed by beta. LSDA adds its
/// grid kernel to the Coulomb matrix after construction.
struct UnrestrictedCasida
{
    enum class Kernel
    {
        Coulomb,
        HartreeFock
    };
    UnrestrictedCasida(const SlaterDeterminant& det, const IntegralView& pack, int n_states, Kernel interaction,
                       TransitionSelection selection = {}, const ExactJK* cache = nullptr);
    [[nodiscard]] TDHFPack::Roots tda() const;
    static RealMatrix transition_dipoles(const TDHFPack::Roots& roots, const RealMatrix& position);

    RealMatrix A;
    int noa, nva, nob, nvb, na, nb, nov;
    std::vector<int> occ_a, virt_a, occ_b, virt_b;
    std::vector<Transition> alpha_pairs, beta_pairs;
    std::vector<double> de;
    RealMatrix Coa, Cva, Cob, Cvb;
    int count;
    Kernel kernel;

  private:
    void projected_coulomb(const xt::xtensor<double, 4>& eri, const ExactJK* cache);
    void sparse_coulomb(const xt::xtensor<double, 4>& eri, const ExactJK* cache);
};

} // namespace ATV::cpu::scf::internal
