/// @file cpu/scf/internal/integrals.cpp
/// @brief internal::IntegralWorkspace constructor — production compositor over the
///        private integral members (AtomList / ShellList +
///        internal::IntegralWorkspace::overlap/kinetic/nuclear_attraction/eri_dense).
///
/// This is the canonical entry point for assembling an `internal::IntegralWorkspace` from a
/// `Frame` and a `BasisSet`. The single-responsibility integral kernels are
/// private static members of `internal::IntegralWorkspace`, composed here:
///
/// @code
///   internal::IntegralWorkspace pack{frame, cpu::scf::BasisSet::STO3G};
///   // pack.S, pack.T, pack.V, pack.Hcore, pack.V_nuc are filled;
///   // pack.ERI additionally with internal::IntegralWorkspace{frame, basis, 0, true}.
/// @endcode

#include "atomiverse/cpu/scf/internal/integrals.h"

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/internal/ecp_integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"

#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

IntegralWorkspace::IntegralWorkspace(const Frame& frame, BasisSet basis,
                                     int charge, bool compute_eri,
                                     std::string ecp_name,
                                     const std::vector<int>& ghost_atoms,
                                     bool compute_pvp, bool normalize_sto3g) {
    const auto t_total = LogClock::now();

    AtomList atom_list{frame, charge, ghost_atoms};

    if (ecp_name.empty())
        ecp_name = default_orbital_ecp(basis);
    ecp = std::move(ecp_name);
    ecp_centers = atom_list.apply_ecp(ecp, compute_pvp);
    has_ecp = !ecp_centers.empty();

    ShellList shell_list{atom_list, basis, normalize_sto3g};

    ATV_INFO(
        "[integrals] start natm={} basis={} n_basis={} electrons={} charge={}"
        " ecp={} ecp_atoms={}",
        static_cast<int>(atom_list.atoms.size()), basis_set_name(basis),
        shell_list.n_basis, atom_list.n_electrons, charge,
        ecp.empty() ? "-" : ecp.c_str(), static_cast<int>(ecp_centers.size()));

    n_basis = shell_list.n_basis;
    n_electrons = atom_list.n_electrons;

    const auto t_1e = LogClock::now();
    const bool spherical =
        angular_convention(basis) == basis_data::AngularConvention::Spherical;
    S = overlap(shell_list, spherical ? &c2s : nullptr);
    T = kinetic(shell_list);
    V = nuclear_attraction(shell_list, atom_list);
    if (compute_pvp)
        W = pvp(shell_list, atom_list);
    if (has_ecp) {
        // Semi-local ECP matrix U in the Cartesian engine basis, added into
        // the nuclear-attraction block so the spherical sandwich below (and
        // Hcore = T + V) transforms it along with everything else.
        // (x2c is mutually exclusive with ECP; W is
        // never assembled together with U.)
        EcpIntegrals ecp_ints{shell_list.shells, ecp_centers};
        V += ecp_ints.matrix();
    }
    ATV_INFO("[integrals] one-electron done ms={:.1f}", elapsed_ms(t_1e));

    if (compute_eri) {
        const auto t_2e = LogClock::now();
        ERI = eri_dense(shell_list);
        ATV_INFO("[integrals] two-electron done ms={:.1f}", elapsed_ms(t_2e));
    }

    // Spherical-convention bases (def2 family): the Cartesian engines for T/V/ERI
    // are sandwiched to the 2l+1
    // spherical AO basis with the block-diagonal engine-convention transform
    // (CartToSph::block per shell block). Fock builds bridge back through
    // `c2s` (HamiltonianBuilder), using the transform derived from the overlap above.
    if (spherical) {
        n_basis_cart = n_basis;
        const int n_sph = static_cast<int>(c2s.shape(1));
        const auto ct = xt::transpose(c2s);
        T = xt::linalg::dot(ct, xt::linalg::dot(T, c2s));
        V = xt::linalg::dot(ct, xt::linalg::dot(V, c2s));
        if (W.size() > 0)
            W = xt::linalg::dot(ct, xt::linalg::dot(W, c2s));
        if (ERI.size() > 0)
            ERI = eri_to_spherical(ERI, c2s);
        n_basis = n_sph;
        ATV_INFO("[integrals] spherical convention: n_basis {} -> {}",
                 n_basis_cart, n_basis);
    }

    Hcore = T + V;
    V_nuc = nuclear_repulsion_energy(atom_list);

    // internal::IntegralWorkspace preserves owned shell storage because downstream
    // consumers (UKS grid, gradient, ASPC) hold references to it.
    atoms = atom_list.atoms;
    shell_data = shell_list.shell_storage;
    shell_atom = shell_list.atom_of;
    shells.resize(shell_list.n_basis);
    for (int i = 0; i < shell_list.n_basis; ++i) {
        shells[i] = shell_list.shells[i];
        const int np = shells[i].n_prim;
        shells[i].alpha = shell_data[i].data();
        shells[i].coeff = shell_data[i].data() + np;
    }

    ATV_INFO("[integrals] done total_ms={:.1f} v_nuc={:.6f}",
             elapsed_ms(t_total), V_nuc);
}

xt::xtensor<double, 4>
IntegralWorkspace::eri_to_spherical(const xt::xtensor<double, 4>& eri_cart,
                                    const xt::xtensor<double, 2>& c2s) {
    // Four-index transform, one index at a time (small systems only — the
    // dense path is validation/MP2/FCI scale by charter).
    const std::size_t nc = c2s.shape()[0];
    const std::size_t n_sph = c2s.shape()[1];
    auto e1 = xt::reshape_view(eri_cart, {nc * nc * nc, nc});
    xt::xtensor<double, 2> h1 = xt::linalg::dot(e1, c2s); // l index
    // rotate axes: (ijk,l)->(l,ijk) etc., four times
    xt::xtensor<double, 4> cur = xt::reshape_view(h1, {nc, nc, nc, n_sph});
    for (int rep = 0; rep < 3; ++rep) {
        xt::xtensor<double, 4> perm = xt::transpose(cur, {3, 0, 1, 2});
        const auto sh = perm.shape();
        auto flat = xt::reshape_view(perm, {sh[0] * sh[1] * sh[2], sh[3]});
        xt::xtensor<double, 2> hx = xt::linalg::dot(flat, c2s);
        cur = xt::reshape_view(hx, {sh[0], sh[1], sh[2], n_sph});
    }
    return xt::transpose(cur, {3, 0, 1, 2});
}

std::vector<native::Atom> IntegralView::elemental_atoms() const {
    auto elements = atoms;
    for (const auto& center : ecp_centers) {
        if (center.atom < 0 || center.atom >= static_cast<int>(elements.size()))
            throw std::logic_error("ECP center has no owning integral atom");
        elements[center.atom].Z += center.ecp->n_core;
    }
    return elements;
}

xt::xtensor<double, 4> IntegralView::eri_working() const {
    if (shells.empty())
        throw std::runtime_error(
            "internal::IntegralView::eri_working: empty shell workspace — "
            "integrals were not built from a Frame");
    // Shell descriptors point into the method-owned shell_data (or fill temp).
    ShellList shell_list;
    shell_list.shells = shells;
    shell_list.n_basis = static_cast<int>(shells.size());
    xt::xtensor<double, 4> eri = IntegralWorkspace::eri_dense(shell_list);
    if (spherical())
        eri = IntegralWorkspace::eri_to_spherical(eri, c2s);
    return eri;
}

void IntegralWorkspace::fill_rhf_matrices(const Frame& frame, BasisSet basis,
                                          int charge, bool compute_eri,
                                          xt::xtensor<double, 2>& S,
                                          xt::xtensor<double, 2>& Hcore,
                                          xt::xtensor<double, 4>& ERI,
                                          double& V_nuc, int& n_basis,
                                          int& n_electrons) {
    // One-shot fill of the discrete matrices the method owns. No pack is
    // returned; callers (cuda::scf::RHF, …) store S/Hcore/ERI as members.
    IntegralWorkspace tmp(frame, basis, charge, compute_eri);
    S = std::move(tmp.S);
    Hcore = std::move(tmp.Hcore);
    ERI = std::move(tmp.ERI);
    V_nuc = tmp.V_nuc;
    n_basis = tmp.n_basis;
    n_electrons = tmp.n_electrons;
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
