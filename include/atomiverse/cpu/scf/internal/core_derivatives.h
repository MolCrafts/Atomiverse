// Private molecular core response owner. All coordinates Bohr, energies Ha,
// gradients Ha/Bohr. Algorithm: libcint v6.2.0 g1e.c/cint1e.c,
// autocode/{intor1,grad1}.c; PySCF 2.15.1 grad/rhf.py (Apache-2.0).
// Copyright (C) 2013- Qiming Sun; Copyright PySCF Developers.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace ATV::cpu::scf::internal {
class CoreDerivatives {
  public:
    struct Pair {
        int bra, ket, rows, cols;
        std::size_t offset;
    };
    struct Response {
        double kinetic_energy = 0, attraction_energy = 0, nuclear_energy = 0;
        std::vector<double> kinetic_basis, attraction_basis,
            attraction_operator;
        std::vector<double> nuclear, combined; // shell rows then nuclear rows
    };
    // Deep snapshot. Shell identity is its row, independent of nuclear rows or
    // coincident coordinates. Charges are effective ionic charges (0 for ghosts).
    // Optional stored c2s is row-major [ncart,nsph], block diagonal in shell order.
    CoreDerivatives(const std::vector<native::ShellBlock>& shells,
                    const std::vector<native::Atom>& nuclei, bool spherical,
                    std::size_t workspace_limit = 64u << 20,
                    std::size_t batch_pairs = 64, const double* c2s = nullptr);
    ~CoreDerivatives();
    CoreDerivatives(const CoreDerivatives&) = delete;
    CoreDerivatives& operator=(const CoreDerivatives&) = delete;
    void reset_geometry(const std::vector<native::ShellBlock>& shells,
                        const std::vector<native::Atom>& nuclei, bool spherical,
                        const double* c2s = nullptr);
    // Real symmetric spin-summed P, including signed/zero P. Overwrites all
    // responses; never constructs atom-by-AO derivative tensors. Optional
    // publication has output_size() entries in pairs() order, each block:
    // [T,V,dTa_xyz,dTb_xyz,dVa_xyz,dVb_xyz,dVc(nucleus,xyz)], then bra,ket.
    // Output cannot alias density. Its storage belongs to the caller.
    const Response& evaluate(const double* density,
                             double* publication = nullptr);
    // One Cartesian block in publication order, without a density contraction.
    // out holds (14 + 3*nuclei.size()) * bra.n_cart * ket.n_cart doubles.
    // Optional overlap stores three more planes for the bra derivative.
    static void cartesian_pair(const native::ShellBlock& bra,
                               const native::ShellBlock& ket,
                               const std::vector<native::Atom>& nuclei,
                               double* out, double* overlap = nullptr);
    // Bounded inspection of any ordered shell pair, same component layout.
    // Uses reserved worker scratch; calls on one owner must not overlap.
    std::vector<double> inspect(int bra, int ket) const;
    const std::vector<Pair>& pairs() const;
    const Response& response() const;
    int n_ao() const;
    std::size_t output_size() const;
    std::size_t workspace_bytes() const;
    std::size_t batch_pairs() const;
    // Stored normalized transformation and its density dual Pcart=C P C^T.
    const std::vector<double>& cart_to_spherical() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ATV::cpu::scf::internal
