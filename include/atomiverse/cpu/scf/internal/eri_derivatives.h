// Private complete five-leg shell response, before atom ownership/scatter.
// Optimizer/direct batching: libcint v6.2.0 42ec76d6b57d8f0de8e515109c809f67e52040eb,
// src/optimizer.c and src/cint2e.c, Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
// Digest: PySCF 2.15.1 grad/rhf.py, lib/vhf/nr_direct.c, Apache-2.0,
// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
// Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
// Screening: PySCF 2.15.1 lib/vhf/hessian_screen.c, Apache-2.0,
// Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace ATV::cpu::scf::internal {
class ERIDerivatives {
  public:
    struct Statistics {
        std::uint64_t significant_pairs = 0, batches = 0, ordered_quartets = 0,
                      primitive_quartets = 0;
    };
    // Takes a deep geometry/coefficient snapshot; shell identity is its row.
    ERIDerivatives(const std::vector<native::ShellBlock>& shells,
                   bool spherical);
    ~ERIDerivatives();
    ERIDerivatives(const ERIDerivatives&) = delete;
    ERIDerivatives& operator=(const ERIDerivatives&) = delete;
    // Explicit geometry boundary, also invalidating all previous density work.
    void reset_geometry(const std::vector<native::ShellBlock>& shells,
                        bool spherical);
    // Real symmetric spin densities in native working AO order. Overwrites
    // [5,nshell,3] J,Ka,Kb,erfKa,erfKb, unscaled, Hartree/Bohr. omega=0
    // selects bare Coulomb. Every call refreshes density transforms/bounds.
    const std::vector<double>& contract(const double* pa, const double* pb,
                                        double omega = .3,
                                        double threshold = 1e-14);
    int n_ao() const;
    std::size_t workspace_bytes() const;
    Statistics statistics() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ATV::cpu::scf::internal
