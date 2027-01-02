## spin-dftb2-o2 — Collinear spin-polarized SCC-DFTB2 — O₂ triplet {#spin-dftb2-o2}

```text
oracle: dftb+
oracle_version: 24.1
family_oracle: dftb+
```

### Summary

Collinear unrestricted SCC-DFTB2 on gas-phase **O₂** in the triplet ground
multiplet \(^3\Sigma_g^-\). `DFTB2` owns the SCC loop, dual \(\alpha/\beta\)
Fock matrices and Mulliken charge/spin populations. Collinear spin constants
\(W\) are **not** in the SK tables: they are explicit `set_spin` input in Ha
(as in DFTB+ HubbardDerivs / SpinConstants — NOT eV), assigned from
`basis_data::kDftbSpinConstantsPbeHa` (`basis_data/dftb_spin_constants.h`,
included by `dftb2.h`). `multiplicity = 3` without spin constants throws.

### Method

- Charge SCC: DFTB+ Elstner \(\gamma_{AB}\) + onsite Hubbard \(U\).
- Spin: the method converts the spin constants Ha→eV and collapses the shell matrix
  to the highest-occupied atomic orbital (HOAO) diagonal (H \(W_{ss}\), O
  \(W_{pp}\)), matching DFTB+ `ShellResolvedSpin = No`. Published PBE table for
  O \(\{W_{ss},W_{sp},W_{ps},W_{pp}\}=\{-0.035,-0.030,-0.030,-0.028\}\) Ha (DFTB+
  manual appendix; Köhler et al. 2007). Dual \(\alpha/\beta\) generalized
  eigenproblems per SCC cycle.

\[
\varepsilon_A^\sigma = \sum_B \gamma_{AB}\,\Delta q_B + \sigma\, W_A\, m_A,
\qquad \sigma \in \{+1,-1\}\ (\alpha/\beta),
\]

\[
E = \mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}
  = \sum_{\sigma i} f_{i\sigma}\,\varepsilon_{i\sigma}
  - \tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B
  - \tfrac12\sum_A W_A\, m_A^2
  + E_{\mathrm{rep}}.
\]

**Occupations.** Integer fillings from charge \(q\) and multiplicity:
\(N_\alpha - N_\beta = m-1\), \(N_\alpha + N_\beta = N_{\mathrm{val}} - q\).
Oxygen \(Z_{\mathrm{val}}=6\) → \(N_{\mathrm{val}}=12\); multiplicity 3 →
\(N_\alpha=7\), \(N_\beta=5\), \(\sum_A m_A = 2\).

**Why \(\Delta E_{\mathrm{total}} = \Delta E_{\mathrm{spin}}\) under a change
of \(W\).** O₂ is homonuclear, so \(\Delta q_A\equiv 0\) and the spin shift
\(\sigma W_A m_A\) is one constant \(c\) on both atoms; \(H^\sigma=H^0\pm cS\)
has the same eigenvectors as \(H^0\), so \(\rho^\alpha,\rho^\beta\),
\(\mathrm{Tr}(\rho H^0)\), \(E^{(2)}\) and \(E_{\mathrm{rep}}\) are unchanged and
only \(E_{\mathrm{spin}}=W_{\mathrm{pp}}(\mathrm{O},\mathrm{PBE})\) moves
(\(m_A=1\)). Against a \(W=-1\) eV reference energy −177.2425823576 eV, the
published \(W=-0.028\) Ha \(=-0.761918814888\) eV shifts the total by exactly
\(+0.238081185112\) eV.

| Observable | Definition | Unit | Access |
| ---------- | ---------- | ---- | ------ |
| \(E\) | total energy | eV | `frame.meta.get(kEnergy)` / `last_energy()` |
| \(q_A=-\Delta q_A\) | gross Mulliken charge | e | `last_charges()` |
| \(m_A\) | Mulliken spin \(N_{\alpha,A}-N_{\beta,A}\) | e | `last_mulliken_spin()` |

### Implementation

```cpp
cpu::Frame frame(2);   // O (0,0,0), O (1.21,0,0) [Å]; kAtom_atomic_number = 8
frame.box = cpu::Box::cubic(30.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster, // DFTB+ `C` geometry
                               /*charge=*/0, /*multiplicity=*/3};
dftb.set_spin(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
// set_spin(w, /*shell_resolved=*/true) is DFTB+ ShellResolvedSpin = Yes

dftb.calc_energy(frame);

const double e = frame.meta.get(kEnergy);          // [eV]
const auto& m = dftb.last_mulliken_spin();         // m_A [e]
const auto q = dftb.last_charges();                // gross charge [e]
```

In a driver, `add_ref(dftb)` keeps the method with the caller, so that its
accessors stay readable; `add(std::move(dftb))` transfers ownership.

### Validation

DFTB+ 24.1 twin: mio-1-1 `O-O.skf`, `SpinConstants { ShellResolvedSpin = No;
O = { -0.028 } }`, `UnpairedElectrons = 2`, cluster geometry; O₂ at
\(R(\mathrm{O{-}O}) = 1.21\) Å (near experimental), charge 0, multiplicity 3,
`tol = 1e-10`, `max_iter = 80`.

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.5047954387 H | **−177.004501133607 eV** |
| Energy SPIN | −0.0280000000 H | **−0.761918814888 eV** |
| Energy SCC | 0 (Δq = 0) | 0 |
| Gross atomic spins | 1.000, 1.000 | e |

| Quantity | Atomiverse | Reference | Tol | Notes |
| -------- | ---------: | --------: | --- | ----- |
| \(E\) [eV] | **−177.004501172479** | DFTB+ 24.1 **−177.004501133607** | **\(10^{-4}\)** | \(\lvert\Delta\rvert=3.9\times10^{-8}\) eV |
| \(E_{\mathrm{spin}}\) [eV] | **−0.761918814888** | DFTB+ Energy SPIN \(=-0.028\) Ha | **\(10^{-9}\)** | \(W_{pp}(\mathrm{O},\mathrm{PBE})\); \(m_A=1\) |
| \(E-E_{\mathrm{ref}}\) [eV] | +0.238081185121 | +0.238081185112 | \(10^{-4}\) | \(W=-1\) eV reference −177.2425823576 eV |
| \(m_A\) [e] | \([1.0, 1.0]\) | 1.000, 1.000 | — | sum 2 (triplet occupations) |
| \(\Delta q_A\) [e] | \([0, 0]\) | 0 | — | homonuclear |

### Performance

DFTB+ 24.1 takes about 0.3 s, process start and I/O included; `DFTB2` in
`Evaluate` takes about 0.02 s. This does not compare the kernels.

### Limitations

- For a ThreeOb open shell, use an isolated cluster and supply spin constants.
- **The spin constants are required.** There is no silent \(W\) default, and \(W\)
  does not live in the SK tables.
- Periodic spin calculations and triplet TD require the default HOAO collapse.
- **No noncollinear / SOC.**
- Multiplet reference: Herzberg, *Molecular Spectra and Molecular Structure*
  I (O₂ \(^3\Sigma_g^-\) ground multiplet).

When a driver reorders atoms, DFTB2 follows the current Frame order for
both spin models. Match entries of `last_mulliken_spin()` to atom tags in
that order when tracking an atom across steps.
