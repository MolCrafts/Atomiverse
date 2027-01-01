/// @file cpu/xc/xc_functional.h
/// @brief Exchange-correlation functional evaluator for KS / UKS.
///
/// Supports PZ81 (Slater + Perdew–Zunger), LSDA (Slater exchange + VWN5 correlation), pure GGAs (PBE,
/// PBEsol, revPBE, RPBE, PW86PBE, BLYP), the B3LYP / PBE0 global hybrids, the
/// CAM-B3LYP range-separated hybrid, and the B2PLYP double hybrid.
/// A global hybrid mixes a functional-specific fraction of exact
/// Hartree-Fock exchange (see `hybrid_exchange_fraction`) on top of a
/// semi-local exchange-correlation part; `evaluate_xc` returns only the
/// semi-local part, the HF-exchange admixture is applied by the Fock
/// builder. Double hybrids add a PT2/MP2 correlation scale
/// (`hybrid_pt2_fraction`) applied after the KS SCF by `MP2` on the RKS reference
/// (`MP2::os_scale` / `ss_scale` = a_c), not a mean-field member.
///
/// Evaluates XC energy density and potential derivatives at a single grid point.
///
/// References:
///   - Slater: Dirac, Proc. Cambridge Phil. Soc. 26, 376 (1930)
///   - VWN5: Vosko, Wilk, Nusair, Can. J. Phys. 58, 1200 (1980), parameterization V
///   - PBE: Perdew, Burke, Ernzerhof, PRL 77, 3865 (1996)
///   - PBEsol: Perdew et al., PRL 100, 136406 (2008) — solid-state μ=10/81,
///     β=0.046
///   - revPBE: Zhang & Yang, PRL 80, 890 (1998) — PBE form with κ=1.245
///     exchange + PBE correlation
///   - RPBE: Hammer, Hansen, Nørskov, PRB 59, 7413 (1999) — exponential
///     exchange enhancement \(F_x=1+\kappa(1-e^{-\mu s^2/\kappa})\) with PBE
///     κ/μ + PBE correlation. Distinct from revPBE.
///   - BLYP: B88 (Becke, Phys. Rev. A 38, 3098 (1988)) + LYP (Lee-Yang-Parr,
///     Phys. Rev. B 37, 785 (1988); Miehlich et al., Chem. Phys. Lett. 157,
///     200 (1989))
///   - PW86PBE: Perdew and Wang, PRB 33, 8800 (1986), original PW86
///     exchange with PBE correlation, evaluated on the plane-wave grid.
///   - OptB88VdW semi-local: optimized B88 exchange (Klimeš et al., J. Phys.:
///     Condens. Matter 22, 022201 (2010)) + PW92 LDA correlation in the
///     original rounding. Pair with GPW
///     `vdw_df` (DRSLL) for full optB88-vdW.
///   - B3LYP: Stephens, Devlin, Chabalowski, Frisch, J. Phys. Chem. 98, 11623 (1994)
///   - PBE0: Adamo, Barone, J. Chem. Phys. 110, 6158 (1999)
///   - B2PLYP: Grimme, J. Chem. Phys. 124, 034108 (2006) — a_x=0.53 HF,
///     (1−a_x) B88, (1−a_c) LYP with a_c=0.27, plus a_c · E_MP2 on the KS
///     orbitals (double hybrid; PT2 is not inside `evaluate_xc`).
#pragma once

#include "atomiverse/electronic/pbe_parameters.h"
#include "atomiverse/electronic/xc_functional.h"

namespace ATV::cpu::xc
{

/// @brief XC functional type selector.
///
/// `LSDA`, `PZ81`, `SlaterPW92`, `PW92`, `PBE`, `PBEsol`, `RevPBE`, `RPBE`, `PW86PBE`, `BLYP` and `OptB88VdW` are pure
/// (semi-local) functionals. `B3LYP` and `PBE0` are global hybrids: their semi-local part
/// is evaluated by `evaluate_xc` while a fixed fraction of exact HF exchange
/// (`hybrid_exchange_fraction`) is added by the Fock builder. `CAMB3LYP` is
/// a range-separated hybrid: .35 B88 + .46 short-range ITYH-B88 +
/// .19 VWN5 + .81 LYP, plus
/// \(\alpha K[1/r] + \beta K[\mathrm{erf}(\mu r)/r]\) (see
/// `rsh_exchange_params`). `B2PLYP` is a **double hybrid**: same hybrid-KS
/// build with a_x=0.53 plus a PT2 correlation scale a_c=0.27 applied by
/// the MP2 path (see `hybrid_pt2_fraction`). `PADE` is the GTH Padé LDA
/// (Goedecker–Teter–Hutter), distinct from Slater+VWN5 `LSDA`.
enum class XCType
{
    LSDA,
    PBE,
    PBEsol,
    RevPBE,
    RPBE,
    BLYP,
    OptB88VdW, ///< optB88 exchange + PW92 LDA-C (use with GPW vdw_df for full).
    B3LYP,
    PBE0,
    B2PLYP,
    CAMB3LYP,   ///< Yanai CAM-B3LYP; RSH params via `rsh_exchange_params`.
    PADE,       ///< GTH Padé LDA. Not an alias of `LSDA`.
    PW86PBE,    ///< Original PW86 exchange and PBE correlation.
    WB97M,      ///< ωB97M-V semilocal and exact exchange; the VV10 term is a setting of RKS and UKS.
    PZ81,       ///< Slater exchange + original Perdew–Zunger (1981) correlation.
    PW92,       ///< Molecular LDA_C_PW correlation alone, no exchange.
    WB97X,      ///< Original Chai–Head-Gordon range-separated GGA hybrid (2008).
    M062X,      ///< M06-2X global hybrid, 54% exact exchange. Requires tau via BuiltinXc::evaluate.
    SlaterPW92, ///< Slater exchange + original PW92 correlation, for CPU plane waves.
    Custom      ///< Constructor-injected semi-local provider; not a built-in kernel.
};

namespace internal
{
/// @brief Does this built-in require orbital kinetic energy density?
constexpr bool requires_tau(XCType type) noexcept { return type == XCType::WB97M || type == XCType::M062X; }

/// @brief Identify the Slater exchange models with local spin correlation.
/// @param type Functional identity.
/// @return True for VWN5 or Perdew–Zunger correlation.
constexpr bool is_slater_lsda(XCType type) noexcept { return type == XCType::LSDA || type == XCType::PZ81; }

/// @brief Identify the local functionals of CPU plane waves.
/// @param type Functional identity.
/// @return True for Slater exchange with VWN5, PZ81 or PW92 correlation.
constexpr bool is_cpu_pw_local(XCType type) noexcept { return is_slater_lsda(type) || type == XCType::SlaterPW92; }
} // namespace internal

/// @brief Whether a functional is one of the four pure PBE variants.
/// @param type Functional identity. @return True for PBE/PBEsol/revPBE/RPBE.
constexpr bool is_pbe_family(XCType type) noexcept
{
    return type == XCType::PBE || type == XCType::PBEsol || type == XCType::RevPBE || type == XCType::RPBE;
}

/// @brief Identify GGAs evaluated by the shared PBE correlation kernels.
/// @param type Functional identity.
/// @return True for the four PBE variants and PW86 exchange with PBE correlation.
constexpr bool has_pbe_correlation(XCType type) noexcept { return is_pbe_family(type) || type == XCType::PW86PBE; }

/// @brief Select immutable parameters for exchange with PBE-family correlation.
/// @param type PBE, PBEsol, RevPBE, RPBE or PW86PBE.
/// @return Physical exchange/correlation parameters, usable by either backend.
/// @throws std::invalid_argument for any other functional, including hybrids.
constexpr ATV::electronic::PbeParameters pbe_parameters(XCType type)
{
    using namespace ATV::electronic;
    switch (type)
    {
    case XCType::PBE:
        return kPbeParameters;
    case XCType::PBEsol:
        return kPbeSolParameters;
    case XCType::RevPBE:
        return kRevPbeParameters;
    case XCType::RPBE:
        return kRpbeParameters;
    case XCType::PW86PBE:
        return kPw86PbeParameters;
    default:
        throw std::invalid_argument("XC: functional is not a pure PBE variant");
    }
}

/// @brief Range-separated hybrid (RSH) exact-exchange parameters.
///
/// The Fock builder mixes
/// \(K = \alpha\,K[1/r] + \beta\,K[\mathrm{erf}(\mu r)/r]\).
/// Pure functionals and global hybrids return `beta = 0` and `mu = 0`
/// (single-operator path). CAM-B3LYP returns the Yanai set
/// \((\alpha,\beta,\mu) = (0.19, 0.46, 0.33\,\mathrm{Bohr}^{-1})\).
struct RshExchangeParams
{
    double alpha = 0; ///< Bare-Coulomb HF weight (dimensionless).
    double beta = 0;  ///< erf-Coulomb HF weight (dimensionless).
    double mu = 0;    ///< Range-separation parameter [1/Bohr].
};

/// @brief RSH exact-exchange parameters for a functional.
///
/// @param type XC functional type.
/// @return CAM-B3LYP: (0.19, 0.46, 0.33); WB97M: (0.15, 0.85, 0.3);
///         WB97X: (0.157706, 0.842294, 0.3) and other types: (α_hf, 0, 0) from `hybrid_exchange_fraction`.
RshExchangeParams rsh_exchange_params(XCType type);

/// @brief Fraction of exact Hartree-Fock exchange (`alpha_hf`) for a functional.
///
/// Returns the global-hybrid exact-exchange admixture: `0.20` for B3LYP,
/// `0.25` for PBE0, `0.53` for B2PLYP, and `0.0` for every pure functional
/// (`LSDA`, `PZ81`, `PW92`, `SlaterPW92`, `PBE`, `PBEsol`, `RevPBE`, `RPBE`, `PW86PBE`, `BLYP`, `OptB88VdW`). A `0.0` return is the
/// signal "pure functional, no exchange-matrix build".
///
/// @param type XC functional type.
/// @return alpha_hf, the dimensionless exact-exchange fraction in [0, 1].
double hybrid_exchange_fraction(XCType type);

/// @brief PT2 / MP2 correlation scale (`a_c`) for double-hybrid functionals.
///
/// Returns `0.27` for B2PLYP (Grimme 2006) and `0.0` for every pure or
/// single-hybrid functional. When non-zero, the total double-hybrid energy
/// is \(E_{\mathrm{KS}} + a_c\,E_{\mathrm{MP2}}\) on the converged KS
/// orbitals; callers set `MP2::os_scale = MP2::ss_scale = a_c` and
/// `MP2{rks}.calc_energy(frame)`.
///
/// @param type XC functional type.
/// @return a_c, the dimensionless PT2 coefficient in [0, 1].
double hybrid_pt2_fraction(XCType type);

/// @brief Whether a functional has a gradient (GGA) dependence.
///
/// True for `PBE`, `PBEsol`, `RevPBE`, `RPBE`, `PW86PBE`, `BLYP`, `OptB88VdW`, `B3LYP`,
/// `PBE0`, `CAMB3LYP`, `B2PLYP`, `M062X`, `WB97X` and `WB97M`. False for the pure-LDA
/// `LSDA`, `PZ81`, `PW92`, `SlaterPW92` and the GTH Padé `PADE`. Used to decide whether the XC grid engine must build
/// basis-function gradients.
///
/// @param type XC functional type.
/// @return `true` if the semi-local part needs density gradients.
bool is_gga(XCType type);

/// @brief Output from XC evaluation at a single grid point.
struct XCOutput
{
    double energy_density; ///< f_xc [Ha/Bohr^3], E_xc = integral f_xc dr.
    double vrho_alpha;     ///< df/drho_alpha (XC potential for alpha).
    double vrho_beta;      ///< df/drho_beta (XC potential for beta).
    // GGA only:
    double vsigma_aa; ///< df/dsigma_alpha_alpha.
    double vsigma_ab; ///< df/dsigma_alpha_beta.
    double vsigma_bb; ///< df/dsigma_beta_beta.
};

/// @brief Evaluate XC functional at a single grid point.
///
/// Returns f_xc per volume, E_xc = integral f_xc dr, and derivatives
/// for V_xc construction. PBE expects nonnegative spin densities and a
/// positive semidefinite gradient Gram matrix. At regularized points its
/// analytic potentials omit the Jacobian of density floors and clipping.
/// Signed inputs have no variational guarantee.
///
/// PW92 screens totals below 1e-15 electrons/Bohr^3 before spin floors.
/// For PBE, Native screens totals below 1e-12. LowDensity screens below
/// 1e-15. PW86PBE masks small gradients here. Molecular BuiltinXc batches
/// retain the analytic PW86 derivative even at zero gradient.
///
/// @param type  Functional type (LSDA, PZ81, PW92, SlaterPW92, PBE, PBEsol, RevPBE, RPBE, PW86PBE, BLYP,
///              OptB88VdW, B3LYP, PBE0, CAMB3LYP, WB97X, B2PLYP or PADE).
/// @param rho_a Alpha density at grid point [electrons/Bohr^3].
/// @param rho_b Beta density at grid point [electrons/Bohr^3].
/// @param sigma_aa |grad rho_alpha|^2 (GGA only, ignored for local functionals).
/// @param sigma_ab grad rho_alpha . grad rho_beta (GGA only).
/// @param sigma_bb |grad rho_beta|^2 (GGA only).
/// @param rounded_pw92 Use rounded PW92 coefficients for native PBE-family
/// correlation.
/// @param endpoint Analytic convention. Only PBE accepts LowDensity.
/// @return XCOutput with energy density and potential derivatives.
XCOutput evaluate_xc(XCType type, double rho_a, double rho_b, double sigma_aa = 0, double sigma_ab = 0,
                     double sigma_bb = 0, bool rounded_pw92 = false,
                     ATV::electronic::PbeEndpoint endpoint = ATV::electronic::PbeEndpoint::Native);

/// @brief Built-in semi-local XC provider, using the existing native math kernels.
class BuiltinXc final : public ATV::electronic::XcFunctional
{
  public:
    /// @brief Select a built-in functional's semi-local part.
    /// @param type Molecular functional identity. Custom is invalid.
    explicit BuiltinXc(XCType type);
    /// @brief Built-in identity, including its separately applied exact exchange.
    /// @return Selected built-in functional.
    [[nodiscard]] XCType type() const noexcept { return type_; }
    [[nodiscard]] ATV::electronic::XcIngredients ingredients() const noexcept override { return ingredients_; }
    [[nodiscard]] bool supports(ATV::electronic::XcSpin spin, ATV::electronic::XcOrder order) const noexcept override;

  protected:
    void evaluate_batch(const ATV::electronic::XcBatch& in, ATV::electronic::XcOrder order,
                        ATV::electronic::XcOutput& out) const override;

  private:
    XCType type_;
    ATV::electronic::XcIngredients ingredients_ = ATV::electronic::XcIngredients::Rho;
};

} // namespace ATV::cpu::xc
