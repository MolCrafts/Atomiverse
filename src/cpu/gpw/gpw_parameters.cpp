/// @file cpu/gpw/gpw_parameters.cpp
/// @brief Checks of the GPW parameters.

#include "atomiverse/cpu/gpw/gpw_parameters.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/scf/internal/xdm.h"

namespace ATV::cpu::gpw
{

namespace
{

/// Refuse the value of one parameter.
[[noreturn]] void reject(const std::string& parameter, const std::string& range, const std::string& got)
{
    throw std::invalid_argument("GpwDft: " + parameter + " must be " + range + " (got " + got + ")");
}

double positive(const std::string& parameter, double value)
{
    if (!(value > 0) || !std::isfinite(value))
        reject(parameter, "finite and > 0", std::to_string(value));
    return value;
}

double nonnegative(const std::string& parameter, double value)
{
    if (!(value >= 0) || !std::isfinite(value))
        reject(parameter, "finite and >= 0", std::to_string(value));
    return value;
}

int at_least(const std::string& parameter, int minimum, int value)
{
    if (value < minimum)
        reject(parameter, ">= " + std::to_string(minimum), std::to_string(value));
    return value;
}

void check_potential(const GthPotential& pot, int z)
{
    constexpr int limit = std::numeric_limits<int>::max();
    if (pot.zion < 1 || pot.zion > z)
        reject("zion", "in 1..Z", std::to_string(pot.zion));
    positive("rloc [Bohr]", pot.rloc);
    if (pot.cloc.size() > limit / 2 || !std::ranges::all_of(pot.cloc, [](double c) { return std::isfinite(c); }))
        throw std::invalid_argument("Kind: invalid local polynomial coefficients");
    int previous = -1;
    for (const auto& channel : pot.channels)
    {
        if (channel.l <= previous || channel.l > GthNonlocalChannel::kMaxL)
            throw std::invalid_argument("Kind: projector channels must have increasing l in 0..6");
        previous = channel.l;
        const int n = channel.nproj;
        if (n < 0 || (n > 0 && n > limit / n) || channel.h.size() != static_cast<std::size_t>(n) * n)
            throw std::invalid_argument("Kind: h must be nproj by nproj");
        if (n > 0)
        {
            positive("projector radius [Bohr]", channel.r);
        }
        else
        {
            nonnegative("inactive projector radius [Bohr]", channel.r);
        }
        for (int i = 0; i < n; ++i)
        {
            for (int j = i; j < n; ++j)
            {
                if (!std::isfinite(channel.hij(i, j)) || channel.hij(i, j) != channel.hij(j, i))
                    throw std::invalid_argument("Kind: h must be finite and symmetric");
            }
        }
    }
}

// C++ callers can edit the value after construction. Check it again when
// the method takes ownership, before any shell or projector indexing.
void check_kind(const Kind& kind)
{
    const int z = static_cast<int>(kind.element);
    const auto& pot = kind.pot;
    if (z < 1 || z > 118 || kind.basis.element != kind.element || pot.element != kind.element)
        throw std::invalid_argument("Kind: basis and potential must match the element (Z in 1..118)");
    if (kind.basis.sets.empty())
        throw std::invalid_argument("Kind: supply at least one basis set");

    constexpr int limit = std::numeric_limits<int>::max();
    int orbitals = 0;
    for (const auto& set : kind.basis.sets)
    {
        if (set.lmin < 0 || set.lmax < set.lmin || set.lmax > GaussianBasisSet::kMaxL ||
            !std::cmp_equal(set.nshell.size(), set.lmax - set.lmin + 1))
            throw std::invalid_argument("Kind: nshell must span the angular momenta in 0..6");
        int columns = 0;
        for (int l = set.lmin; l <= set.lmax; ++l)
        {
            const int shells = set.nshell_l(l);
            const int width = 2 * l + 1;
            if (shells < 0 || shells > (limit - orbitals) / width)
                throw std::invalid_argument("Kind: invalid or overflowing shell count");
            orbitals += shells * width;
            columns += shells;
        }
        if (columns == 0 || columns != set.ncoef || set.exps.empty() ||
            set.exps.size() > static_cast<std::size_t>(limit / columns) || set.coef.size() != set.exps.size() * columns)
            throw std::invalid_argument("Kind: coef must have one row per exponent and one column per shell");
        for (double exponent : set.exps)
            positive("Gaussian exponent", exponent);
        for (int col = 0; col < columns; ++col)
        {
            bool nonzero = false;
            for (int row = 0; row < set.nexp(); ++row)
            {
                const double value = set.coef_at(row, col);
                if (!std::isfinite(value))
                    reject("contraction coefficient", "finite", std::to_string(value));
                nonzero = nonzero || value != 0;
            }
            if (!nonzero)
                throw std::invalid_argument("Kind: zero contraction column");
        }
    }

    check_potential(pot, z);
}

/// Descending cutoffs below the finest grid [Ry].
void check_subgrids(double cutoff_ry, const std::vector<double>& subgrids)
{
    double finer = cutoff_ry;
    for (const double cutoff : subgrids)
    {
        if (!(cutoff > 0 && cutoff < finer))
        {
            throw std::invalid_argument("GpwDft: subgrid_cutoffs_ry must be > 0 and descend from cutoff_ry [Ry]");
        }
        finer = cutoff;
    }
}

} // namespace

Kind::Kind(molrs::Element species, GaussianBasis orbitals, GthPotential core)
    : element(species), basis(std::move(orbitals)), pot(std::move(core))
{
    check_kind(*this);
}

GpwParameters::GpwParameters(std::vector<Kind> kinds, double cutoff_ry, xc::XCType xc,
                             std::vector<double> subgrid_cutoffs_ry, std::optional<int> levels)
    : kinds_(std::move(kinds)), subgrid_cutoffs_ry_(std::move(subgrid_cutoffs_ry)),
      cutoff_ry_(positive("cutoff_ry [Ry]", cutoff_ry)), xc_(xc),
      ngrids_(levels.value_or(1 + static_cast<int>(subgrid_cutoffs_ry_.size())))
{
    require_gpw_xc(xc_);
    check_subgrids(cutoff_ry_, subgrid_cutoffs_ry_);
    for (auto kind = kinds_.begin(); kind != kinds_.end(); ++kind)
    {
        check_kind(*kind);
        if (std::any_of(kinds_.begin(), kind, [&](const Kind& other) { return other.element == kind->element; }))
        {
            throw std::invalid_argument("GpwDft: duplicate Kind for Z=" +
                                        std::to_string(static_cast<int>(kind->element)));
        }
    }
}

double GpwParameters::residual_tol() const { return residual_tol_.value_or(std::min(1e-5, 1e3 * tol_)); }

void GpwParameters::set_convergence(double tol, std::optional<double> residual)
{
    positive("tol [Ha]", tol);
    if (residual)
        positive("the residual_tol threshold [Ha]", *residual);
    tol_ = tol;
    residual_tol_ = residual;
}

void GpwParameters::set_max_iter(int max_iter) { max_iter_ = at_least("max_iter", 0, max_iter); }

void GpwParameters::set_diis(int history) { diis_history_ = at_least("the DIIS history", 0, history); }

void GpwParameters::set_mixing(double fraction)
{
    if (!(fraction > 0 && fraction <= 1))
        reject("the mixing fraction", "in (0, 1]", std::to_string(fraction));
    mix_beta_ = fraction;
}

void GpwParameters::set_level_shift(double shift_ha) { level_shift_ = nonnegative("level_shift [Ha]", shift_ha); }

void GpwParameters::set_orbital_transformation(bool on)
{
    use_ot_ = on;
    // OT leaves no canonical virtual orbitals for a correlation method.
    ++revision_;
}

void GpwParameters::set_charge(int charge)
{
    charge_ = charge;
    n_occ_ = 0;
    ++revision_;
}

void GpwParameters::set_spin(int n_alpha, int n_beta, std::vector<double> atom_guess)
{
    at_least("n_alpha", 0, n_alpha);
    at_least("n_beta", 0, n_beta);
    if (n_beta > std::numeric_limits<int>::max() - n_alpha)
        throw std::invalid_argument("GpwDft: n_alpha + n_beta exceeds the supported electron count");
    if (n_alpha + n_beta < 1)
        throw std::invalid_argument("GpwDft: n_alpha + n_beta must be >= 1 (got 0)");
    if (!std::ranges::all_of(atom_guess, [](double moment) { return std::isfinite(moment); }))
        throw std::invalid_argument("GpwDft: atom_guess must be finite");
    spin_ = SpinCounts{n_alpha, n_beta};
    atom_spin_guess_ = std::move(atom_guess);
    n_occ_ = 0;
    ++revision_;
}

void GpwParameters::set_smearing(ATV::electronic::Smearing kind, double width_ry, int order)
{
    if (kind == ATV::electronic::Smearing::gaussian)
        throw std::invalid_argument("GpwDft: gaussian smearing is not implemented; use fermi_dirac");
    positive("the smearing width [Ry]", width_ry);
    at_least("the Methfessel-Paxton order", 1, order);
    smearing_ = kind;
    degauss_ = width_ry;
    mp_order_ = order;
    ++revision_;
}

void GpwParameters::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    (void)mesh.validate();
    k_points_ = mesh;
    ++revision_;
}

void GpwParameters::set_k_points(ATV::electronic::KPointList list)
{
    (void)electronic::sample_kpoints(list);
    k_points_ = std::move(list);
    ++revision_;
}

bool GpwParameters::uses_kpath() const
{
    const auto* mesh = std::get_if<ATV::electronic::MonkhorstPack>(&k_points_);
    return smearing_ != ATV::electronic::Smearing::none || mesh == nullptr || !mesh->is_gamma_only();
}

void GpwParameters::set_dispersion(ATV::gpw::Dispersion dispersion)
{
    if (const auto* refs = ATV::gpw::xdm_references(dispersion))
        scf::internal::validate_references(*refs);
    if (const auto* d2 = std::get_if<ATV::pw::D2>(&dispersion))
        pw::internal::validate_dispersion(*d2, xc_);
    if (const auto* d3 = std::get_if<ATV::gpw::D3>(&dispersion))
        positive("the D3 cutoff [Bohr]", d3->cutoff_bohr);
    if (const auto* mbd = std::get_if<ATV::gpw::MBD>(&dispersion); mbd != nullptr && mbd->k_mesh)
    {
        for (const int points : *mbd->k_mesh)
            at_least("each axis of the MBD k mesh", 1, points);
    }
    dispersion_ = std::move(dispersion);
    ++revision_;
}

void GpwParameters::set_plus_u(std::vector<PlusU> shells)
{
    for (const PlusU& shell : shells)
    {
        nonnegative("U-J [eV]", shell.u_minus_j_ev);
        at_least("the DFT+U angular momentum", 0, shell.l);
        if (shell.projector != PlusUProjector::NetMulliken)
            continue;
        if (std::ranges::any_of(shells, [&](const PlusU& other) {
                return other.projector != shell.projector ||
                       (&other != &shell && other.element == shell.element && other.l == shell.l);
            }))
            throw std::invalid_argument("GpwDft: use one projector and one U per element and shell");
    }
    plus_u_ = std::move(shells);
    ++revision_;
}

void GpwParameters::set_nonperiodic(bool isolated, bool wrap_products)
{
    if (wrap_products && !isolated)
        throw std::invalid_argument("GpwDft: wrap_products needs an isolated system, set_nonperiodic(true, true)");
    nonperiodic_ = isolated;
    mt_wrap_products_ = wrap_products;
    ++revision_;
}

void GpwParameters::set_grid(int levels, double rel_cutoff_ry, double progression_factor, bool commensurate)
{
    at_least("the number of density grids", 1, levels);
    if (!std::isfinite(rel_cutoff_ry))
        reject("rel_cutoff [Ry]", "finite", std::to_string(rel_cutoff_ry));
    if (!(progression_factor > 1) || !std::isfinite(progression_factor))
        reject("progression_factor", "finite and > 1", std::to_string(progression_factor));
    if (!subgrid_cutoffs_ry_.empty() && (commensurate || std::cmp_not_equal(subgrid_cutoffs_ry_.size() + 1, levels)))
    {
        throw std::invalid_argument("GpwDft: the explicit subgrid cutoffs fix " +
                                    std::to_string(subgrid_cutoffs_ry_.size() + 1) +
                                    " density grids that are not commensurate");
    }
    ngrids_ = levels;
    rel_cutoff_ = rel_cutoff_ry;
    progression_factor_ = progression_factor;
    commensurate_ = commensurate;
    ++revision_;
}

void GpwParameters::set_local_pp_on_grid(bool on_grid)
{
    local_pp_on_grid_ = on_grid;
    ++revision_;
}

void GpwParameters::set_eps_default(double eps)
{
    if (!(eps > 0 && eps < 1))
        reject("eps_default", "in (0, 1)", std::to_string(eps));
    eps_default_ = eps;
    ++revision_;
}

void GpwParameters::set_lindep_threshold(double threshold)
{
    lindep_threshold_ = nonnegative("lindep_threshold", threshold);
    ++revision_;
}

void GpwParameters::set_stress_strain(double step)
{
    if (!(step > 0 && step < 0.1))
        reject("the strain step", "in (0, 0.1)", std::to_string(step));
    stress_strain_h_ = step;
}

void GpwParameters::set_stress_axes(std::array<bool, 3> axes)
{
    if (axes == std::array{false, false, false})
        throw std::invalid_argument("GpwDft: stress_axes masks every axis; keep at least one");
    stress_axes_ = axes;
}

void GpwParameters::validate_combination() const
{
    if (charge_ != 0 && nonperiodic_)
        throw std::invalid_argument("GpwDft: nonzero charge requires periodic boundaries");
    if (charge_ != 0 && std::holds_alternative<ATV::gpw::D4>(dispersion_))
        throw std::invalid_argument("GpwDft: D4 requires zero cell charge");
    if (ATV::gpw::xdm_references(dispersion_) &&
        (!nonperiodic_ || mt_wrap_products_ || uses_kpath() || is_uks() || xc_ != xc::XCType::PBE || max_iter_ == 0))
    {
        throw std::invalid_argument("Density-derived XDM requires an isolated restricted PBE Gamma solve "
                                    "without wrapping, smearing or fixed density");
    }
    if (nonperiodic_)
    {
        const auto* mbd = std::get_if<ATV::gpw::MBD>(&dispersion_);
        if (std::holds_alternative<ATV::pw::D2>(dispersion_) ||
            std::holds_alternative<ATV::gpw::NonlocalCorrelation>(dispersion_) || (mbd != nullptr && mbd->k_mesh))
        {
            throw std::invalid_argument("GpwDft: D2, nonlocal correlation and MBD with a k mesh need a periodic cell, "
                                        "not nonperiodic boundaries");
        }
    }
    if (uses_kpath())
    {
        if (nonperiodic_)
            throw std::invalid_argument("GpwDft: k-point sampling does not support nonperiodic boundaries");
        if (level_shift_ != 0.0)
            throw std::invalid_argument("GpwDft: k-point sampling does not support level shifting");
    }
    if (use_ot_ && smearing_ != ATV::electronic::Smearing::none)
    {
        throw std::invalid_argument("GpwDft: the orbital transformation minimizes over filled orbitals and has no "
                                    "fractional occupations; for smearing call set_orbital_transformation(false)");
    }
    const bool gamma_uks = is_uks() && !uses_kpath();
    if (!plus_u_.empty() && plus_u_.front().projector == PlusUProjector::NetMulliken && (!gamma_uks || use_ot_))
        throw std::invalid_argument("GpwDft: Net Mulliken DFT+U requires Γ UKS without OT or smearing");
    if (!is_uks() && !uses_kpath() &&
        std::ranges::any_of(plus_u_, [](const PlusU& shell) { return shell.u_minus_j_ev > 0; }))
    {
        throw std::invalid_argument("GpwDft: DFT+U (plus_u) is not supported for a closed shell at Γ; use set_spin or "
                                    "set_k_points");
    }
}

void GpwParameters::require_plus_u_shells(const std::vector<internal::GpwAtom>& atoms) const
{
    for (const PlusU& shell : plus_u_)
    {
        if (shell.projector == PlusUProjector::NetMulliken && std::ranges::none_of(atoms, [&](const auto& atom) {
                return atom.z == static_cast<int>(shell.element) &&
                       std::ranges::find(atom.basis_l, shell.l) != atom.basis_l.end();
            }))
            throw std::invalid_argument("GpwDft: Net Mulliken shell absent from Frame basis");
    }
}

void GpwParameters::derive_occupation(const std::vector<internal::GpwAtom>& atoms, bool validate_spin)
{
    if (is_uks() && !validate_spin)
        return;
    long long electrons = -static_cast<long long>(charge_);
    const auto* refs = ATV::gpw::xdm_references(dispersion_);
    for (const auto& atom : atoms)
    {
        if (refs && std::ranges::find(*refs, atom.z, &dispersion::XDMReference::z) == refs->end())
            throw std::invalid_argument("XDM missing neutral reference for Z=" + std::to_string(atom.z));
        electrons += std::llround(atom.z_val);
    }
    if (electrons < 1 || electrons > std::numeric_limits<int>::max())
    {
        reject("electron count after applying charge", "positive and representable as an int",
               std::to_string(electrons));
    }
    if (is_uks())
    {
        if (n_alpha() + n_beta() != electrons)
        {
            throw std::invalid_argument("GpwDft: n_alpha + n_beta must equal the valence count minus charge (" +
                                        std::to_string(electrons) + ")");
        }
        return;
    }
    if (electrons % 2 != 0)
    {
        throw std::invalid_argument("GpwDft: a closed shell needs an even electron count after applying charge (got " +
                                    std::to_string(electrons) + "), call set_spin(n_alpha, n_beta)");
    }
    n_occ_ = static_cast<int>(electrons / 2);
}

} // namespace ATV::cpu::gpw
