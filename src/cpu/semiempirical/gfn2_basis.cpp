/// @file src/cpu/semiempirical/gfn2_basis.cpp
/// @brief GFN2-xTB basis allocation, orbital counts and shell parameters.
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include "xtb_system.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2AesKexp;
using basis_data::kGfn2AesRmax;
using basis_data::kGfn2AesShift;
using basis_data::kGfn2Elements;
using basis_data::kXtbEvInHartree;
using internal::gfn2::is_finite;

namespace
{
const Gfn2ElementRow& element_row(int z, DftbBoundary boundary)
{
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != z)
            continue;
        if (boundary == DftbBoundary::lattice && !row.supports_lattice)
            throw std::invalid_argument("GFN2: element Z=" + std::to_string(z) + " requires the cluster boundary");
        return row;
    }
    throw std::runtime_error("GFN2: unsupported element Z=" + std::to_string(z) +
                             " (static tables cover H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I)");
}

int n_ao_of(const Gfn2ElementRow& e)
{
    int n = 0;
    for (int s = 0; s < e.n_shell; ++s)
        n += 2 * e.l[s] + 1;
    return n;
}
} // namespace

void GFN2::build(const BuildContext& ctx)
{
    clear_results_();
    if (!ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
        throw std::invalid_argument("GFN2 requires a registered full NeighborList");
    prepare_basis_(ctx);
}

void GFN2::prepare_basis_(const BuildContext& ctx)
{
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto values = ctx.frame.span(key);
        if (!std::all_of(values.data(), values.data() + ctx.frame.nlocal(), is_finite))
            throw std::invalid_argument("GFN2 requires finite coordinates");
    }
    const int n = ctx.frame.nlocal();
    if (n < 1)
        throw std::invalid_argument("GFN2: empty frame");
    const auto type = ctx.frame.span(kAtom_atomic_number);
    int n_ao = 0;
    std::size_t shells = 0;
    for (int a = 0; a < n; ++a)
    {
        const auto& row = element_row(type[a], boundary_);
        n_ao += n_ao_of(row);
        shells += row.n_shell;
    }
    // Explicit DSTEDC('I') workspace plus room for blocked SYTRD/ORMTR.
    const auto nbf = static_cast<std::size_t>(n_ao);
    if (nbf == 0 || 1.0 + 6.0 * n_ao + 2.0 * n_ao * n_ao > std::numeric_limits<int>::max())
        throw std::invalid_argument("GFN2: invalid basis dimension");
    const std::array<std::size_t, 2> shape{nbf, nbf};
    cholesky_.resize(shape);
    off_diagonal_.resize(nbf);
    reflectors_.resize(nbf);
    work_.resize(std::max(1 + 4 * nbf + nbf * nbf, 64 * nbf));
    iwork_.resize(3 + 5 * nbf);
    overlap_.resize(shape);
    core_.resize(shape);
    density_.resize(shape);
    dip_.resize(nbf * nbf);
    quad_.resize(nbf * nbf);
    for (auto* m : {&input_, &output_})
    {
        m->q.resize(n);
        m->mu.resize(n);
        m->th.resize(n);
    }
    vq_.resize(n);
    vmu_.resize(n);
    vth_.resize(n);
    dEdq_d4_.resize(n);
    dn_in_.resize(shells);
    dn_.resize(shells);
    vsh_.resize(shells);
    mutable_charges_().reserve(n);
    evaluation_ = std::make_shared<Evaluation>(*this, ctx.frame);
    evaluation_->prepare(ctx, shells, nbf);
}

void GFN2::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    clear_results_();
    if (evaluation_ && evaluation_->lattice && has_input_change(changes, InputChange::Cell))
        evaluation_->lattice->prepare(ctx.frame.box);
}

void GFN2::destroy(const DestroyContext& ctx)
{
    if (evaluation_ && evaluation_->scc.execution_plan())
        evaluation_->scc.destroy_on(evaluation_->local ? *evaluation_->local : *ctx.runtime.exec.runtime);
    // Evaluate writes its Frame back to the caller, even across repeated
    // passes. Undo lossy wraps after the last consumer has used the halo.
    // Time-stepping drivers keep their current coordinates and images.
    const auto* host = ctx.runtime.exec.runtime;
    if (evaluation_ && !evaluation_->wraps.empty() && host && host->active_kind() == PhaseKind::Evaluate)
    {
        const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
        const auto x = ctx.frame.span(kAtom_x);
        const auto y = ctx.frame.span(kAtom_y);
        const auto z = ctx.frame.span(kAtom_z);
        const auto image = ctx.frame.span(kAtom_image);
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            const internal::Gfn2Position position{{x[i], y[i], z[i]}, {image(i, 0), image(i, 1), image(i, 2)}};
            if (const auto* wrap = evaluation_->matching_wrap(tags[i], position))
            {
                x[i] = wrap->original.point[0];
                y[i] = wrap->original.point[1];
                z[i] = wrap->original.point[2];
                for (int d = 0; d < 3; ++d)
                    image(i, d) = wrap->original.image[d];
            }
        }
    }
    evaluation_.reset();
}

void GFN2::Evaluation::assign_basis()
{
    double n_elec = -static_cast<double>(m.charge_);
    for (int a = 0; a < n_at; ++a)
    {
        el[static_cast<std::size_t>(a)] = &element_row(Z[a], m.boundary_);
        const auto& e = *el[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
            n_elec += e.refocc[s];
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + n_ao_of(e);
        sh0[static_cast<std::size_t>(a) + 1] = sh0[static_cast<std::size_t>(a)] + e.n_shell;
    }
    n_ao = ao0[nat];
    n_sh = sh0[nat];
    if (m.work_.empty() || vq.size() != static_cast<std::size_t>(n_at) ||
        S.shape()[0] != static_cast<std::size_t>(n_ao) || shells.size() != static_cast<std::size_t>(n_sh))
        throw std::logic_error("GFN2: rebuild after a basis size change");
    if (n_elec > 2.0 * n_ao)
        throw std::invalid_argument("GFN2: charge exceeds orbital capacity");
    if (!std::isfinite(n_elec) || n_elec < 0 || std::fabs(n_elec - std::round(n_elec)) > 1e-9)
        throw std::runtime_error("GFN2: charge must leave a nonnegative integer valence count");
    const BigInt electrons = std::llround(n_elec);
    const BigInt unpaired = m.multiplicity_ - 1;
    if (unpaired == 0 && electrons % 2 != 0)
        throw std::runtime_error("GFN2: odd valence count requires an even multiplicity");
    if (unpaired > electrons || unpaired > 2 * BigInt{n_ao} - electrons || (electrons - unpaired) % 2 != 0)
    {
        throw std::invalid_argument(
            "GFN2: choose a multiplicity compatible with the valence count and orbital capacity");
    }
    n_paired = static_cast<int>((electrons - unpaired) / 2);
    n_occ = n_paired + static_cast<int>(unpaired);
    n_virt = n_ao - n_occ;
    for (int i = 0; i < n_ao; ++i)
    {
        spin_occupations[0][U(i)] = i < n_occ ? 1. : 0.;
        spin_occupations[1][U(i)] = i < n_paired ? 1. : 0.;
        occupations[U(i)] = spin_occupations[0][U(i)] + spin_occupations[1][U(i)];
    }
    alpha_channel.active = n_occ;
    beta_channel.active = n_paired;

    for (int a = 0; a < n_at; ++a)
    {
        const auto& e = *el[static_cast<std::size_t>(a)];
        int ish = sh0[static_cast<std::size_t>(a)];
        int iao = ao0[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
        {
            Shell sh;
            sh.atom = a;
            sh.l = e.l[s];
            sh.n_prim = e.n_prim[s];
            sh.ao0 = iao;
            sh.partner_begin = iao;
            sh.zeta = e.zeta[s];
            internal::basis::sto_ng(sh.n_prim, e.pqn[s], sh.l, sh.zeta, sh.alpha, sh.coeff);
            sh.min_alpha = *std::min_element(sh.alpha, sh.alpha + sh.n_prim);
            shells[static_cast<std::size_t>(ish)] = sh;
            const int nao = 2 * sh.l + 1;
            for (int u = 0; u < nao; ++u)
            {
                ao_shell[static_cast<std::size_t>(iao) + u] = ish;
                ao_atom[static_cast<std::size_t>(iao) + u] = a;
            }
            iao += nao;
            ++ish;
        }
    }
}

void GFN2::Evaluation::shell_parameters()
{
    for (int a = 0; a < n_at; ++a)
    {
        const auto& e = *el[static_cast<std::size_t>(a)];
        const int is0 = sh0[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
        {
            const int ish = is0 + s;
            selfe[static_cast<std::size_t>(ish)] =
                e.level[s] * kXtbEvInHartree - e.kcn[s] * kXtbEvInHartree * cn[static_cast<std::size_t>(a)];
            hardness[static_cast<std::size_t>(ish)] = e.hubbard * e.lgam[s];
            const double k3 = basis_data::kGfn2ThirdOrder[e.l[s]];
            gam3[static_cast<std::size_t>(ish)] = e.gam3 * k3;
            n0sh[static_cast<std::size_t>(ish)] = e.refocc[s];
        }
    }

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[U(a)];
        const double ex = std::exp(-kGfn2AesKexp * (cn[U(a)] - ea.mpvcn - kGfn2AesShift));
        r0[U(a)] = ea.mprad + (kGfn2AesRmax - ea.mprad) / (1.0 + ex);
        dr0dcn[U(a)] = (kGfn2AesRmax - ea.mprad) * kGfn2AesKexp * ex / ((1.0 + ex) * (1.0 + ex));
    }
}
} // namespace ATV::cpu::semiempirical
