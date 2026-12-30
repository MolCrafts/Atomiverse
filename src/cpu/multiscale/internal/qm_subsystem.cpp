/// @file src/cpu/multiscale/internal/qm_subsystem.cpp
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/multiscale/link_atom.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::multiscale::internal
{

namespace
{
// Check every site before preparing the QM geometry or pruning distant pairs.
void require_finite_inputs(const Frame& frame)
{
    const int n = frame.nlocal();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_charge})
    {
        const auto values = frame.span(key);
        for (LocalInt row = 0; row < n; ++row)
        {
            if (!std::isfinite(values[row]))
            {
                throw std::invalid_argument("QmSubsystem: atoms." + std::string(key.key) + " must be finite at row " +
                                            std::to_string(row));
            }
        }
    }
}

constexpr const char* kMaskHowto = "Insert and fill kAtomQm before build():\n"
                                   "  frame.block(\"atoms\").insert(\"qm\",\n"
                                   "      ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate,\n"
                                   "                 kDynamicFieldId});\n"
                                   "  auto qm = frame.span(cpu::kAtomQm);\n"
                                   "  qm[i] = 1;  // 1 = QM, 0 = MM; species from kAtom_atomic_number\n"
                                   "See atomiverse/cpu/multiscale/qm_mask.h.";

} // namespace

void QmSubsystem::resolve_mask_(const Frame& frame)
{
    qm_rows_.clear();
    qm_z_.clear();
    const int n = frame.nlocal();
    const auto* const howto = std::string_view(mask_.key) == kAtomQm.key
                                  ? kMaskHowto
                                  : "Insert and fill atoms.qm_intermediate (kAtomQmIntermediate) "
                                    "before build(): select every QM row and any additional "
                                    "intermediate rows with 1, all others with 0.";
    const Block* atoms = nullptr;
    try
    {
        atoms = &frame.blocks.at("atoms");
    }
    catch (...)
    {
        throw std::runtime_error(std::string("QmSubsystem: atoms block missing. ") + howto);
    }
    if (!atoms->contains(mask_.key))
    {
        throw std::runtime_error("QmSubsystem: atoms." + std::string(mask_.key) + " column missing. " + howto);
    }
    if (!(atoms->columns().at(mask_.key).flags() & kColMigrate))
    {
        throw std::invalid_argument("QmSubsystem: atoms." + std::string(mask_.key) +
                                    " must follow its atoms when the neighbor list sorts them. "
                                    "Insert it with kColMigrate.");
    }
    const auto qm = frame.span(mask_);
    for (int i = 0; i < n; ++i)
    {
        if (qm[i] == 1)
        {
            qm_rows_.push_back(i);
        }
        else if (qm[i] != 0)
        {
            throw std::invalid_argument("QmSubsystem: atoms." + std::string(mask_.key) +
                                        " values must be 0 (MM) or 1 (QM); row " + std::to_string(i) + " is " +
                                        std::to_string(qm[i]));
        }
    }
    if (qm_rows_.empty())
    {
        throw std::runtime_error("QmSubsystem: atoms." + std::string(mask_.key) + " is all-zero (no QM atoms). " +
                                 howto);
    }
    // The QM engine keys basis / parameters on species, which is the
    // Frame's species column — never the force-field type.
    const auto species = frame.span(kAtom_atomic_number);
    for (const int i : qm_rows_)
    {
        if (species[i] <= 0)
        {
            throw std::invalid_argument("QmSubsystem: QM atom row " + std::to_string(i) + " has atomic number " +
                                        std::to_string(species[i]) +
                                        "; a QM atom needs a real element (Z > 0) in "
                                        "kAtom_atomic_number");
        }
        qm_z_.push_back(species[i]);
    }
    n_qm_real_ = static_cast<int>(qm_rows_.size());
}

void QmSubsystem::allocate_private_frame_()
{
    n_fqm_ = n_qm_real_ + static_cast<int>(resolved_links_.size());
    qm_frame_ = std::make_unique<Frame>(n_fqm_);
    // The QM engine reads species; the private frame carries no
    // force-field type it could be confused with.
    qm_frame_->block("atoms").erase(kAtom_type.key);
}

void QmSubsystem::set_link_scale(double g)
{
    if (!(g > 0.0) || !(g < 1.0))
        throw std::invalid_argument("QmSubsystem: link_scale must be in (0,1)");
    link_scale_ = g;
}

void QmSubsystem::set_embed_cutoff(double cutoff)
{
    if (!(cutoff > 0.0))
        throw std::invalid_argument("QmSubsystem: embed_cutoff must be > 0");
    embed_cutoff_ = cutoff;
}

void QmSubsystem::set_conversions_(units::Style style, const Frame& frame)
{
    if (units::has_frame_units(frame) || style != units::Style::lj)
    {
        const auto source =
            units::has_frame_units(frame)
                ? units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame))
                : units::PhysicalUnits::from_style(style);
        const auto target = units::PhysicalUnits::from_style("electronic");
        length_to_qm_ = units::Conversion(source.length(), target.length());
        charge_to_qm_ = units::Conversion(source.charge(), target.charge());
        energy_from_qm_ = units::Conversion(target.energy(), source.energy());
        force_from_qm_ = units::Conversion(target.force(), source.force());
    }
}

void QmSubsystem::require_neutral_rows_(const Frame& frame) const
{
    const auto charge = frame.span(kAtom_charge);
    const auto tags = frame.span(kAtom_tag);
    // Exclusion invariant: QM charges must be 0 for electrostatic paths.
    std::ostringstream bad;
    bool any_bad = false;
    for (int i : qm_rows_)
    {
        if (std::abs(static_cast<double>(charge[i])) > 1e-14)
        {
            if (any_bad)
                bad << ", ";
            bad << tags[i];
            any_bad = true;
        }
    }
    if (any_bad)
    {
        throw std::runtime_error("QmSubsystem: QM atoms must have kAtom_charge == 0 "
                                 "(Coulomb styles exclude them by construction). Offending "
                                 "tags: " +
                                 bad.str());
    }
}

void QmSubsystem::find_links_(const Frame& frame)
{
    // Derive covalent QM/MM cuts from mask × bond topology (no user links()).
    // No bonds ⇒ zero links (LJ / nonbonded QM/MM is valid).
    resolved_links_.clear();
    link_mm_tags_.clear();
    // Dedupe unordered tag pairs (bonds may be listed once on min-tag owner).
    std::unordered_set<std::string> seen_pairs;

    const auto tags = frame.span(kAtom_tag);
    const bool has_bonds =
        frame.blocks.at("atoms").contains("num_bond") && frame.blocks.at("atoms").contains("bond_atom");
    if (!has_bonds)
        return;
    const int n = frame.nlocal();
    const TagIndex* index = &frame.meta.get(kTagIndex);
    TagIndex local;

    const auto num_bond = frame.span(kAtom_num_bond);
    const auto bond_atom = frame.span(kAtom_bond_atom);
    const auto qm_mask = frame.span(mask_);
    for (int i = 0; i < n; ++i)
    {
        const int nb = num_bond[static_cast<std::size_t>(i)];
        for (int m = 0; m < nb; ++m)
        {
            const TagInt partner_tag = bond_atom(i, m);
            // Bond columns can be empty. Only index local rows if a
            // partner cannot be resolved through the published index.
            auto it = index->find(partner_tag);
            if (index != &local &&
                (it == index->end() || it->second < 0 || it->second >= n || tags[it->second] != partner_tag))
            {
                local.reserve(n);
                for (int row = 0; row < n; ++row)
                    local[tags[row]] = row;
                index = &local;
                it = index->find(partner_tag);
            }
            if (it == index->end())
                continue;
            const int j = it->second;
            const bool qi = qm_mask[i] == 1;
            const bool qj = qm_mask[j] == 1;
            if (qi == qj)
                continue; // both QM or both MM
            const int qm_row = qi ? i : j;
            const int mm_row = qi ? j : i;
            const TagInt tq = tags[qm_row];
            const TagInt tm = tags[mm_row];
            const TagInt lo = std::min(tq, tm);
            const TagInt hi = std::max(tq, tm);
            const std::string key =
                std::to_string(static_cast<long long>(lo)) + ":" + std::to_string(static_cast<long long>(hi));
            if (!seen_pairs.insert(key).second)
                continue;
            link_mm_tags_.insert(tm);
            resolved_links_.push_back({qm_row, mm_row, tq, tm, -1});
        }
    }
}

void QmSubsystem::build(const BuildContext& ctx, int mpi_size, bool require_embedding)
{
    built_ = false;
    if (require_embedding && sign_ < 0)
        throw std::invalid_argument("Subtractive QM requires mechanical embedding");
    auto& frame = ctx.frame;
    set_conversions_(ctx.runtime.units.style, frame);
    if (mpi_size > 1)
    {
        throw std::runtime_error("QmSubsystem: MPI (mpi_size > 1) is not supported in v1 "
                                 "(serial replicated-frame only)");
    }
    if (!engine_)
        throw std::runtime_error("QmSubsystem: no engine — call set_evaluator(...) before build()");
    embedding_ = require_embedding ? engine_->as_embedding() : nullptr;
    if (require_embedding && !embedding_)
    {
        throw std::runtime_error("QmSubsystem: engine '" + engine_->qm_evaluator_name() +
                                 "' is not embedding-capable (as_embedding() is null). "
                                 "Use a mean-field method (RHF/RKS/…) or another "
                                 "EmbeddingEvaluator.");
    }

    require_finite_inputs(frame);
    resolve_mask_(frame);

    if (require_embedding)
        require_neutral_rows_(frame);
    find_links_(frame);
    allocate_private_frame_();
    for (std::size_t li = 0; li < resolved_links_.size(); ++li)
        resolved_links_[li].fqm_h_row = n_qm_real_ + static_cast<int>(li);

    const auto tags = std::as_const(frame).span(kAtom_tag);
    qm_tags_.clear();
    for (int row : qm_rows_)
        qm_tags_.push_back(tags[row]);
    resolve_rows_(frame);
    place_atoms_(frame);
    cpu::BuildContext bctx{ctx.runtime, *qm_frame_};
    if (embedding_)
    {
        const auto capacity = frame.nlocal() - n_qm_real_;
        site_hosts_.reserve(frame.nlocal());
        site_user_rows_.reserve(capacity);
        embedding_->embedding_sites(capacity).clear();
    }
    engine_->prepare(bctx);
    built_ = true;
}

void QmSubsystem::resolve_rows_(const Frame& frame)
{
    // The prepared basis and cap slots follow the original tag order.
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto mask = frame.span(mask_);
    const auto species = frame.span(kAtom_atomic_number);
    const int n = frame.nlocal();
    int count = 0;
    for (int i = 0; i < n; ++i)
    {
        if (mask[i] != 0 && mask[i] != 1)
            throw std::invalid_argument("QmSubsystem: atoms." + std::string(mask_.key) + " must contain 0 or 1");
        count += mask[i];
    }
    if (count != n_qm_real_)
        throw std::runtime_error("QmSubsystem: atoms." + std::string(mask_.key) + " atom count changed mid-run");
    const auto resolve = [&](int row, TagInt tag) {
        if (row < n && tags[row] == tag)
            return row;
        const auto& index = frame.meta.get(kTagIndex);
        const auto it = index.find(tag);
        if (it == index.end() || it->second < 0 || it->second >= n || tags[it->second] != tag)
            throw std::runtime_error("QmSubsystem: model or link tag missing mid-run");
        return it->second;
    };
    for (std::size_t k = 0; k < qm_rows_.size(); ++k)
    {
        const int row = resolve(qm_rows_[k], qm_tags_[k]);
        if (!mask[row] || species[row] != qm_z_[k])
        {
            throw std::runtime_error("QmSubsystem: atoms." + std::string(mask_.key) +
                                     " membership or species changed mid-run");
        }
        qm_rows_[k] = row;
    }
    for (auto& link : resolved_links_)
    {
        link.qm_row = resolve(link.qm_row, link.qm_tag);
        link.mm_row = resolve(link.mm_row, link.mm_tag);
    }
}

void QmSubsystem::place_atoms_(const Frame& frame)
{
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);

    auto qx = qm_frame_->span(kAtom_x);
    auto qy = qm_frame_->span(kAtom_y);
    auto qz = qm_frame_->span(kAtom_z);
    auto qtype = qm_frame_->span(kAtom_atomic_number);
    auto qtag = qm_frame_->span(kAtom_tag);
    auto qmass = qm_frame_->span(kAtom_mass);
    auto qfx = qm_frame_->span(kAtom_fx);
    auto qfy = qm_frame_->span(kAtom_fy);
    auto qfz = qm_frame_->span(kAtom_fz);

    // Keep the vacuum molecule together without changing the parent Frame.
    // Each MM partner uses its own reconstructed host as the image origin.
    using Position = std::array<double, 3>;
    const bool periodic = image_molecule_ && frame.box.volume() > 0.;
    const auto image = [&](int i, const Position& origin) -> Position {
        if (!periodic)
            return {x[i], y[i], z[i]};
        double dx = x[i] - origin[0];
        double dy = y[i] - origin[1];
        double dz = z[i] - origin[2];
        frame.box.min_image(dx, dy, dz);
        return {origin[0] + dx, origin[1] + dy, origin[2] + dz};
    };
    const int first = qm_rows_.front();
    const Position anchor{x[first], y[first], z[first]};
    for (std::size_t k = 0; k < qm_rows_.size(); ++k)
    {
        const auto q = image(qm_rows_[k], anchor);
        qx[k] = q[0];
        qy[k] = q[1];
        qz[k] = q[2];
        qtype[k] = qm_z_[k]; // species Z of the parent row
        qtag[k] = static_cast<TagInt>(k + 1);
        qmass[k] = 1.0;
        qfx[k] = qfy[k] = qfz[k] = 0;
    }
    for (const auto& rl : resolved_links_)
    {
        const int h = rl.fqm_h_row;
        double hx = 0;
        double hy = 0;
        double hz = 0;
        const auto q = image(rl.qm_row, anchor);
        // Reconstructing the host around the anchor can round its coordinates.
        // Measure the bond between the original rows before translating it.
        double dx = x[rl.mm_row] - x[rl.qm_row];
        double dy = y[rl.mm_row] - y[rl.qm_row];
        double dz = z[rl.mm_row] - z[rl.qm_row];
        if (periodic)
            frame.box.min_image(dx, dy, dz);
        if (dx == 0. && dy == 0. && dz == 0.)
        {
            throw std::invalid_argument("QmSubsystem: zero-length link bond at QM row " + std::to_string(rl.qm_row) +
                                        " and MM row " + std::to_string(rl.mm_row));
        }
        const Position m =
            periodic ? Position{q[0] + dx, q[1] + dy, q[2] + dz} : Position{x[rl.mm_row], y[rl.mm_row], z[rl.mm_row]};
        place_link_hydrogen(q[0], q[1], q[2], m[0], m[1], m[2], link_scale_, hx, hy, hz);
        qx[h] = hx;
        qy[h] = hy;
        qz[h] = hz;
        qtype[h] = 1; // H
        qtag[h] = h + 1;
        qmass[h] = 1.0;
        qfx[h] = qfy[h] = qfz[h] = 0;
    }
    for (int i = 0; i < n_fqm_; ++i)
    {
        qx[i] = length_to_qm_(qx[i]);
        qy[i] = length_to_qm_(qy[i]);
        qz[i] = length_to_qm_(qz[i]);
    }
    qm_frame_->box = frame.box;
    if (frame.box.volume() > 0.)
    {
        auto cell = frame.box.cell();
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                cell(i, j) = length_to_qm_(cell(i, j));
        }
        qm_frame_->box.set_cell(cell);
    }
    units::annotate(*qm_frame_, "electronic");
    qm_frame_->meta.get(kEnergy) = 0.0;
    qm_frame_->meta.get(kEnergyElectronic) = 0.0;
}

void QmSubsystem::select_sites_(const LaunchContext& ctx)
{
    site_hosts_.clear();
    if (!embedding_)
        return;
    const auto& frame = ctx.frame;
    const NearestPairs pairs(ctx, NeighborListMode::Full, embed_cutoff_, "QM/MM embedding");
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto qm = frame.span(mask_);
    site_hosts_.assign(static_cast<std::size_t>(frame.nlocal()), {});
    for (std::size_t k = 0; k < qm_rows_.size(); ++k)
    {
        pairs.for_each(qm_rows_[k], [&](int j, double dx, double dy, double dz, double r2) {
            // QM atoms are not sites, nor are the MM ends of cut bonds (Z1 charge deletion).
            if (qm[j] || link_mm_tags_.contains(tags[j]))
                return;
            auto& host = site_hosts_[j];
            if (host.qm < 0 || r2 < host.r2)
                host = {static_cast<int>(k), r2, {-dx, -dy, -dz}};
        });
    }
}

void QmSubsystem::place_sites_(const Frame& frame)
{
    site_user_rows_.clear();
    if (!embedding_)
    {
        // A borrowed engine may have just evaluated an embedded region.
        if (auto* capable = engine_->as_embedding())
            capable->embedding_sites(0).clear();
        return;
    }
    const auto charge = std::as_const(frame).span(kAtom_charge);
    const StorageReal* x = std::as_const(*qm_frame_).span(kAtom_x);
    const StorageReal* y = std::as_const(*qm_frame_).span(kAtom_y);
    const StorageReal* z = std::as_const(*qm_frame_).span(kAtom_z);
    auto& sites = embedding_->embedding_sites(0);
    sites.clear();
    for (std::size_t j = 0; j < site_hosts_.size(); ++j)
    {
        const auto& host = site_hosts_[j];
        if (host.qm < 0)
            continue;
        // The host is already in engine units. Only the minimum-image displacement needs conversion.
        const int i = host.qm;
        sites.push_back({.x = x[i] + length_to_qm_(host.d[0]),
                         .y = y[i] + length_to_qm_(host.d[1]),
                         .z = z[i] + length_to_qm_(host.d[2]),
                         .q = charge_to_qm_(static_cast<double>(charge[j]))});
        site_user_rows_.push_back(static_cast<int>(j));
    }

    embedding_->set_site_self_energy(false); // MM–MM owned by force field
}

void QmSubsystem::scatter_(Frame& frame, bool forces_requested, double e_qm)
{
    frame.meta.get(kEnergy) += sign_ * e_qm;
    frame.meta.get(kEnergyElectronic) += sign_ * e_qm;

    force_residual_ = {{0, 0, 0}};
    if (!forces_requested)
        return;

    AccReal* fx = frame.span(kAtom_fx);
    AccReal* fy = frame.span(kAtom_fy);
    AccReal* fz = frame.span(kAtom_fz);
    const AccReal* qfx = qm_frame_->span(kAtom_fx);
    const AccReal* qfy = qm_frame_->span(kAtom_fy);
    const AccReal* qfz = qm_frame_->span(kAtom_fz);

    for (std::size_t k = 0; k < qm_rows_.size(); ++k)
    {
        const int i = qm_rows_[k];
        fx[i] += sign_ * force_from_qm_(qfx[k]);
        fy[i] += sign_ * force_from_qm_(qfy[k]);
        fz[i] += sign_ * force_from_qm_(qfz[k]);
    }
    for (const auto& rl : resolved_links_)
    {
        const int h = rl.fqm_h_row;
        project_link_force(link_scale_, sign_ * force_from_qm_(qfx[h]), sign_ * force_from_qm_(qfy[h]),
                           sign_ * force_from_qm_(qfz[h]), fx[rl.qm_row], fy[rl.qm_row], fz[rl.qm_row], fx[rl.mm_row],
                           fy[rl.mm_row], fz[rl.mm_row]);
    }

    // Site forces from embedding engine (electrostatic/polarizable only).
    if (embedding_)
    {
        const auto& sf = embedding_->embedding_site_forces();
        if (sf.size() != site_user_rows_.size())
            throw std::runtime_error("QmSubsystem: embedding_site_forces size mismatch");
        for (std::size_t s = 0; s < sf.size(); ++s)
        {
            const int i = site_user_rows_[s];
            fx[i] += force_from_qm_(sf[s].fx);
            fy[i] += force_from_qm_(sf[s].fy);
            fz[i] += force_from_qm_(sf[s].fz);
        }
    }

    // Residual over whole frame (third-law witness for self-energy off).
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
    {
        force_residual_[0] += fx[i];
        force_residual_[1] += fy[i];
        force_residual_[2] += fz[i];
    }
}

void QmSubsystem::launch(const LaunchContext& ctx, double& e_qm, bool accumulate)
{
    auto& frame = ctx.frame;
    const bool forces_requested = accumulate && ctx.forces_requested && ctx.runtime.exec.forces_requested;
    if (!built_)
        throw std::runtime_error("QmSubsystem::launch before build()");
    require_finite_inputs(frame);
    resolve_rows_(frame);
    select_sites_(ctx);
    {
        // Restore the input images before applying the coupling-specific imaging policy.
        const cpu::internal::OpenPositions open(frame);
        place_atoms_(frame);
        place_sites_(frame);
    }
    // A reversible probe must not erase the last accepted electronic guess.
    if (reset_history_each_launch_ && !ctx.runtime.exec.initializing_forces && !ctx.runtime.exec.trial_evaluation)
        engine_->reset_history();

    cpu::LaunchContext lctx{ctx.runtime, *qm_frame_,       ctx.stage,
                            ctx.step,    forces_requested, ctx.stress_requested && ctx.runtime.exec.stress_requested};
    // A neutral region can have exactly zero charges. Distinguish this from missing or stale output.
    if (embedding_)
        qm_frame_->block("atoms").mark_unset(kAtom_charge.key);
    engine_->evaluate(lctx);
    e_qm = energy_from_qm_(qm_frame_->meta.get(kEnergy));
    if (accumulate)
        scatter_(frame, forces_requested, e_qm);
}

} // namespace ATV::cpu::multiscale::internal
