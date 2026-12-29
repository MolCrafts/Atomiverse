/// @file cpu/montecarlo/transaction.cpp
/// @brief cpu::mc::Transaction implementation — Frame-patch record/rollback
///        over the cross-Frame row copy.

#include "atomiverse/cpu/montecarlo/transaction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::mc
{

void Transaction::reserve_rows(const cpu::Frame& source, int rows)
{
    prepare_patch_(source, rows);
    touched_.reserve(rows);
}

void Transaction::set_log_proposal_ratio(double ratio)
{
    if (std::isnan(ratio) || ratio == std::numeric_limits<double>::infinity())
        throw std::invalid_argument("mc::Transaction: log_proposal_ratio must be finite or negative infinity");
    log_proposal_ratio_ = ratio;
}

void Transaction::set_exchange_mass(double mass)
{
    if (!(mass > 0.0) || !std::isfinite(mass))
        throw std::invalid_argument("mc::Transaction: exchange_mass must be finite and > 0");
    exchange_mass_ = mass;
}

void Transaction::begin(Verb v, const cpu::Frame& f, int displacement_rows)
{
    clear();
    verb_ = v;
    nlocal_before_ = f.nlocal();
    source_frame_ = &f;

    // A volume move records every owned row. Reserve here, once, before its
    // particle loop. A displacement announces its rows and a deletion two (the
    // victim and the compaction survivor's end row); Insert and None carry no
    // pre-mutation row.
    if (v == Verb::Box)
    {
        prepare_patch_(f, f.nlocal());
    }
    else if (v == Verb::Displace)
    {
        prepare_patch_(f, displacement_rows);
    }
    else if (v == Verb::Delete)
    {
        prepare_patch_(f, 2);
    }
}

void Transaction::record_touch(const cpu::Frame& f, int row)
{
    const int k = static_cast<int>(touched_.size());
    if (source_frame_ != &f)
        throw std::logic_error("mc::Transaction::record_touch: source Frame differs from begin()");
    prepare_patch_(f, k + 1);
    patch_.copy_row_from(f, k, row);
    touched_.push_back(static_cast<LocalInt>(row));
    patch_.set_nlocal(k + 1);
}

void Transaction::record_box(const cpu::Frame& f)
{
    if (box_recorded_)
        return;
    patch_.box = f.box;
    box_recorded_ = true;
}

void Transaction::rollback(cpu::Frame& f)
{
    if (nlocal_before_ < 0)
    {
        throw std::logic_error("mc::Transaction::rollback: no proposal recorded (begin() never "
                               "ran)");
    }
    // Population first (an Insert's appended rows fall off the end), then the
    // touched rows (a Delete's victim and the compaction survivor's end row
    // both come back from the patch — rows past `nlocal` are ghost slots that
    // the trial's borders rewrote, so nothing beyond `nlocal` survives a
    // trial by itself).
    f.set_nlocal(nlocal_before_);
    // Undo in reverse order so a row recorded twice recovers its first value.
    for (std::size_t k = touched_.size(); k > 0; --k)
        f.copy_row_from(patch_, touched_[k - 1], static_cast<int>(k - 1));
    if (box_recorded_)
        f.box = patch_.box;
}

double Transaction::require_log_proposal_ratio() const
{
    if (!log_proposal_ratio_ || std::isnan(*log_proposal_ratio_) ||
        *log_proposal_ratio_ == std::numeric_limits<double>::infinity())
    {
        throw std::invalid_argument("MC proposal must declare a valid log proposal ratio (zero for the "
                                    "reference move)");
    }
    return *log_proposal_ratio_;
}

void Transaction::clear()
{
    verb_ = Verb::None;
    log_proposal_ratio_.reset();
    exchange_mass_.reset();
    connectivity_changed_ = false;
    touched_.clear();
    patch_.set_nlocal(0);
    nlocal_before_ = -1;
    box_recorded_ = false;
}

void Transaction::prepare_patch_(const cpu::Frame& source, int required_rows)
{
    if (required_rows < 0)
        throw std::invalid_argument("mc::Transaction: required patch rows must be non-negative");

    const cpu::Block& atoms = source.block("atoms");
    if (cloned_from_ != &atoms || cloned_generation_ != atoms.generation())
    {
        patch_ = source.clone_structure(std::max(1, required_rows));
        cloned_from_ = &atoms;
        cloned_generation_ = atoms.generation();
    }
    else if (patch_.capacity() < required_rows)
    {
        patch_.grow(required_rows);
    }
}

} // namespace ATV::cpu::mc
