#include "atomiverse/cpu/bias/rmsd_cv.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../../core/bias/internal/rmsd_fit.h"

namespace ATV::cpu::bias {

RmsdCV::RmsdCV(const Frame& reference) {
    const int n = reference.nlocal();
    if (!n)
        throw std::invalid_argument(
            "RmsdCV: provide a nonempty reference Frame");
    const auto tags = reference.span(kAtom_tag);
    const auto x = reference.span(kAtom_x), y = reference.span(kAtom_y),
               z = reference.span(kAtom_z);
    reference_.resize(n);
    selection_.reserve(n);
    // Sum offsets so a large common translation does not dominate the centroid.
    const double origin[] = {x[0], y[0], z[0]};
    double center[3]{};
    for (int i = 0; i < n; ++i) {
        if (!selection_.emplace(tags[i], i).second)
            throw std::invalid_argument(
                "RmsdCV: provide unique reference tags");
        reference_[i] = {x[i] - origin[0], y[i] - origin[1], z[i] - origin[2]};
        for (int j = 0; j < 3; ++j)
            center[j] += reference_[i][j];
    }
    for (double& v : center)
        v /= n;
    for (auto& r : reference_)
        for (int j = 0; j < 3; ++j) {
            r[j] -= center[j];
            reference_norm2_ += r[j] * r[j];
        }
    if (!std::isfinite(reference_norm2_))
        throw std::invalid_argument(
            "RmsdCV: provide finite reference positions");
}

void RmsdCV::build(const Frame& frame) {
    rows_.resize(reference_.size());
    resolved_tags_.reserve(frame.nlocal());
    resolve(frame);
}

void RmsdCV::resolve(const Frame& frame) const {
    revision_ = 0;
    resolve_tags({frame.span(kAtom_tag).data(),
                  static_cast<std::size_t>(frame.nlocal())});
    revision_ = frame.row_revision();
}

void RmsdCV::resolve_tags(std::span<const TagInt> tags) const {
    // A fresh Frame can have the same row order. Compare every owned tag
    // so a new duplicate outside the selection cannot go unnoticed.
    if (std::equal(tags.begin(), tags.end(), resolved_tags_.begin(),
                   resolved_tags_.end())
        && !tags.empty())
        return;
    resolved_tags_.clear();
    std::fill(rows_.begin(), rows_.end(), -1);
    const int n = static_cast<int>(tags.size());
    for (int i = 0; i < n; ++i) {
        auto it = selection_.find(tags[i]);
        if (it == selection_.end())
            continue;
        int& row = rows_[it->second];
        if (row != -1)
            throw std::invalid_argument(
                "RmsdCV: selected tag occurs twice in current Frame");
        row = i;
    }
    if (std::find(rows_.begin(), rows_.end(), -1) != rows_.end())
        throw std::invalid_argument(
            "RmsdCV: all reference tags must be locally owned");
    // Only build may grow storage.
    if (tags.size() <= resolved_tags_.capacity())
        resolved_tags_.assign(tags.begin(), tags.end());
}

double RmsdCV::evaluate(const Frame& frame, double* grad) const {
    const double rmsd = residuals(frame, grad);
    const double n = rows_.size();
    if (grad) {
        const double factor = rmsd == 0 ? 0 : 1 / (n * rmsd);
        for (int i : rows_)
            for (int j = 0; j < 3; ++j)
                grad[3 * i + j] *= factor;
    }
    return rmsd;
}

double RmsdCV::residuals(const Frame& frame, double* grad) const {
    if (rows_.empty())
        throw std::logic_error("RmsdCV: call build before evaluate");
    if (revision_ != frame.row_revision())
        resolve(frame);
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    const double n = rows_.size();
    const int first = rows_.front();
    const double origin[] = {x[first], y[first], z[first]};
    double center[3]{};
    for (int i : rows_) {
        center[0] += x[i] - origin[0];
        center[1] += y[i] - origin[1];
        center[2] += z[i] - origin[2];
    }
    for (double& v : center)
        v /= n;
    double c[3][3]{};
    if (reference_norm2_ > 0) {
        for (std::size_t a = 0; a < rows_.size(); ++a) {
            const int i = rows_[a];
            const auto& r = reference_[a];
            for (int j = 0; j < 3; ++j) {
                c[0][j] += (x[i] - origin[0] - center[0]) * r[j];
                c[1][j] += (y[i] - origin[1] - center[1]) * r[j];
                c[2][j] += (z[i] - origin[2] - center[2]) * r[j];
            }
        }
    }
    double rotation[3][3];
    if (!ATV::bias::internal::rmsd_fit(c, rotation))
        throw std::runtime_error(
            "RmsdCV: nonfinite covariance or unconverged rotation");
    // Every selected row is overwritten below. Only a subset leaves gaps.
    if (grad && rows_.size() < static_cast<std::size_t>(frame.nlocal()))
        std::fill_n(grad, 3 * frame.nlocal(), 0.0);
    // Direct residual avoids cancellation near rigid fits. Save it in the
    // output buffer until its normalization is known.
    // Independent Cartesian sums avoid a serial dependency across axes.
    double squared[3]{};
    for (std::size_t a = 0; a < rows_.size(); ++a) {
        const int i = rows_[a];
        const double p[] = {x[i] - origin[0], y[i] - origin[1],
                            z[i] - origin[2]};
        const auto& r = reference_[a];
        for (int j = 0; j < 3; ++j) {
            const auto& q = rotation[j];
            const double d =
                p[j] - center[j] - (q[0] * r[0] + q[1] * r[1] + q[2] * r[2]);
            squared[j] += d * d;
            if (grad)
                grad[3 * i + j] = d;
        }
    }
    const double sum = squared[0] + squared[1] + squared[2];
    if (!std::isfinite(sum))
        throw std::runtime_error("RmsdCV: nonfinite residual");
    return ATV::bias::internal::rmsd_from_mean_square(sum / n);
}

} // namespace ATV::cpu::bias
