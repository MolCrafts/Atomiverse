/// @file src/cpu/bias/distance_cv.cpp
#include "atomiverse/cpu/bias/distance_cv.h"

#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

DistanceCV::DistanceCV(TagInt tag_i, TagInt tag_j) : tags_{tag_i, tag_j} {
    if (tag_i == tag_j)
        throw std::invalid_argument("DistanceCV: tags must differ");
}

void DistanceCV::build(const cpu::Frame& frame) {
    revision_ = 0;
    internal::resolve(frame, tags_, rows_, revision_);
}

double DistanceCV::evaluate(const cpu::Frame& frame, double* grad) const {
    return internal::compact(frame, tags_, rows_, revision_, grad != nullptr)
        .scatter(frame.nlocal(), grad);
}

} // namespace bias
} // namespace cpu
} // namespace ATV
