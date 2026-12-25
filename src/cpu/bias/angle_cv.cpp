/// @file src/cpu/bias/angle_cv.cpp
#include "atomiverse/cpu/bias/angle_cv.h"

#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

AngleCV::AngleCV(TagInt tag_i, TagInt tag_j, TagInt tag_k)
    : tags_{tag_i, tag_j, tag_k} {
    if (tag_i == tag_j || tag_j == tag_k || tag_i == tag_k)
        throw std::invalid_argument("AngleCV: tags must be distinct");
}

void AngleCV::build(const cpu::Frame& frame) {
    revision_ = 0;
    internal::resolve(frame, tags_, rows_, revision_);
}

double AngleCV::evaluate(const cpu::Frame& frame, double* grad) const {
    return internal::compact(frame, tags_, rows_, revision_, grad != nullptr)
        .scatter(frame.nlocal(), grad);
}

} // namespace bias
} // namespace cpu
} // namespace ATV
