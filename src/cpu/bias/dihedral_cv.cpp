/// @file src/cpu/bias/dihedral_cv.cpp
#include "atomiverse/cpu/bias/dihedral_cv.h"

#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

DihedralCV::DihedralCV(TagInt tag_i, TagInt tag_j, TagInt tag_k, TagInt tag_l)
    : tags_{tag_i, tag_j, tag_k, tag_l} {
    if (tag_i == tag_j || tag_i == tag_k || tag_i == tag_l || tag_j == tag_k
        || tag_j == tag_l || tag_k == tag_l)
        throw std::invalid_argument("DihedralCV: tags must be distinct");
}

void DihedralCV::build(const cpu::Frame& frame) {
    revision_ = 0;
    internal::resolve(frame, tags_, rows_, revision_);
}

double DihedralCV::evaluate(const cpu::Frame& frame, double* grad) const {
    return internal::compact(frame, tags_, rows_, revision_, grad != nullptr)
        .scatter(frame.nlocal(), grad);
}

} // namespace bias
} // namespace cpu
} // namespace ATV
