#include <stdexcept>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_third_order(DftbThirdOrder order)
{
    if (order != DftbThirdOrder::full && order != DftbThirdOrder::diagonal)
        throw std::invalid_argument("DFTB3: select full or diagonal third order");
    if (order == DftbThirdOrder::diagonal && sk_set_ != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB3: diagonal third order requires ThreeOb");
    if (order != third_order_)
    {
        third_order_ = order;
        workspace_.reset();
        clear_results_();
    }
}
} // namespace ATV::cpu::semiempirical
