#pragma once

#include <gtest/gtest.h>
#include <stdexcept>

namespace atv_test
{
template <class Solver, class MissingTypeError = std::invalid_argument, class Context>
void check_electrode_types(const Context& ctx)
{
    for (bool first_charge : {false, true})
    {
        for (bool second_charge : {false, true})
        {
            for (int type : {1, 3})
            {
                Solver bo(1.0);
                if (first_charge)
                {
                    bo.add_electrode_charge(1, 0.5);
                }
                else
                {
                    bo.add_electrode(1, 0.5);
                }
                if (second_charge)
                {
                    bo.add_electrode_charge(type, 0.2);
                }
                else
                {
                    bo.add_electrode(type, 0.2);
                }
                if (type == 1)
                {
                    EXPECT_THROW(bo.build(ctx), std::invalid_argument);
                }
                else
                {
                    EXPECT_THROW(bo.build(ctx), MissingTypeError);
                }
            }
        }
    }
}
} // namespace atv_test
