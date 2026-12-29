#pragma once
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>

namespace atv_test
{
template <class Driver, class Method>
void check_gasteiger_reorder()
{
    using namespace ATV;
    using Gas = cpu::semiempirical::GasteigerCharges;
    constexpr TagInt tags[] = {41, 7, 83, 19, 23, 11};
    const char* labels[] = {"c3", "o3", "h", "h", "h", "f"};
    auto populate = [&](cpu::Frame& f, std::array<int, 6> order, bool swap) {
        f.clear_tag_index();
        for (int i = 0; i < 6; ++i)
        {
            const int atom = order[i];
            f.span(kAtom_tag)[i] = tags[atom];
            f.span(kAtom_type)[i] = Gas::type_id(labels[atom]);
            f.span(kAtom_x)[i] = atom + 0.25;
            if (f.has_bonded())
                f.span(kAtom_num_bond)[i] = 0;
        }
        f.rebuild_tag_index(0, 6);
        for (int j : {1, 2, 3, swap ? 5 : 4})
            f.add_bond(tags[0], tags[j], 0);
        f.add_bond(tags[1], tags[swap ? 4 : 5], 0);
    };
    cpu::Frame frame(6);
    cpu::Frame reference(6);
    populate(frame, {0, 1, 2, 3, 4, 5}, false);
    Driver driver;
    driver.set_evaluator(Method{});
    driver.build();
    driver.run(frame);
    const double initial = frame.span(kAtom_charge)[5];
    constexpr std::array<int, 6> order{4, 0, 5, 2, 1, 3};
    populate(frame, order, true);
    driver.run(frame);
    populate(reference, {0, 1, 2, 3, 4, 5}, true);
    cpu::Evaluate host;
    host.set_evaluator(Gas{});
    host.build();
    host.run(reference);
    EXPECT_NE(initial, reference.span(kAtom_charge)[5]);
    for (int i = 0; i < 6; ++i)
    {
        const int atom = order[i];
        EXPECT_EQ(frame.span(kAtom_tag)[i], tags[atom]);
        EXPECT_EQ(frame.span(kAtom_type)[i], reference.span(kAtom_type)[atom]);
        EXPECT_EQ(frame.span(kAtom_x)[i], atom + 0.25);
        const double expected = reference.span(kAtom_charge)[atom];
        EXPECT_NEAR(frame.span(kAtom_charge)[i], expected, 1e-9 * std::abs(expected));
    }
}
} // namespace atv_test
