/// @file tests/cpu/record/test_pressure_series_recorder.cpp
/// @brief Independent tensor and strain examples for the CPU recorder.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/record/pressure_series_recorder.h"
#include "mrec_helpers.h"

namespace
{
using namespace ATV;
using cpu::md::PressureSeries;

TEST(PressureSeries, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(PressureSeries("", 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 0, 1, 0), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 1, std::numeric_limits<double>::infinity(), 0), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 1, std::numeric_limits<double>::quiet_NaN(), 0), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 1, 1, -1), std::invalid_argument);
    EXPECT_THROW(PressureSeries("p", 1, 1, 6), std::invalid_argument);
}

TEST(PressureSeries, BuildRejectsMissingAtomsInvalidCellAndUnwritablePath)
{
    cpu::Context runtime;
    cpu::Frame empty;
    empty.box = cpu::Box::cubic(3);
    PressureSeries writer(std::filesystem::temp_directory_path().string(), 1, 1, 0);
    EXPECT_THROW(writer.build({runtime, empty}), std::invalid_argument);
    cpu::Frame frame(1);
    frame.box.set_cell(Mat3::diagonal(-3, 4, 5));
    EXPECT_THROW(writer.build({runtime, frame}), std::invalid_argument);
    auto h = Mat3::diagonal(3, 4, 5);
    h(2, 0) = 0.25;
    frame.box.set_cell(h);
    EXPECT_THROW(writer.build({runtime, frame}), std::invalid_argument);
    frame.box = empty.box;
    EXPECT_THROW(writer.build({runtime, frame}), std::runtime_error);
}

TEST(PressureSeries, SetupOutputConvertsExtensiveSIUnitsAndSuppressesDuplicateSteps)
{
    const auto path = atv_test::fresh_tmp_store("pressure-setup");
    PressureSeries writer(path, 3, 2, 0);
    EXPECT_TRUE(writer.requires_system_stress());
    EXPECT_EQ(writer.frequency(), 3);
    EXPECT_EQ(writer.frequency_phase(), 2);
    cpu::Context runtime;
    runtime.units = units::from_style("si");
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(2e-10);
    // 1 eV = 1.602176634e-19 J exactly. -(12+4) eV / (8 Å³ × 2 eV) = -1.
    constexpr double ev = 1.602176634e-19;
    frame.meta.get(kStress)[0] = 12 * ev;
    frame.meta.get(kStressKinetic)[0] = 4 * ev;
    writer.build({runtime, frame});
    writer.setup_output({runtime, frame, 0, 0});
    writer.setup_output({runtime, frame, 0, 0});
    writer.setup_output({runtime, frame, 0, 1});
    std::ifstream in(path);
    std::string line;
    ASSERT_TRUE(std::getline(in, line));
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_EQ(line, "# units_style=si");
    BigInt step = 0;
    double strain = 0;
    double xx = 0;
    ASSERT_TRUE(in >> step >> strain >> xx);
    EXPECT_EQ(step, 0);
    EXPECT_EQ(strain, 0);
    EXPECT_NEAR(xx, -1, 1e-14);
    EXPECT_EQ(frame.meta.get(kStress)[0], 12 * ev);
    EXPECT_EQ(frame.meta.get(kStressKinetic)[0], 4 * ev);
    std::getline(in, line);
    EXPECT_FALSE(std::getline(in, line));
    writer.destroy({runtime, frame});
    atv_test::remove_store(path);
}

TEST(PressureSeries, LaunchUsesCurrentVolumeAndOriginalEdgesInEveryDirection)
{
    const auto path = atv_test::fresh_tmp_store("pressure-launch");
    cpu::Context runtime;
    cpu::Frame frame(1);
    frame.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    frame.meta.get(kStressKinetic) = {3, 6, 9, 12, 15, 18};
    constexpr double strains[] = {.5, -.25, .25, .375, -.125, .5};
    constexpr BigInt step = (BigInt{1} << 54) + 1;
    for (int direction = 0; direction < 6; ++direction)
    {
        PressureSeries writer(path, 1, 2, direction);
        frame.box.set_cell(Mat3::diagonal(2, 4, 8));
        writer.build({runtime, frame});
        auto h = Mat3::diagonal(3, 3, 10);
        h(0, 1) = 2;
        h(0, 2) = -1;
        h(1, 2) = 3;
        frame.box.set_cell(h);
        writer.launch({runtime, frame, slot_of(ATV::md::Phase::end_of_step), step - 1});
        std::ifstream in(path);
        std::string header;
        ASSERT_TRUE(std::getline(in, header));
        ASSERT_TRUE(std::getline(in, header));
        EXPECT_EQ(header, "# units_style=lj");
        BigInt label = 0;
        double strain = 0;
        ASSERT_TRUE(in >> label >> strain);
        EXPECT_EQ(label, step);
        EXPECT_EQ(strain, strains[direction]);
        // V=90, epsilon=2. The printed shear components are yz, xz, xy.
        for (double expected :
             {-4. / 180, -8. / 180, -12. / 180, -24. / 180, -20. / 180, -16. / 180, 3., 3., 10., 3., -1., 2.})
        {
            double value = 0;
            ASSERT_TRUE(in >> value);
            EXPECT_DOUBLE_EQ(value, expected);
        }
        writer.destroy({runtime, frame});
    }
    atv_test::remove_store(path);
}
} // namespace
