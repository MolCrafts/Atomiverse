# tests/cpu/xc/oracle/CMakeLists.txt
#
# libxc comparison of the XC functionals. Added from tests/CMakeLists.txt
# only when -DATV_BUILD_XC_ORACLE=ON; the root CMakeLists.txt has then found
# libxc (find_package(Libxc 6 CONFIG)) or stopped with FATAL_ERROR, so
# `Libxc::xc` exists here.
#
# test_xc_functional.cpp tests cpu/xc/xc_functional.h and test_xc_internal.cpp
# tests cpu/xc/xc_internal.h, each against libxc at the same density points.

# Every call into libxc lives in this library.
add_library(xc_libxc_oracle STATIC xc_libxc_oracle.cpp)
target_include_directories(
    xc_libxc_oracle
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(xc_libxc_oracle PUBLIC Libxc::xc PRIVATE atomiverse)
set_target_properties(xc_libxc_oracle PROPERTIES CXX_STANDARD 20)

foreach(stem xc_functional xc_internal)
    add_executable(test_cpu_xc_oracle_${stem} test_${stem}.cpp)
    target_link_libraries(
        test_cpu_xc_oracle_${stem}
        PRIVATE atomiverse xc_libxc_oracle GTest::gtest_main
    )
    target_include_directories(
        test_cpu_xc_oracle_${stem}
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../..
    )
    set_target_properties(test_cpu_xc_oracle_${stem} PROPERTIES CXX_STANDARD 20)
    gtest_discover_tests(
        test_cpu_xc_oracle_${stem}
        ${ATV_CPU_TEST_PREFIX}
        DISCOVERY_MODE PRE_TEST
        PROPERTIES
            TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
            LABELS "unit\;xc_oracle"
            ${ATV_TEST_THREAD_PROPERTIES}
    )
endforeach()
