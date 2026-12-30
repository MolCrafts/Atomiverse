# Compiler warnings and sanitizers of the targets written here. Include it after the dependencies: options of a directory
# reach the targets that are added later, and the headers of a dependency are SYSTEM.

option(
    ATV_WARNINGS_AS_ERRORS
    "Fail on a compiler warning (CI does; a user's newer compiler must not)"
    OFF
)
set(ATV_SANITIZE "" CACHE STRING "Sanitizers of the C++ code, e.g. address,undefined")

if(NOT MSVC)
    # missing-field-initializers: a value type gives every member a default, and a caller names only what differs.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wshadow;-Wno-missing-field-initializers>"
    )
    # GCC takes the shape copy inside a one-dimensional xtensor assignment for an overrun; which file reports it depends
    # on inlining. ATV_SANITIZE=address finds real ones.
    add_compile_options(
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-array-bounds;-Wno-stringop-overflow>"
    )
    # Clang warns when its optimizer leaves an omp simd loop scalar, which depends on its version and the target.
    add_compile_options("$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-Wno-pass-failed>")
    if(ATV_WARNINGS_AS_ERRORS)
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
    endif()
endif()

# A host function, std::max too, called from a function for both sides compiles with a warning and returns garbage on the
# device.
add_compile_options("$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--Werror=cross-execution-space-call>")

if(ATV_SANITIZE)
    # pointer-overflow: xtensor forms end iterators of empty arrays from a null pointer.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${ATV_SANITIZE};-fno-sanitize=pointer-overflow;-fno-sanitize-recover=all;-fno-omit-frame-pointer;-g1>"
    )
    # The instrumented code makes GCC warn about sound code of the standard library, and its manual advises against
    # -Werror here. The build without sanitizers fails on the warnings of the same sources.
    add_compile_options("$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-error>")
    add_link_options("-fsanitize=${ATV_SANITIZE}")
endif()
