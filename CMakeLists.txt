cmake_minimum_required(VERSION 3.20)
project(DalaFlash LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

    add_executable(dalaflash
        ${CMAKE_SOURCE_DIR}/src/main.cpp
        ${CMAKE_SOURCE_DIR}/src/phsp_reader.cpp
        ${CMAKE_SOURCE_DIR}/src/metal_transport.mm
    )
    target_include_directories(dalaflash PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_definitions(dalaflash PRIVATE
        FLASHMC_BACKEND_METAL=1
        FLASHMC_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    target_compile_options(dalaflash PRIVATE -O3)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/metal_transport.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_link_libraries(dalaflash PRIVATE
        "-framework Metal"
        "-framework Foundation"
    )
    add_custom_command(TARGET dalaflash POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_SOURCE_DIR}/src/metal_kernels.metal
            $<TARGET_FILE_DIR:dalaflash>/metal_kernels.metal
    )
    add_custom_target(dalaflash_bin DEPENDS dalaflash)
else()
    set(DALAFLASH_GPU_ARCH "gfx1201" CACHE STRING "AMD HIP GPU target architecture (e.g. gfx1201, gfx1100, gfx1030)")
    set(DALAFLASH_HIPRT_RTIP "31" CACHE STRING "AMD HIPRT RTIP version (31=RDNA4 gfx120x, 20=RDNA3, 11=RDNA2)")
    set(DALAFLASH_HIPRT_DIR "${CMAKE_SOURCE_DIR}/third_party/HIPRT" CACHE PATH "Optional path to AMD HIPRT checkout for hardware ray-traced STL beamlines")
    set(DALAFLASH_HIPRT_LIB_DIR "${DALAFLASH_HIPRT_DIR}/dist/bin/Release" CACHE PATH "Path to libhiprt shared library")
    option(DALAFLASH_ENABLE_HIPRT "Enable AMD HIPRT hardware ray-traced STL beamlines when available" ON)

    find_program(HIPCC_EXECUTABLE hipcc REQUIRED)

    set(_hiprt_flags "")
    set(_hiprt_libs "")
    set(_hiprt_label "CT/Phantom + Magnetic Optics")

    if(DALAFLASH_ENABLE_HIPRT AND EXISTS "${DALAFLASH_HIPRT_DIR}/hiprt/hiprt.h")
        file(GLOB _hiprt_so_list "${DALAFLASH_HIPRT_LIB_DIR}/libhiprt*.so")
        if(_hiprt_so_list)
            list(GET _hiprt_so_list 0 _hiprt_so_path)
            get_filename_component(_hiprt_so_name "${_hiprt_so_path}" NAME)
            string(REGEX REPLACE "^lib(.*)\\.so$" "\\1" _hiprt_link_name "${_hiprt_so_name}")
            set(_hiprt_flags
                -DDALAFLASH_USE_HIPRT=1
                -DHIPRT_RTIP=${DALAFLASH_HIPRT_RTIP}
                -I${DALAFLASH_HIPRT_DIR}
            )
            set(_hiprt_libs
                -L${DALAFLASH_HIPRT_LIB_DIR}
                -Wl,-rpath,${DALAFLASH_HIPRT_LIB_DIR}
                -l${_hiprt_link_name}
            )
            set(_hiprt_label "HIP + HIPRT RTIP=${DALAFLASH_HIPRT_RTIP}")
            message(STATUS "DalaFlash: AMD HIPRT found (${_hiprt_so_path}) — hardware ray-traced STL beamlines ENABLED")
        else()
            message(STATUS "DalaFlash: HIPRT header found but no libhiprt*.so in ${DALAFLASH_HIPRT_LIB_DIR} — building without STL beamline ray tracing")
        endif()
    else()
        message(STATUS "DalaFlash: Building AMD HIP engine (set -DDALAFLASH_HIPRT_DIR=... to enable hardware ray-traced STL beamlines)")
    endif()

    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/dalaflash
        COMMAND ${HIPCC_EXECUTABLE} -O3 -std=c++17 --offload-arch=${DALAFLASH_GPU_ARCH}
                ${_hiprt_flags}
                -I${CMAKE_SOURCE_DIR}/include
                ${CMAKE_SOURCE_DIR}/src/main.cpp
                ${CMAKE_SOURCE_DIR}/src/phsp_reader.cpp
                ${CMAKE_SOURCE_DIR}/src/gpu_transport.hip
                ${_hiprt_libs}
                -o ${CMAKE_BINARY_DIR}/dalaflash
        DEPENDS
            ${CMAKE_SOURCE_DIR}/include/flashmc_types.hpp
            ${CMAKE_SOURCE_DIR}/include/flashmc_engine.hpp
            ${CMAKE_SOURCE_DIR}/src/main.cpp
            ${CMAKE_SOURCE_DIR}/src/phsp_reader.cpp
            ${CMAKE_SOURCE_DIR}/src/gpu_transport.hip
        COMMENT "Building DalaFlash GPU Monte Carlo engine (${DALAFLASH_GPU_ARCH}, ${_hiprt_label})"
    )

    add_custom_target(dalaflash_bin ALL DEPENDS ${CMAKE_BINARY_DIR}/dalaflash)
endif()
