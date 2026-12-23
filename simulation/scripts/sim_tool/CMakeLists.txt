# auv_sim_tool: open-loop dynamics tests, paired image capture and rendering benchmark on Stonefish 1.6.
# No ROS, no controller. See README.md for the commands.
cmake_minimum_required(VERSION 3.21)
project(AuvSimTool CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(auv_sim_tool
    main.cpp
    common.h
    common.cpp
    dynamics.cpp
    capture.cpp
    bench.cpp)
target_compile_options(auv_sim_tool PRIVATE -Wall)

if(WIN32)
    # Windows: MSYS2 UCRT64 g++. The library is built once from simulation/stonefish, README.md has the two commands.
    get_filename_component(STONEFISH_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../../stonefish" ABSOLUTE)
    set(STONEFISH_WIN_DIR "$ENV{STONEFISH_WIN_DIR}" CACHE PATH "Folder with build/libStonefish_test.dll (empty = simulation/stonefish)")
    file(TO_CMAKE_PATH "${STONEFISH_WIN_DIR}" LIBRARY_DIR)
    if(NOT LIBRARY_DIR)
        set(LIBRARY_DIR "${STONEFISH_SOURCES}")
    endif()
    if(NOT EXISTS "${LIBRARY_DIR}/build/libStonefish_test.dll.a")
        message(FATAL_ERROR "The Stonefish library is not in ${LIBRARY_DIR}/build. Build it first (see README.md) "
                            "or pass -DSTONEFISH_WIN_DIR=<folder that contains build/libStonefish_test.dll.a>")
    endif()
    if(EXISTS "${LIBRARY_DIR}/src/Library/include") # a prebuilt package with its own copy of the headers
        set(STONEFISH_SOURCES "${LIBRARY_DIR}/src")
    endif()
    find_package(SDL2 REQUIRED)

    add_library(Stonefish::Stonefish SHARED IMPORTED)
    set_target_properties(Stonefish::Stonefish PROPERTIES
        IMPORTED_LOCATION "${LIBRARY_DIR}/build/libStonefish_test.dll"
        IMPORTED_IMPLIB "${LIBRARY_DIR}/build/libStonefish_test.dll.a"
        INTERFACE_INCLUDE_DIRECTORIES "${STONEFISH_SOURCES}/Library/include;${STONEFISH_SOURCES}/3rdparty;${LIBRARY_DIR}/build"
        INTERFACE_COMPILE_DEFINITIONS "BT_EULER_DEFAULT_ZYX;BT_USE_DOUBLE_PRECISION")

    # Only the SDL2 library, not SDL2main: this program has its own main()
    target_link_libraries(auv_sim_tool PRIVATE Stonefish::Stonefish SDL2::SDL2 opengl32)
    target_compile_options(auv_sim_tool PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/windows/stonefish_win_compat.h")
    target_compile_definitions(auv_sim_tool PRIVATE SDL_MAIN_HANDLED)

    # Copy the needed DLLs next to the program, so that it runs from any shell without changing PATH
    get_filename_component(TOOLCHAIN_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/copy_dlls.cmake" @ONLY CONTENT [=[
if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()
file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${TOOL}"
    RESOLVED_DEPENDENCIES_VAR found
    UNRESOLVED_DEPENDENCIES_VAR missing
    DIRECTORIES "@LIBRARY_DIR@/build" "@TOOLCHAIN_BIN_DIR@"
    PRE_EXCLUDE_REGEXES "^api-ms-.*" "^ext-ms-.*"
    POST_EXCLUDE_REGEXES ".*[/\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\].*")
if(missing)
    message(WARNING "These libraries were not found, the program may not start: ${missing}")
endif()
# The search finds copies from an earlier build first, so take every library from its original folder again
get_filename_component(out_dir "${TOOL}" DIRECTORY)
foreach(dll IN LISTS found)
    get_filename_component(name "${dll}" NAME)
    foreach(source_dir "@LIBRARY_DIR@/build" "@TOOLCHAIN_BIN_DIR@")
        if(EXISTS "${source_dir}/${name}")
            file(COPY_FILE "${source_dir}/${name}" "${out_dir}/${name}" ONLY_IF_DIFFERENT)
            break()
        endif()
    endforeach()
endforeach()
]=])
    add_custom_command(TARGET auv_sim_tool POST_BUILD
        COMMAND ${CMAKE_COMMAND} "-DTOOL=$<TARGET_FILE:auv_sim_tool>" -P "${CMAKE_CURRENT_BINARY_DIR}/copy_dlls.cmake"
        COMMENT "Copying the runtime libraries next to auv_sim_tool")
else()
    # Linux: Stonefish installed by simulation/stonefish (cmake --install) into simulation/stonefish/install
    set(OpenGL_GL_PREFERENCE "GLVND")
    get_filename_component(STONEFISH_DEFAULT_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/../../stonefish/install" ABSOLUTE)
    list(APPEND CMAKE_PREFIX_PATH "${STONEFISH_DEFAULT_PREFIX}")
    find_package(OpenGL REQUIRED)
    find_package(SDL2 REQUIRED)
    find_package(Threads REQUIRED)
    find_package(Stonefish REQUIRED)

    if(TARGET SDL2::SDL2)
        target_link_libraries(auv_sim_tool PRIVATE SDL2::SDL2)
    else()
        target_link_libraries(auv_sim_tool PRIVATE ${SDL2_LIBRARIES})
        target_include_directories(auv_sim_tool PRIVATE ${SDL2_INCLUDE_DIRS})
    endif()
    target_link_libraries(auv_sim_tool PRIVATE Stonefish::Stonefish OpenGL::GL Threads::Threads)
    # The library headers rely on <algorithm> being included by something else
    target_compile_options(auv_sim_tool PRIVATE "SHELL:-include algorithm")
endif()

# Optional: zlib compresses the PNG files several times faster than the compressor inside stb_image_write
find_package(ZLIB)
if(ZLIB_FOUND)
    target_link_libraries(auv_sim_tool PRIVATE ZLIB::ZLIB)
    target_compile_definitions(auv_sim_tool PRIVATE SIM_TOOL_HAVE_ZLIB=1)
endif()
