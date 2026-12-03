cmake_minimum_required(VERSION 3.16)
project(MolaPipelineStandalone CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
    # Windows Native (MSYS2 UCRT64 + Stonefish built in E:/stonefish_win)
    set(STONEFISH_WIN_DIR "E:/stonefish_win" CACHE PATH "Stonefish Windows build root")
    find_package(SDL2 REQUIRED)

    add_library(Stonefish::Stonefish SHARED IMPORTED)
    set_target_properties(Stonefish::Stonefish PROPERTIES
        IMPORTED_LOCATION "${STONEFISH_WIN_DIR}/build/libStonefish_test.dll"
        IMPORTED_IMPLIB "${STONEFISH_WIN_DIR}/build/libStonefish_test.dll.a"
        INTERFACE_INCLUDE_DIRECTORIES "${STONEFISH_WIN_DIR}/src/Library/include;${STONEFISH_WIN_DIR}/src/3rdparty;${STONEFISH_WIN_DIR}/build"
        INTERFACE_COMPILE_DEFINITIONS "BT_EULER_DEFAULT_ZYX;BT_USE_DOUBLE_PRECISION")

    add_executable(mola_pipeline_sim main.cpp vision_autonomy.h dataset_collector.h)
    target_link_libraries(mola_pipeline_sim PRIVATE Stonefish::Stonefish ${SDL2_LIBRARIES} opengl32)
    target_include_directories(mola_pipeline_sim PRIVATE ${SDL2_INCLUDE_DIRS})
    target_compile_options(mola_pipeline_sim PRIVATE
        -include "${STONEFISH_WIN_DIR}/compat/stonefish_win_compat.h" -DSDL_MAIN_HANDLED
        "-DDATAPATH_VAR_NAME=\"STONEFISH_DATA\"" "-DCEGUI_SAMPLE_DATAPATH=\"./\"")
    target_link_options(mola_pipeline_sim PRIVATE "${STONEFISH_WIN_DIR}/compat/sdl_main_shim.o")
else()
    # Linux / Unix Native (links against Stonefish 1.6 installed in simulation/install or /usr/local)
    set(OpenGL_GL_PREFERENCE "GLVND")
    find_package(OpenGL REQUIRED)
    find_package(SDL2 REQUIRED)
    find_package(Threads REQUIRED)

    # Prefer local repo simulation/install if CMAKE_PREFIX_PATH not provided
    get_filename_component(SIM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    list(APPEND CMAKE_PREFIX_PATH "${SIM_ROOT}/install")
    find_package(Stonefish REQUIRED)

    add_executable(mola_pipeline_sim main.cpp vision_autonomy.h dataset_collector.h)
    target_link_libraries(mola_pipeline_sim PRIVATE
        Stonefish::Stonefish
        ${SDL2_LIBRARIES}
        OpenGL::GL
        Threads::Threads)
    target_include_directories(mola_pipeline_sim PRIVATE
        ${SDL2_INCLUDE_DIRS}
        "${SIM_ROOT}/install/include/Stonefish"
        "${SIM_ROOT}/3rdparty")
    target_compile_options(mola_pipeline_sim PRIVATE -O2)
    set_target_properties(mola_pipeline_sim PROPERTIES
        BUILD_RPATH "${SIM_ROOT}/install/lib"
        INSTALL_RPATH "${SIM_ROOT}/install/lib")
endif()
