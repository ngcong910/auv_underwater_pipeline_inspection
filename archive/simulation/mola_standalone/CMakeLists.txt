cmake_minimum_required(VERSION 3.16)
project(MolaPipelineStandalone CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MOLA_SOURCES
    main.cpp
    vision_autonomy.h
    dataset_collector.h
    environment_fx.h
    fish_school.h
    v2_collector.h
    onnx_detector.h
    ekf_navigation.h
    multi_pipe_autonomy.h)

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

    add_executable(mola_pipeline_sim ${MOLA_SOURCES})
    target_link_libraries(mola_pipeline_sim PRIVATE Stonefish::Stonefish ${SDL2_LIBRARIES} opengl32)
    target_include_directories(mola_pipeline_sim PRIVATE ${SDL2_INCLUDE_DIRS})

    find_library(ONNXRUNTIME_LIB NAMES onnxruntime libonnxruntime.dll.a PATHS "C:/msys64/ucrt64/lib")
    if(ONNXRUNTIME_LIB)
        target_compile_definitions(mola_pipeline_sim PRIVATE MOLA_USE_ONNX=1)
        target_include_directories(mola_pipeline_sim PRIVATE "C:/msys64/ucrt64/include" "C:/msys64/ucrt64/include/onnxruntime")
        target_link_libraries(mola_pipeline_sim PRIVATE ${ONNXRUNTIME_LIB})
    else()
        target_compile_definitions(mola_pipeline_sim PRIVATE MOLA_DISABLE_ONNX=1)
    endif()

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
    list(APPEND CMAKE_PREFIX_PATH "${SIM_ROOT}/../../simulation/stonefish/install")
    find_package(Stonefish REQUIRED)

    add_executable(mola_pipeline_sim ${MOLA_SOURCES})
    target_link_libraries(mola_pipeline_sim PRIVATE
        Stonefish::Stonefish
        ${SDL2_LIBRARIES}
        OpenGL::GL
        Threads::Threads)
    target_include_directories(mola_pipeline_sim PRIVATE
        ${SDL2_INCLUDE_DIRS}
        "${SIM_ROOT}/install/include/Stonefish"
        "${SIM_ROOT}/3rdparty")

    # Optional ONNX Runtime on Linux (set ONNXRUNTIME_ROOT or install system libonnxruntime-dev)
    find_path(ONNXRUNTIME_INC NAMES onnxruntime_cxx_api.h onnxruntime/onnxruntime_cxx_api.h
        HINTS "$ENV{ONNXRUNTIME_ROOT}/include" /usr/local/include /usr/include)
    find_library(ONNXRUNTIME_LIB NAMES onnxruntime
        HINTS "$ENV{ONNXRUNTIME_ROOT}/lib" /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
    if(ONNXRUNTIME_INC AND ONNXRUNTIME_LIB)
        message(STATUS "MOLA: Found ONNX Runtime on Linux (${ONNXRUNTIME_LIB}) -> AI ONNX enabled")
        target_compile_definitions(mola_pipeline_sim PRIVATE MOLA_USE_ONNX=1)
        target_include_directories(mola_pipeline_sim PRIVATE "${ONNXRUNTIME_INC}")
        target_link_libraries(mola_pipeline_sim PRIVATE "${ONNXRUNTIME_LIB}")
    else()
        message(STATUS "MOLA: ONNX Runtime C++ SDK not found -> building with Classic CV fallback (set ONNXRUNTIME_ROOT to enable AI)")
    endif()

    target_compile_options(mola_pipeline_sim PRIVATE -O2)
    set_target_properties(mola_pipeline_sim PROPERTIES
        BUILD_RPATH "\$ORIGIN/../lib;${SIM_ROOT}/install/lib"
        INSTALL_RPATH "\$ORIGIN/../lib")
endif()
