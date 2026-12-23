// Included in front of every file when Stonefish or auv_sim_tool is compiled on Windows (MinGW-w64).
// Stonefish is written for Linux. This header loads <windows.h> once and removes the macros that collide with names of
// the library, so its sources stay unchanged.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#undef near
#undef far
#undef SendMessage
#undef ERROR
#undef DELETE
#undef IN
#undef OUT
#undef OPTIONAL
#include <algorithm>

// The library uses these two names in its Windows branch without defining them (utils/SystemUtil.hpp).
#ifndef DATAPATH_VAR_NAME
#define DATAPATH_VAR_NAME "STONEFISH_DATA"
#endif
#ifndef CEGUI_SAMPLE_DATAPATH
#define CEGUI_SAMPLE_DATAPATH "./"
#endif
