// auv_sim_tool: command line entry point. See README.md.
#include "common.h"

#include <csignal>
#include <cstdlib>
#include <cstring>

namespace
{

void PrintHelp()
{
    simtool::Out("auv_sim_tool <command> [options]\n\n"
                 "  dynamics   open-loop run of the vehicle without graphics, writes a CSV log\n"
                 "  capture    paired pictures, segmentation and depth from a list of poses\n"
                 "  bench      rendering and real-time benchmark of a complete scenario\n"
                 "  view       complete scenario in a window, robot switched off\n\n"
                 "Options of each command:\n\n");
    simtool::PrintDynamicsHelp();
    simtool::Out("\n");
    simtool::PrintCaptureHelp();
    simtool::Out("\n");
    simtool::PrintBenchHelp();
    simtool::Out("\n");
    simtool::PrintViewHelp();
}

/// The library calls abort() on critical errors, for example a missing mesh file.
extern "C" void OnAbort(int)
{
    std::fputs("[auv_sim_tool] stopped by the Stonefish library, see the [CRITICAL] message above\n", stderr);
    simtool::ExitNow(3);
}

} // namespace

int main(int argc, char** argv)
{
    simtool::SplitLibraryLog();
    std::signal(SIGABRT, OnAbort);
    const char* command = argc > 1 ? argv[1] : "";
    int code = 0;
    try
    {
        if(std::strcmp(command, "dynamics") == 0)
            code = simtool::RunDynamics(argc, argv);
        else if(std::strcmp(command, "capture") == 0)
            code = simtool::RunCapture(argc, argv);
        else if(std::strcmp(command, "bench") == 0)
            code = simtool::RunBench(argc, argv);
        else if(std::strcmp(command, "view") == 0)
            code = simtool::RunView(argc, argv);
        else
        {
            PrintHelp();
            code = std::strcmp(command, "--help") == 0 || std::strcmp(command, "-h") == 0 || std::strcmp(command, "help") == 0 ? 0 : 2;
        }
    }
    catch(const simtool::ToolError& e)
    {
        simtool::Note("error: %s", e.what());
        code = 2;
    }
    catch(const std::exception& e)
    {
        simtool::Note("unexpected error: %s", e.what());
        code = 3;
    }
    // All files are closed here. The application object of the library is left alive on purpose: its destructors would
    // use OpenGL after the context is gone, or work on a half-built scene after an error.
    simtool::ExitNow(code);
}
