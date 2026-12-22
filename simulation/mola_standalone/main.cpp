// MOLA AUV Deep-Sea Pipeline Inspection Simulator (Native Windows Stonefish 1.6, no ROS).
// Supports:
//   - Full 6-DOF keyboard teleop (W/S/A/D/Q/E/R/F, depth hold, roll/pitch stabilizer, spotlights + tilt)
//   - Live onboard ColorCamera + FLS Sonar PiP overlays
//   - Autonomous Pipeline Inspection Mode (M or --auto):
//       State machine: MANUAL / DIVE / SEARCH / TRACK_CAM / TRACK_FLS / TRACK_MAP / LOST / END_OF_PIPE
//   - Real-time Computer Vision Defect Detector (crack / corrosion / wear) with 3D NED projection,
//     multi-frame merging, annotated debug PNGs, and CSV/JSON inspection report export
//   - Interactive environment presets (Jerlov turbidity 1/2/3, sun elevation 4) & zero-interruption GPU snapshots
#include <core/GraphicalSimulationApp.h>
#include <core/SimulationManager.h>
#include <core/ScenarioParser.h>
#include <core/Robot.h>
#include <entities/forcefields/Ocean.h>
#include <entities/forcefields/Atmosphere.h>
#include <actuators/Thruster.h>
#include <actuators/Light.h>
#include <actuators/Servo.h>
#include <sensors/scalar/DVL.h>
#include <sensors/scalar/IMU.h>
#include <sensors/scalar/Pressure.h>
#include <sensors/vision/ColorCamera.h>
#include <sensors/vision/SegmentationCamera.h>
#include <sensors/vision/DepthCamera.h>
#include <sensors/vision/FLS.h>
#include <entities/SolidEntity.h>
#include <graphics/IMGUI.h>
#include <graphics/OpenGLTrackball.h>
#include <utils/SystemUtil.hpp>
#include <tinyxml2.h>
#include <SDL2/SDL.h>
#include <glad.h>
#include "vision_autonomy.h"
#include "dataset_collector.h"
#include "environment_fx.h"
#include "fish_school.h"
#include "v2_collector.h"
#include "onnx_detector.h"
#include "ekf_navigation.h"
#include "multi_pipe_autonomy.h"
#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#endif
#include <stb_image.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace sf;
using tinyxml2::XMLElement;
using tinyxml2::XMLNode;

// ---------------------------------------------------------------- shared command & runtime config
struct Command
{
    std::atomic<float> surge{0}, sway{0}, heave{0}, yaw{0};
    std::atomic<float> throttle{0.80f};
    std::atomic<float> lightTilt{0.0f};
    std::atomic<bool> depthHold{true}, stabilize{true}, stop{false};
    std::atomic<bool> freeCam{false};
    std::atomic<bool> lightsOn{true}, lightsChanged{true};
    std::atomic<bool> tiltChanged{true};
    std::atomic<bool> showPip{true}, pipChanged{true};
    std::atomic<bool> showSegPip{false};
    std::atomic<bool> autoMode{false};
    std::atomic<float> reqJerlov{-1.0f};
    std::atomic<float> reqSunElev{-999.0f};
    std::atomic<bool> manualSnapReq{false};
    std::atomic<int> reqPreset{0};
    std::atomic<int> reqLightLevel{-1};
    std::atomic<bool> cycleLightReq{false};
    std::atomic<bool> cycleDetReq{false};
};
static Command g_cmd;

struct Waypoint
{
    double s = 0, x = 0, y = 0, z = 0, yaw = 0;
    std::string tag;
};

struct RunOptions
{
    std::string pkgDir;
    std::string scenario;
    std::string quality = "high";
    std::string waypointsCsv;
    std::string reportDir;
    std::string snapDir;
    std::string snapPrefix = "snap";
    std::vector<double> snapTimes;
    std::string collectDatasetDir;
    std::string posesCsv;
    std::vector<double> jerlovList = {0.15, 0.45, 0.75, 0.90};
    std::string recordDatasetDir;
    std::string recordSplit = "test_hard";
    std::string recordStage = "S4_hard";
    double recordEverySec = 2.0;
    bool demo = false;
    bool verifyAxes = false;
    bool autoStart = false;
    bool forceLightsOff = false;
    bool forceLightsOn = false;
    double initJerlov = -1.0;
    double initSunElev = -999.0;
    double exposureEv = 0.9;
    double autoSpeed = 0.30;   // measured top surge speed is about 0.37 m/s
    double exitAfterSec = 0.0;
    float camZoomScroll = 0.0f;
    std::string particlesMode;
    std::string lightLevelStr;
    std::string turbidityZonesPath;
    bool opticalFx = true;  // --no-optical-fx: skip the CPU haze/snow layer drawn on top of the rendered camera image
    bool forceMudTest = false;
    int fishCount = 264;
    bool fishCountSet = false;
    int winW = 0, winH = 0; // --window WxH, 0 = preset default
    int texCompress = -1;   // --tex-compress 0|1|2, -1 = preset default
    bool vivid = false;     // --vivid: showcase colours (weaker red/green absorption), not physical
    int texMax = -1;        // --tex-max <px>, 0 = unlimited, -1 = preset default
    int texLazy = -1;       // --tex-lazy 0|1, -1 = preset default
    int texDedup = -1;      // --tex-dedup 0|1, -1 = preset default
    double fishAggression = 0.55;
    uint32_t fishSeed = 42;
    bool noFish = false;
    bool testFishCollision = false;
    std::string collectV2Dir;
    std::string v2PosesCsv;
    std::string v2SceneTag = "network";
    std::string detectorModeStr = "classic";
    std::string pipeTrackerModeStr = "classic";
    std::string onnxDetPath;
    std::string onnxSegPath;
    std::string replayImagesPath;
    std::string evalOutJson;
    std::string navMode = "ekf";
    int faultThruster = -1;
    bool batteryTest = false;
    double rtFactor = 1.0;
    std::string importDefectsPath;
    std::string importRoutePath;
    std::string saveLogCsv;
    std::string replayLogCsv;
    std::string recordVideoMp4;
    bool freeCam = false;
};

inline std::string ResolveProjectFile(const std::string& pkgDir, const std::string& relPath)
{
    namespace fs = std::filesystem;
    for (const fs::path& base : {
             fs::path(pkgDir) / "../../../../../..", // repo root in the source tree
             fs::path(pkgDir) / "../../../../..",
             fs::path(pkgDir) / "../../../../",
             fs::path("auv_underwater_pipeline_inspection"),
             fs::path(".")})
    {
        fs::path cand = base / relPath;
        if (fs::exists(cand)) return cand.string();
    }
    return {};
}

inline int RunOfflineReplayBenchmark(const RunOptions& opts)
{
    namespace fs = std::filesystem;
    std::vector<std::string> imgPaths;
    fs::path rp(opts.replayImagesPath);
    if (fs::is_directory(rp))
    {
        for (const auto& ent : fs::directory_iterator(rp))
        {
            std::string ext = ent.path().extension().string();
            for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") imgPaths.push_back(ent.path().string());
        }
        std::sort(imgPaths.begin(), imgPaths.end());
    }
    else
    {
        std::ifstream ifs(rp);
        std::string line;
        while (std::getline(ifs, line))
        {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (!line.empty() && fs::exists(line)) imgPaths.push_back(line);
        }
    }
    if (imgPaths.empty())
    {
        std::fprintf(stderr, "[REPLAY-ERR] No images found in %s\n", opts.replayImagesPath.c_str());
        return 2;
    }

    auto detM = mola_ai::ParseDetectorMode(opts.detectorModeStr);
    auto trkM = mola_ai::ParseTrackerMode(opts.pipeTrackerModeStr);
    mola_cv::InspectionVision vis;
    mola_ai::OnnxEngine ai;
    std::string detP = opts.onnxDetPath.empty() ? ResolveProjectFile(opts.pkgDir, "ai/models/defect_detector.onnx") : opts.onnxDetPath;
    std::string segP = opts.onnxSegPath.empty() ? ResolveProjectFile(opts.pkgDir, "ai/models/pipe_seg.onnx") : opts.onnxSegPath;
    if (detM != mola_ai::DetectorMode::CLASSIC || trkM == mola_ai::TrackerMode::AI)
        ai.Init(detP, segP, 0.24f);

    // Match mola_auv_network.scn downward-tilted camera pose so Classic ray check projects cleanly onto pipeZ=29.7
    Matrix3 camRot;
    camRot.setEulerZYX(Scalar(1.1170), Scalar(0.0), Scalar(1.5708)); // Bullet takes (x, y, z)
    Transform Tcam(camRot, Vector3(0.45, 0.0, 28.5));

    fs::path outP = opts.evalOutJson.empty() ? fs::path("replay_eval.json") : fs::path(opts.evalOutJson);
    if (outP.has_parent_path()) fs::create_directories(outP.parent_path());
    std::ofstream ofs(outP);
    ofs << "[\n";
    for (size_t i = 0; i < imgPaths.size(); ++i)
    {
        int w = 0, h = 0, ch = 0;
        uint8_t* raw = stbi_load(imgPaths[i].c_str(), &w, &h, &ch, 3);
        mola_cv::PipeTrackResult trk{};
        std::vector<mola_cv::RawDetection> dets;
        double latMs = 0.0;
        if (raw && w > 0 && h > 0)
        {
            auto t0 = std::chrono::steady_clock::now();
            mola_cv::PipeTrackResult cTrk{};
            std::vector<mola_cv::RawDetection> cDets;
            if (detM != mola_ai::DetectorMode::AI || trkM == mola_ai::TrackerMode::CLASSIC)
                cTrk = vis.ProcessCameraFrame(raw, w, h, Tcam, 90.0, 29.7, 28.5, 1.2, cDets);
            mola_ai::AiOutputs aiOut;
            if (detM != mola_ai::DetectorMode::CLASSIC || trkM == mola_ai::TrackerMode::AI)
                aiOut = ai.RunSync(raw, w, h);
            latMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            trk = (trkM == mola_ai::TrackerMode::AI && aiOut.hasValidSeg) ? aiOut.pipeTrack : cTrk;
            if (detM == mola_ai::DetectorMode::CLASSIC) dets = std::move(cDets);
            else if (detM == mola_ai::DetectorMode::AI) dets = std::move(aiOut.dets);
            else
            {
                dets = std::move(aiOut.dets);
                dets.insert(dets.end(), cDets.begin(), cDets.end());
            }
            if (!opts.reportDir.empty() && i < 12)
            {
                fs::path dp = fs::path(opts.reportDir) / ("replay_" + fs::path(imgPaths[i]).filename().string());
                mola_cv::InspectionVision::SaveAnnotatedFrame(dp.string(), raw, w, h, trk, dets);
            }
            stbi_image_free(raw);
        }
        std::string safeImg = fs::path(imgPaths[i]).filename().string();
        ofs << "  {\"image\": \"" << safeImg << "\", \"latency_ms\": " << std::fixed << std::setprecision(2) << latMs
            << ", \"pipe_valid\": " << (trk.valid ? "true" : "false")
            << ", \"pipe_center_norm\": " << std::setprecision(4) << trk.centerNorm
            << ", \"pipe_angle_rad\": " << trk.angleRad << ", \"dets\": [";
        for (size_t di = 0; di < dets.size(); ++di)
        {
            const auto& d = dets[di];
            int bw = std::max(2, d.x1 - d.x0), bh = std::max(2, d.y1 - d.y0);
            ofs << "{\"type\": \"" << d.type << "\", \"conf\": " << std::setprecision(4) << d.conf
                << ", \"bbox_xywh\": [" << d.x0 << "," << d.y0 << "," << bw << "," << bh << "]}"
                << (di + 1 < dets.size() ? "," : "");
        }
        ofs << "]}" << (i + 1 < imgPaths.size() ? ",\n" : "\n");
    }
    ofs << "]\n";
    std::printf("[REPLAY] Evaluated %zu images -> %s\n", imgPaths.size(), outP.string().c_str());
    return 0;
}

// ---------------------------------------------------------------- inertia-weighted thruster allocation (ZYX)
struct Allocation
{
    double pinv[8][6]{};   // setpoints = pinv * [surge sway heave roll pitch yaw]

    Allocation()
    {
        // Stonefish ZYX: R_z(w)*R_y(p)*(1,0,0)^T = (cos p cos w, cos p sin w, -sin p)^T
        const double T[8][5] = {
            { 0.3, -0.182, -0.105, -45, -135}, { 0.3, -0.182, 0.105,  45, -135},
            { 0.3,  0.182, -0.105, -45,  135}, { 0.3,  0.182, 0.105,  45,  135},
            {-0.3, -0.182, -0.105,  45,  135}, {-0.3, -0.182, 0.105, -45,  135},
            {-0.3,  0.182, -0.105,  45, -135}, {-0.3,  0.182, 0.105, -45, -135}};
        const double mass = 29.637, Ixx = 0.668, Iyy = 2.359, Izz = 2.478;
        const double W[6] = {1/std::sqrt(mass), 1/std::sqrt(mass), 1/std::sqrt(mass),
                             1/std::sqrt(Ixx), 1/std::sqrt(Iyy), 1/std::sqrt(Izz)};
        double M[6][8];
        for (int i = 0; i < 8; ++i)
        {
            double x = T[i][0], y = T[i][1], z = T[i][2];
            double p = T[i][3] * M_PI / 180.0, w = T[i][4] * M_PI / 180.0;
            double fx = std::cos(p) * std::cos(w);
            double fy = std::cos(p) * std::sin(w);
            double fz = -std::sin(p);
            double col[6] = {fx, fy, fz, y*fz - z*fy, z*fx - x*fz, x*fy - y*fx};
            for (int r = 0; r < 6; ++r) M[r][i] = W[r] * col[r];
        }
        double A[6][12]{};
        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
                for (int k = 0; k < 8; ++k) A[r][c] += M[r][k] * M[c][k];
            A[r][6 + r] = 1.0;
        }
        for (int c = 0; c < 6; ++c)
        {
            int piv = c;
            for (int r = c + 1; r < 6; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
            for (int k = 0; k < 12; ++k) std::swap(A[c][k], A[piv][k]);
            double d = A[c][c];
            for (int k = 0; k < 12; ++k) A[c][k] /= d;
            for (int r = 0; r < 6; ++r)
                if (r != c) { double f = A[r][c]; for (int k = 0; k < 12; ++k) A[r][k] -= f * A[c][k]; }
        }
        for (int i = 0; i < 8; ++i)
            for (int c = 0; c < 6; ++c)
            {
                double s = 0;
                for (int r = 0; r < 6; ++r) s += M[r][i] * A[r][6 + c];
                pinv[i][c] = s;
            }
    }

    std::array<double, 8> Solve(const double cmd[6]) const
    {
        std::array<double, 8> u{};
        double mx = 0;
        for (int i = 0; i < 8; ++i)
        {
            for (int c = 0; c < 6; ++c) u[i] += pinv[i][c] * cmd[c];
            mx = std::max(mx, std::fabs(u[i]));
        }
        if (mx > 1.0) for (auto& v : u) v /= mx;
        return u;
    }

    // Thrust is quadratic in rotor speed and weaker forward than in reverse (thrust_coeff 0.08 / 0.11 in the .scn).
    // Convert the allocated forces (1.0 = full reverse thrust) into rotor setpoints, scaling all thrusters
    // together when one saturates so the direction of the requested wrench is preserved.
    static std::array<double, 8> ForceToSetpoint(std::array<double, 8> f, const std::array<double, 8>& maxScale)
    {
        constexpr double kFwd = 0.08 / 0.11, kRev = 1.0;
        constexpr double kLin = 0.1; // linear below this setpoint: avoids chatter around zero thrust
        double over = 1.0;
        for (int i = 0; i < 8; ++i)
        {
            const double cap = std::clamp(maxScale[i], 0.05, 1.0);
            over = std::max(over, std::fabs(f[i]) / ((f[i] > 0.0 ? kFwd : kRev) * cap * cap));
        }
        std::array<double, 8> s{};
        for (int i = 0; i < 8; ++i)
        {
            const double a = std::fabs(f[i]) / over / (f[i] > 0.0 ? kFwd : kRev);
            const double mag = a < kLin * kLin ? a / kLin : std::sqrt(a);
            s[i] = f[i] < 0.0 ? -mag : mag;
        }
        return s;
    }

    // Damped weighted pseudo-inverse over currently healthy thrusters with per-thruster jam caps
    std::array<double, 8> SolveFaultTolerant(const double cmd[6], const std::array<double, 8>& maxScale,
                                             const std::array<bool, 8>& healthy) const
    {
        bool allHealthy = true;
        for (bool h : healthy) if (!h) { allHealthy = false; break; }
        std::array<double, 8> u{};
        if (allHealthy)
        {
            u = Solve(cmd);
        }
        else
        {
            const double T[8][5] = {
                { 0.3, -0.182, -0.105, -45, -135}, { 0.3, -0.182, 0.105,  45, -135},
                { 0.3,  0.182, -0.105, -45,  135}, { 0.3,  0.182, 0.105,  45,  135},
                {-0.3, -0.182, -0.105,  45,  135}, {-0.3, -0.182, 0.105, -45,  135},
                {-0.3,  0.182, -0.105,  45, -135}, {-0.3,  0.182, 0.105, -45, -135}};
            const double mass = 29.637, Ixx = 0.668, Iyy = 2.359, Izz = 2.478;
            const double W[6] = {1/std::sqrt(mass), 1/std::sqrt(mass), 1/std::sqrt(mass),
                                 1/std::sqrt(Ixx), 1/std::sqrt(Iyy), 1/std::sqrt(Izz)};
            double M[6][8]{};
            for (int i = 0; i < 8; ++i)
            {
                if (!healthy[i]) continue;
                double x = T[i][0], y = T[i][1], z = T[i][2];
                double p = T[i][3] * M_PI / 180.0, w = T[i][4] * M_PI / 180.0;
                double fx = std::cos(p) * std::cos(w), fy = std::cos(p) * std::sin(w), fz = -std::sin(p);
                double col[6] = {fx, fy, fz, y*fz - z*fy, z*fx - x*fz, x*fy - y*fx};
                for (int r = 0; r < 6; ++r) M[r][i] = W[r] * col[r];
            }
            double A[6][12]{};
            for (int r = 0; r < 6; ++r)
            {
                for (int c = 0; c < 6; ++c)
                    for (int k = 0; k < 8; ++k) A[r][c] += M[r][k] * M[c][k];
                A[r][r] += 1e-3;
                A[r][6 + r] = 1.0;
            }
            for (int c = 0; c < 6; ++c)
            {
                int piv = c;
                for (int r = c + 1; r < 6; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
                for (int k = 0; k < 12; ++k) std::swap(A[c][k], A[piv][k]);
                double d = A[c][c];
                if (std::fabs(d) < 1e-12) continue;
                for (int k = 0; k < 12; ++k) A[c][k] /= d;
                for (int r = 0; r < 6; ++r)
                    if (r != c) { double f = A[r][c]; for (int k = 0; k < 12; ++k) A[r][k] -= f * A[c][k]; }
            }
            for (int i = 0; i < 8; ++i)
                for (int c = 0; c < 6; ++c)
                    for (int r = 0; r < 6; ++r) u[i] += M[r][i] * A[r][6 + c] * cmd[c];
        }
        double over = 1.0;
        for (int i = 0; i < 8; ++i)
        {
            if (!healthy[i]) { u[i] = 0.0; continue; }
            double cap = std::max(0.05, maxScale[i]);
            over = std::max(over, std::fabs(u[i]) / cap);
        }
        if (over > 1.0) for (auto& v : u) v /= over;
        return u;
    }
};

// ---------------------------------------------------------------- scenario parser without ROS
class MolaParser : public ScenarioParser
{
public:
    MolaParser(SimulationManager* sm, std::string pkgRelDir, std::string dataDirAbs)
        : ScenarioParser(sm), pkgRelDir_(std::move(pkgRelDir)), dataDirAbs_(std::move(dataDirAbs)) {}

protected:
    bool PreProcess(XMLNode* root, const std::map<std::string, std::string>& args) override
    {
        Replace(root);
        return ScenarioParser::PreProcess(root, args);
    }

private:
    void Replace(XMLNode* node)
    {
        namespace fs = std::filesystem;
        if (XMLElement* e = node->ToElement())
            for (const tinyxml2::XMLAttribute* a = e->FirstAttribute(); a; a = a->Next())
            {
                std::string v = a->Value();
                const std::string key = "$(find mola_auv_sim)";
                size_t p;
                bool changed = false;
                while ((p = v.find(key)) != std::string::npos) { v.replace(p, key.size(), pkgRelDir_); changed = true; }
                if (v == "sand_floor/texture/normal4k.png")
                {
                    fs::path orig = fs::path(dataDirAbs_) / v;
                    fs::path fallback = fs::path(dataDirAbs_) / "sand_floor/texture/normal4k_compressed.png";
                    if (!fs::exists(orig) && fs::exists(fallback))
                    {
                        v = "sand_floor/texture/normal4k_compressed.png";
                        changed = true;
                    }
                }
                if (changed) e->SetAttribute(a->Name(), v.c_str());
            }
        for (XMLNode* c = node->FirstChild(); c; c = c->NextSibling()) Replace(c);
    }
    std::string pkgRelDir_, dataDirAbs_;
};

// ---------------------------------------------------------------- simulation manager: scenario + autonomy + CV
class MolaManager : public SimulationManager
{
public:
    MolaManager(Scalar hz, RunOptions opts, int winW, int winH)
        : SimulationManager(hz, Solver::SI, CollisionFilter::EXCLUSIVE),
          opts_(std::move(opts)), winW_(winW), winH_(winH)
    {
        LoadWaypoints(opts_.waypointsCsv);
        if (!opts_.collectDatasetDir.empty() && !opts_.posesCsv.empty())
            mola_ds::LoadCapturePoses(opts_.posesCsv, capturePoses_);
        if (!opts_.collectV2Dir.empty() && !opts_.v2PosesCsv.empty())
        {
            mola_v2::LoadV2PosesCsv(opts_.v2PosesCsv, v2Poses_);
            if (!v2Poses_.empty())
            {
                v2Pool_ = std::make_unique<mola_v2::AsyncV2WriterPool>(8);
                v2Pool_->StartOutputDirs(opts_.collectV2Dir);
            }
        }
        healthyThr_.fill(true);
        if (opts_.faultThruster >= 0 && opts_.faultThruster < 8)
            healthyThr_[opts_.faultThruster] = false;
        detMode_.store(int(mola_ai::ParseDetectorMode(opts_.detectorModeStr)));
        trkMode_.store(int(mola_ai::ParseTrackerMode(opts_.pipeTrackerModeStr)));
        if (!opts_.replayLogCsv.empty() && std::filesystem::exists(opts_.replayLogCsv))
        {
            std::ifstream rfs(opts_.replayLogCsv);
            std::string line;
            std::getline(rfs, line);
            while (std::getline(rfs, line))
            {
                std::stringstream ss(line);
                std::string tok;
                ReplayRow rr;
                if (!std::getline(ss, tok, ',')) continue; rr.t = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.x = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.y = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.z = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.roll = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.pitch = std::atof(tok.c_str());
                if (!std::getline(ss, tok, ',')) continue; rr.yaw = std::atof(tok.c_str());
                replayRows_.push_back(rr);
            }
        }
    }

    void BuildScenario() override
    {
        MolaParser parser(this, "..", opts_.pkgDir + "/data");
        if (!parser.Parse(opts_.scenario))
        {
            cError("Scenario parse failed: %s", opts_.scenario.c_str());
            if (!opts_.collectDatasetDir.empty() || opts_.exitAfterSec > 0.0)
            {
                std::fprintf(stderr, "[FATAL] Scenario parse failed: %s\n", opts_.scenario.c_str());
                std::exit(2);
            }
        }

        if (opts_.initJerlov >= 0.0 && GetOcean())
            GetOcean()->SetWaterType(Scalar(opts_.initJerlov));
        if (opts_.initSunElev > -100.0 && GetAtmosphere())
        {
            Scalar az, el;
            GetAtmosphere()->GetSunPosition(az, el);
            GetAtmosphere()->SetSunPosition(az, Scalar(opts_.initSunElev));
        }

        robot_ = GetRobot("mola_auv");
        static const char* names[8] = {"ThrusterLFU", "ThrusterLFD", "ThrusterRFU", "ThrusterRFD",
                                       "ThrusterLBU", "ThrusterLBD", "ThrusterRBU", "ThrusterRBD"};
        for (int i = 0; i < 8; ++i) thr_[i] = FindActuator<Thruster>(names[i]);
        lights_[0] = FindActuator<Light>("Light_L");
        lights_[1] = FindActuator<Light>("Light_R");
        allLights_[0] = lights_[0];
        allLights_[1] = lights_[1];
        allLights_[2] = FindActuator<Light>("Light_Side");
        allLights_[3] = FindActuator<Light>("Light_L_Lo");
        allLights_[4] = FindActuator<Light>("Light_R_Lo");
        allLights_[5] = FindActuator<Light>("Light_L_Hi");
        allLights_[6] = FindActuator<Light>("Light_R_Hi");
        allLights_[7] = FindActuator<Light>("Light_Side_Hi");
        servos_[0] = FindActuator<Servo>("Servo_LightL");
        servos_[1] = FindActuator<Servo>("Servo_LightR");

        beacons_[0] = FindActuator<Light>("Beacon_PLET_Green");
        beacons_[1] = FindActuator<Light>("Beacon_ValveSkid_Amber");
        beacons_[2] = FindActuator<Light>("Beacon_End_Red");

        // Load Stage 3 spatial turbidity zones + initialize environment FX controller
        namespace fs = std::filesystem;
        std::string tzPath = opts_.turbidityZonesPath;
        if (tzPath.empty())
        {
            std::vector<fs::path> cands = {
                fs::path(opts_.pkgDir) / "../../../../../../config/turbidity_zones.json",
                fs::path(opts_.pkgDir) / "../../../../config/turbidity_zones.json",
                fs::path(opts_.pkgDir) / "../../../../../config/turbidity_zones.json",
                fs::path("auv_underwater_pipeline_inspection/config/turbidity_zones.json"),
                fs::path("config/turbidity_zones.json"),
            };
            for (const auto& cp : cands) if (fs::exists(cp)) { tzPath = cp.string(); break; }
        }
        bool tzLoaded = !tzPath.empty() && env_.LoadZonesJson(tzPath);
        if (!opts_.particlesMode.empty())
            env_.SetExplicitParticleCli(true, mola_env::ParseParticleLevel(opts_.particlesMode));
        if (opts_.initJerlov >= 0.0)
            env_.SetManualOverride(opts_.initJerlov,
                                   opts_.particlesMode.empty() ? env_.GetParticleLevel() : mola_env::ParseParticleLevel(opts_.particlesMode),
                                   "CLI Jerlov");

        if (opts_.forceLightsOff)
            lightLevel_ = mola_env::LightLevel::OFF;
        else if (!opts_.lightLevelStr.empty())
            lightLevel_ = mola_env::ParseLightLevel(opts_.lightLevelStr);
        else
            lightLevel_ = mola_env::LightLevel::MED;
        g_cmd.lightsOn.store(lightLevel_ != mola_env::LightLevel::OFF);
        lightLevelAtomic_.store(int(lightLevel_));

        if (GetAtmosphere())
        {
            Scalar az, el;
            GetAtmosphere()->GetSunPosition(az, el);
            sunElevAtomic_.store(double(el));
        }

        // Configure Stage 4 Fish School + collision CSV logging
        std::string repDir = opts_.reportDir.empty() ? "reports" : opts_.reportDir;
        fs::create_directories(repDir);
        char tsBuf[32];
        std::time_t nowT = std::time(nullptr);
        std::tm* tmP = std::localtime(&nowT);
        std::snprintf(tsBuf, sizeof tsBuf, "%04d%02d%02d_%02d%02d%02d",
                      tmP ? tmP->tm_year + 1900 : 2026, tmP ? tmP->tm_mon + 1 : 1, tmP ? tmP->tm_mday : 1,
                      tmP ? tmP->tm_hour : 0, tmP ? tmP->tm_min : 0, tmP ? tmP->tm_sec : 0);
        std::string ngtPath;
        for (const auto& cp : {fs::path(opts_.pkgDir) / "../../../../../../config/network_ground_truth.json",
                               fs::path(opts_.pkgDir) / "../../../../config/network_ground_truth.json",
                               fs::path(opts_.pkgDir) / "../../../../../config/network_ground_truth.json",
                               fs::path("auv_underwater_pipeline_inspection/config/network_ground_truth.json"),
                               fs::path("config/network_ground_truth.json")})
        {
            if (fs::exists(cp)) { ngtPath = cp.string(); break; }
        }
        if (!ngtPath.empty()) fish_.LoadPipelineGeometryJson(ngtPath);
        fish_.Configure(opts_.fishCount, opts_.fishAggression, opts_.fishSeed, opts_.noFish, opts_.testFishCollision, repDir, tsBuf);
        fish_.BindEntities(this);

        // Configure Stage 5.2 multi-pipe graph autonomy & mission logging
        std::vector<mola_auto::TourWaypoint> tour;
        for (const auto& w : waypoints_) tour.push_back({w.s, w.x, w.y, w.z, w.yaw, w.tag});
        if (!ngtPath.empty()) planner_.LoadNetworkJson(ngtPath);
        if (!tour.empty()) planner_.SetTour(tour);
        if (!opts_.importRoutePath.empty()) planner_.LoadTourCsv(opts_.importRoutePath);
        if (!opts_.importDefectsPath.empty())
        {
            int nRev = planner_.LoadRevisitDefectsJson(opts_.importDefectsPath);
            std::printf("[PLAN] Loaded %d defect revisit targets from %s\n", nRev, opts_.importDefectsPath.c_str());
        }
        useMultiPipe_ = (!ngtPath.empty() && !waypoints_.empty() &&
                         (opts_.scenario.find("network") != std::string::npos || !opts_.importRoutePath.empty() || !opts_.importDefectsPath.empty()));
        if (opts_.batteryTest)
        {
            planner_.ForceInitialBatteryPct(23.5);
            planner_.SetBatteryDrainScale(12.0);
        }
        if (!opts_.saveLogCsv.empty())
        {
            fs::create_directories(fs::path(opts_.saveLogCsv).parent_path());
            std::ofstream lfs(opts_.saveLogCsv);
            if (lfs) lfs << "sim_time_s,gt_x,gt_y,gt_z,roll,pitch,yaw,ekf_x,ekf_y,ekf_z,ekf_yaw,state,batt_pct,cov_pct,defects\n";
        }

        // Load ONNX Runtime models when running interactively or in AI/Network mode
        if (v2Poses_.empty() && capturePoses_.empty())
        {
            std::string detP = opts_.onnxDetPath.empty() ? ResolveProjectFile(opts_.pkgDir, "ai/models/defect_detector.onnx") : opts_.onnxDetPath;
            std::string segP = opts_.onnxSegPath.empty() ? ResolveProjectFile(opts_.pkgDir, "ai/models/pipe_seg.onnx") : opts_.onnxSegPath;
            if (!detP.empty() || !segP.empty())
                ai_.Init(detP, segP, 0.28f);
        }

        imu_ = FindSensor<IMU>("IMU");
        pressure_ = FindSensor<Pressure>("Pressure");
        if (pressure_) pressure_->SetRange(Scalar(1000000.0));
        dvl_ = FindSensor<DVL>("dvl");
        camera_ = FindSensor<ColorCamera>("camera");
        segCam_ = FindSensor<SegmentationCamera>("seg_camera");
        depthCam_ = FindSensor<DepthCamera>("depth_camera");
        fls_ = FindSensor<FLS>("FLS");

        if (camera_)
        {
            camera_->SetExposureCompensation(Scalar(opts_.exposureEv));
            if (!v2Poses_.empty()) camera_->SetUpdateFrequency(Scalar(0.0));
            camera_->InstallNewDataHandler([this](ColorCamera* cam) { OnCameraFrame(cam); });
        }
        if (segCam_)
        {
            if (!v2Poses_.empty()) segCam_->SetUpdateFrequency(Scalar(0.0));
            segCam_->InstallNewDataHandler([this](SegmentationCamera* s) { OnSegFrame(s); });
        }
        if (depthCam_)
        {
            if (!v2Poses_.empty()) depthCam_->SetUpdateFrequency(Scalar(0.0));
            depthCam_->InstallNewDataHandler([this](DepthCamera* d) { OnDepthFrame(d); });
        }
        if (fls_)
        {
            // Disable FLS sonar GPU render pass and red PiP overlay by default (saves VRAM on low-VRAM GPUs)
            fls_->SetEnabled(false);
        }
        if (!v2Poses_.empty()) SetGravity(Scalar(0.0));

        ApplyLightingState();
        ApplyPipLayout(g_cmd.showPip.load());

        int foundThr = 0; for (auto* t : thr_) foundThr += t != nullptr;
        int foundBcn = 0; for (auto* b : beacons_) foundBcn += b != nullptr;
        int foundLights = 0; for (auto* l : allLights_) foundLights += l != nullptr;
        cInfo("[MOLA-SIM] robot=%s thrusters=%d/8 lights=%d/8 beacons=%d/3 cam=%s seg=%s depth=%s fls=%s dvl=%s imu=%s press=%s net=%s onnx=%s fish=%d",
              robot_ ? "ok" : "MISSING", foundThr, foundLights, foundBcn,
              camera_ ? "ok" : "no", segCam_ ? "ok" : "no", depthCam_ ? "ok" : "no",
              fls_ ? "ok" : "no", dvl_ ? "ok" : "no", imu_ ? "ok" : "no", pressure_ ? "ok" : "no",
              useMultiPipe_ ? "multi292m" : "legacy", ai_.IsDetReady() ? "ok" : "off", fish_.ActiveCount());
        SetCallSimulationStepCompleted(true);
    }

    void ApplyPipLayout(bool show)
    {
        const unsigned camW = 360;
        const unsigned x = winW_ > int(camW + 20) ? unsigned(winW_ - camW - 15) : 10u;
        const bool segOn = show && g_cmd.showSegPip.load();
        if (camera_) camera_->SetDisplayOnScreen(show, x, 82, 0.30f);
        if (segCam_) segCam_->SetDisplayOnScreen(segOn, x, 332, 0.30f);
        if (fls_)    fls_->SetDisplayOnScreen(false, x, 332, 0.40f);
    }

    void SimulationStepCompleted(Scalar dt) override
    {
        const double t = simTime_.load() + dt;
        simTime_.store(t);

        // Apply interactive environment presets (1/2/3/4) & sun/jerlov requests
        int rp = g_cmd.reqPreset.exchange(0);
        if (rp >= 1 && rp <= 4) env_.ApplyPresetKey(rp);
        float rj = g_cmd.reqJerlov.exchange(-1.0f);
        if (rj >= 0.0f) env_.SetManualOverride(double(rj), env_.GetParticleLevel(), "Manual");
        float rs = g_cmd.reqSunElev.exchange(-999.0f);
        if (rs > -100.0f && GetAtmosphere())
        {
            Scalar az, el;
            GetAtmosphere()->GetSunPosition(az, el);
            GetAtmosphere()->SetSunPosition(az, Scalar(rs));
            sunElevAtomic_.store(double(rs));
        }

        // Cycle onboard detector Classic -> AI -> Both (hotkey J)
        if (g_cmd.cycleDetReq.exchange(false))
        {
            int cur = detMode_.load();
            int nxt = (cur + 1) % 3;
            detMode_.store(nxt);
            if (nxt != 0 && ai_.IsSegReady()) trkMode_.store(1);
            else trkMode_.store(0);
            std::printf("[AI] Switched detector=%s tracker=%s\n",
                        nxt == 0 ? "classic" : nxt == 1 ? "ai" : "both",
                        trkMode_.load() == 1 ? "ai" : "classic");
        }

        // Apply spotlight switch, 3 brightness levels (B), & tilt
        bool needLightSync = g_cmd.lightsChanged.exchange(false);
        if (g_cmd.cycleLightReq.exchange(false))
        {
            if (!g_cmd.lightsOn.load() || lightLevel_ == mola_env::LightLevel::OFF)
                lightLevel_ = mola_env::LightLevel::LOW;
            else if (lightLevel_ == mola_env::LightLevel::LOW)
                lightLevel_ = mola_env::LightLevel::MED;
            else if (lightLevel_ == mola_env::LightLevel::MED)
                lightLevel_ = mola_env::LightLevel::HIGH;
            else
                lightLevel_ = mola_env::LightLevel::LOW;
            g_cmd.lightsOn.store(true);
            needLightSync = true;
        }
        int rl = g_cmd.reqLightLevel.exchange(-1);
        if (rl >= 0 && rl <= 3)
        {
            lightLevel_ = static_cast<mola_env::LightLevel>(rl);
            g_cmd.lightsOn.store(lightLevel_ != mola_env::LightLevel::OFF);
            needLightSync = true;
        }
        if (needLightSync) ApplyLightingState();

        if (g_cmd.tiltChanged.exchange(false))
        {
            double tilt = double(g_cmd.lightTilt.load());
            if (servos_[0]) servos_[0]->SetDesiredPosition(Scalar(tilt));
            if (servos_[1]) servos_[1]->SetDesiredPosition(Scalar(-tilt));
        }
        if (g_cmd.pipChanged.exchange(false))
            ApplyPipLayout(g_cmd.showPip.load());

        // Blink subsea industrial status beacons (staggered 1.6s pulse)
        for (int i = 0; i < 3; ++i)
            if (beacons_[i]) beacons_[i]->Switch(std::fmod(t + i * 0.55, 1.6) < 1.15);

        // Build SegmentationCamera objectId -> semantic class lookup once after scenario initialization
        if (!segMapBuilt_ && t >= 0.05) BuildSegIdMap();

        // Mode A: Deterministic Paired S1-S4 Dataset Collection (frozen exact pose across all Jerlov levels!)
        if (!capturePoses_.empty())
        {
            StepPairedCollector(t);
            for (int i = 0; i < 8; ++i) if (thr_[i]) thr_[i]->SetSetpoint(0.0);
            return;
        }
        // Mode A2: Stage 5C Fast Pipeline_v2 Dataset Collection (threaded PNG + Seg + Depth)
        if (!v2Poses_.empty())
        {
            StepV2Collector(t, double(dt));
            for (int i = 0; i < 8; ++i) if (thr_[i]) thr_[i]->SetSetpoint(0.0);
            return;
        }
        // Mode A3: Deterministic Log Replay (--replay-log)
        if (!replayRows_.empty())
        {
            while (rpIdx_ + 1 < replayRows_.size() && t >= replayRows_[rpIdx_ + 1].t) ++rpIdx_;
            const auto& r = replayRows_[rpIdx_];
            Matrix3 rb; rb.setEulerZYX(Scalar(r.roll), Scalar(r.pitch), Scalar(r.yaw)); // Bullet takes (x, y, z)
            if (robot_) robot_->Respawn(this, Transform(rb, Vector3(Scalar(r.x), Scalar(r.y), Scalar(r.z))));
            posX_.store(r.x); posY_.store(r.y); depth_.store(r.z);
            heading_.store(r.yaw * 180.0 / M_PI);
            SetAutoState("REPLAY_LOG");
            for (int i = 0; i < 8; ++i) if (thr_[i]) thr_[i]->SetSetpoint(0.0);
            if (rpIdx_ + 1 >= replayRows_.size() && t > replayRows_.back().t + 1.0) missionDone_.store(true);
            return;
        }

        SolidEntity* base = robot_ ? robot_->GetBaseLink() : nullptr;
        double c[6] = {g_cmd.surge.load(), g_cmd.sway.load(), g_cmd.heave.load(), 0, 0, g_cmd.yaw.load()};
        bool autoActive = g_cmd.autoMode.load() && !opts_.verifyAxes && !opts_.demo && !opts_.testFishCollision;

        if (base)
        {
            // Ground-truth pose for simulator physics, environment turbidity, fish collisions, and EKF validation log
            Transform T = base->GetOTransform();
            Scalar yaw, pitch, roll;
            T.getBasis().getEulerZYX(yaw, pitch, roll);
            Vector3 w = T.getBasis().transpose() * base->GetAngularVelocity();
            Vector3 vWorld = base->GetLinearVelocity();
            Vector3 vBody = T.getBasis().transpose() * vWorld;

            double px = T.getOrigin().getX();
            double py = T.getOrigin().getY();
            double pz = T.getOrigin().getZ();
            posX_.store(px); posY_.store(py); depth_.store(pz);
            heading_.store(yaw * 180.0 / M_PI);
            rollDeg_.store(roll * 180.0 / M_PI);
            pitchDeg_.store(pitch * 180.0 / M_PI);
            speed_.store(vBody.getX());
            double alt = dvl_ ? dvl_->GetLastValue(3) : 1.0;
            altitude_.store(alt);

            // Sensor-only EKF initialization (once at mission start) and asynchronous sensor fusion
            if (!ekf_.IsInitialized())
            {
                std::string repDir = opts_.reportDir.empty() ? "reports" : opts_.reportDir;
                ekf_.Init(px, py, pz, roll, pitch, yaw, repDir + "/ekf_vs_gt.csv");
                ekfAlt_ = alt;
                planner_.SetHomePose(px, py, pz);
            }
            if (imu_ && imu_->IsNewDataAvailable())
            {
                double imuR = imu_->GetLastValue(0), imuP = imu_->GetLastValue(1), imuY = imu_->GetLastValue(2);
                lastImuGyro_ = {imu_->GetLastValue(3), imu_->GetLastValue(4), imu_->GetLastValue(5)};
                lastImuAcc_ = {imu_->GetLastValue(6), imu_->GetLastValue(7), imu_->GetLastValue(8)};
                ekf_.UpdateImuAttitude(imuR, imuP, imuY);
                imu_->MarkDataOld();
            }
            ekf_.Predict(double(dt), lastImuGyro_[0], lastImuGyro_[1], lastImuGyro_[2],
                         lastImuAcc_[0], lastImuAcc_[1], lastImuAcc_[2]);

            if (dvl_ && dvl_->IsNewDataAvailable())
            {
                int dStat = int(std::round(dvl_->GetLastValue(7)));
                if (dStat == 0 || dStat == 2)
                {
                    // Static DVL mounting in mola_auv_network.scn: rpy=(0,pi,0), xyz=(-0.26, 0, 0.162) -> no GT needed!
                    Vector3 vDvlInBody(-dvl_->GetLastValue(0), dvl_->GetLastValue(1), -dvl_->GetLastValue(2));
                    Vector3 wImu(lastImuGyro_[0], lastImuGyro_[1], lastImuGyro_[2]);
                    Vector3 vCg = vDvlInBody - wImu.cross(Vector3(-0.26, 0.0, 0.162));
                    ekf_.UpdateDvl(vCg.x(), vCg.y(), vCg.z(), true);
                    ekfAlt_ = dvl_->GetLastValue(3);
                }
                dvl_->MarkDataOld();
            }
            if (pressure_ && pressure_->IsNewDataAvailable())
            {
                ekf_.UpdatePressure(pressure_->GetLastValue(0));
                pressure_->MarkDataOld();
            }
            if (useMultiPipe_)
            {
                planner_.UpdatePhysicalCoverage(px, py, pz);
                if (planner_.HasActiveWaypoint())
                {
                    auto cwp = planner_.CurrentWaypoint();
                    ekf_.UpdateVisualPipeCorridor(camConf_.load(), camCenterNorm_.load(), camAngleRad_.load(),
                                                  ekfAlt_, cwp.x, cwp.y, cwp.yaw);
                }
            }
            ekf_.LogSample(t, px, py, pz, yaw);
            ekfErrAtomic_.store(ekf_.LastErrorM());
            ekfRmsAtomic_.store(ekf_.RmsErrorM());

            // Navigation state for every control loop: EKF estimate by default, ground truth only with "--nav gt".
            const bool useEkfCtrl = (opts_.navMode != "gt");
            const auto& es = ekf_.State();
            const double navX = useEkfCtrl ? es.x : px;
            const double navY = useEkfCtrl ? es.y : py;
            const double navZ = useEkfCtrl ? es.z : pz;
            const double navYaw = useEkfCtrl ? es.yaw : double(yaw);
            const double ctrlRoll = useEkfCtrl ? es.roll : double(roll);
            const double ctrlPitch = useEkfCtrl ? es.pitch : double(pitch);
            const double cyN = std::cos(navYaw), syN = std::sin(navYaw);
            const double navVxB = useEkfCtrl ? (cyN * es.vx + syN * es.vy) : vBody.getX();
            const double navVyB = useEkfCtrl ? (-syN * es.vx + cyN * es.vy) : vBody.getY();
            const double navVzW = useEkfCtrl ? es.vz : vWorld.getZ();
            const double navAlt = useEkfCtrl ? ekfAlt_ : alt;
            if (camera_)
            {
                // Camera pose used to place detections on the map: estimated body pose + fixed camera mounting
                if (!camMountInit_) { camMount_ = T.inverse() * camera_->GetSensorFrame(); camMountInit_ = true; }
                Matrix3 navRot;
                navRot.setEulerZYX(Scalar(ctrlRoll), Scalar(ctrlPitch), Scalar(navYaw)); // Bullet takes (x, y, z)
                std::lock_guard<std::mutex> lk(navCamMutex_);
                navCamPose_ = Transform(navRot, Vector3(Scalar(navX), Scalar(navY), Scalar(navZ))) * camMount_;
                navPos_ = Vector3(Scalar(navX), Scalar(navY), Scalar(navZ));
                navCamValid_ = true;
            }

            if (!holdInit_) { holdDepth_ = navZ; holdYaw_ = yaw; holdX_ = px; holdY_ = py; holdInit_ = true; }
            if (opts_.forceMudTest && !mudTestTriggered_ && t >= 0.35)
            {
                mudTestTriggered_ = true;
                env_.ForceTestMudPlume(px, py, pz + std::max(0.2, alt), t, 1.0);
                std::printf("[ENV] ForceTestMudPlume spawned beneath AUV at (%.2f, %.2f, %.2f)\n", px, py, pz + alt);
            }

            // Track progress along pipeline (from the navigation state, so the mission ends without ground truth)
            double nearS = 0.0, pipeZ = navZ + 1.2;
            if (useMultiPipe_)
            {
                pipeProgressM_.store(planner_.VisitedLengthM());
                if (planner_.HasActiveWaypoint()) pipeZ = planner_.CurrentWaypoint().z - 0.15;
                pipeZApprox_.store(pipeZ);
            }
            else if (!waypoints_.empty())
            {
                int idx = NearestWaypoint(navX, navY);
                nearS = waypoints_[idx].s;
                pipeZ = waypoints_[idx].z - 0.25;
                pipeProgressM_.store(std::max(pipeProgressM_.load(), nearS));
                pipeZApprox_.store(pipeZ);
            }

            if (opts_.testFishCollision)
            {
                SetAutoState("TEST_FISH_COL");
                c[0] = std::clamp(0.45 * (holdX_ - px) * std::cos(yaw) + 0.45 * (holdY_ - py) * std::sin(yaw) - 0.65 * vBody.getX(), -0.5, 0.5);
                c[1] = std::clamp(-0.45 * (holdX_ - px) * std::sin(yaw) + 0.45 * (holdY_ - py) * std::cos(yaw) - 0.65 * vBody.getY(), -0.5, 0.5);
                c[2] = std::clamp(1.6 * (holdDepth_ - pz) - 1.1 * vWorld.getZ(), -0.8, 0.8);
                c[5] = std::clamp(1.2 * WrapAngle(holdYaw_ - yaw) - 0.45 * w.getZ(), -0.6, 0.6);
            }
            else if (opts_.verifyAxes) VerifyAxesScript(t, c);
            else if (opts_.demo)  DemoScript(t, c);
            else if (autoActive && useMultiPipe_)
            {
                if (!autoLightsTriggered_)
                {
                    autoLightsTriggered_ = true;
                    if (!opts_.forceLightsOff) { g_cmd.lightsOn.store(true); g_cmd.lightsChanged.store(true); }
                }
                if (fish_.IsCollisionBannerVisible(t) && planner_.HasActiveWaypoint())
                {
                    auto cwp = planner_.CurrentWaypoint();
                    double lat = -std::sin(navYaw) * (cwp.x - navX) + std::cos(navYaw) * (cwp.y - navY);
                    planner_.NotifyFishImpact(ctrlRoll * 180.0 / M_PI, lat);
                }
                auto ao = planner_.StepControl(
                    t, double(dt), navX, navY, navZ, navYaw, ctrlRoll * 180.0 / M_PI,
                    navVxB, navVyB, navVzW, navAlt,
                    camConf_.load(), camCenterNorm_.load(), camAngleRad_.load(), t - lastCamLockTime_.load(),
                    flsConf_.load(), flsBearing_.load(), flsMinObs_.load(), t - lastFlsLockTime_.load(),
                    env_.EffectiveJerlov(), env_.MudIntensity(), opts_.autoSpeed, lastThrCmd_);
                c[0] = ao.cmd[0]; c[1] = ao.cmd[1]; c[2] = ao.cmd[2]; c[5] = ao.cmd[5];
                SetAutoState(ao.stateLabel);
                batteryAtomic_.store(planner_.BatteryPct());
                pipeProgressM_.store(planner_.VisitedLengthM());
                if (planner_.IsTourCompleted() || ao.stateLabel == "RTH_ARRIVED")
                    missionDone_.store(true);
            }
            else if (autoActive)
                AutoPipelineControl(t, navX, navY, navZ, navYaw, Vector3(Scalar(navVxB), Scalar(navVyB), Scalar(0)),
                                    Vector3(Scalar(0), Scalar(0), Scalar(navVzW)), navAlt, c);
            else
            {
                SetAutoState("MANUAL");
                if (g_cmd.depthHold.load())
                {
                    if (std::fabs(c[2]) > 0.01) holdDepth_ = navZ;
                    else c[2] = std::clamp(1.6 * (holdDepth_ - navZ) - 1.1 * navVzW, -1.0, 1.0);
                }
                else holdDepth_ = navZ;
            }

            // Roll/Pitch stabilization using EKF IMU state in network mode
            if (g_cmd.stabilize.load() || autoActive || opts_.testFishCollision)
            {
                c[3] = std::clamp(-2.2 * ctrlRoll - 0.7 * (useEkfCtrl ? lastImuGyro_[0] : w.getX()), -1.0, 1.0);
                c[4] = std::clamp(-2.2 * ctrlPitch - 0.7 * (useEkfCtrl ? lastImuGyro_[1] : w.getY()), -1.0, 1.0);
            }

            // Step Stage 3 turbidity + mud resuspension + Stage 4 Boids fish & collisions
            double downThrustNorm = std::max(0.0, c[2]);
            env_.UpdateStep(t, double(dt), px, py, pz, alt, downThrustNorm, 0.04, 0.06, GetOcean());
            effJerlovAtomic_.store(env_.EffectiveJerlov());
            mudIntAtomic_.store(env_.MudIntensity());
            {
                std::lock_guard<std::mutex> lk(stateMutex_);
                activeZoneStr_ = env_.ActiveZoneLabel();
            }

            fish_.UpdateStep(t, double(dt), robot_, lastThrCmd_,
                             g_cmd.lightsOn.load() && lightLevel_ != mola_env::LightLevel::OFF,
                             pz + std::max(0.2, alt), 0.04, 0.06);
            fishNear5Atomic_.store(fish_.FishNear5m());
            fishColsAtomic_.store(fish_.CollisionCount());
            fishPeakNAtomic_.store(fish_.PeakForceN());
            fishBoidsMsAtomic_.store(fish_.AvgStepMs());
            fishBannerAtomic_.store(fish_.IsCollisionBannerVisible(t));
            jammedThrAtomic_.store(fish_.AnyThrusterJammed());

            if (!opts_.saveLogCsv.empty() && t >= nextSaveLogT_)
            {
                nextSaveLogT_ = t + 0.2;
                std::ofstream lfs(opts_.saveLogCsv, std::ios::app);
                if (lfs)
                    lfs << std::fixed << std::setprecision(3)
                        << t << "," << px << "," << py << "," << pz << "," << double(roll) << "," << double(pitch) << "," << double(yaw) << ","
                        << es.x << "," << es.y << "," << es.z << "," << es.yaw << "," << GetAutoState() << ","
                        << planner_.BatteryPct() << "," << planner_.CoveragePct() << "," << ConfirmedDefects() << "\n";
            }

            if ((opts_.demo || opts_.verifyAxes || autoActive || opts_.testFishCollision) && t >= nextLogTime_)
            {
                nextLogTime_ = t + 2.0;
                std::printf("[TELEM] t=%5.1fs state=%-13s s=%5.1f/%4.0fm(%.1f%%) ekfErr=%.2fm bat=%.1f%% det=%d j=%.2f fish5=%d col=%d fps=%.0f\n",
                            t, GetAutoState().c_str(), pipeProgressM_.load(), TotalPipeLength(),
                            TotalPipeLength() > 0.1 ? (100.0 * pipeProgressM_.load() / TotalPipeLength()) : 0.0,
                            ekf_.LastErrorM(), planner_.BatteryPct(), ConfirmedDefects(),
                            env_.EffectiveJerlov(), fish_.FishNear5m(), fish_.CollisionCount(), lastFps_.load());
            }

            // Mode B: Dynamic live dataset recording (e.g. Hard Test with cross-current + harsh grazing light)
            if (!opts_.recordDatasetDir.empty() && segMapBuilt_ && !missionDone_.load() && t >= nextRecordTime_)
            {
                nextRecordTime_ = t + std::max(0.4, opts_.recordEverySec);
                MaybeRecordDynamicFrame(t, px, py, pz, roll, pitch, yaw, vBody, alt);
            }
        }

        double k = g_cmd.stop.load() ? 0.0 : ((autoActive || opts_.testFishCollision) ? 1.0 : (opts_.verifyAxes ? 0.6 : double(g_cmd.throttle.load())));
        for (int i = 0; i < 6; ++i) c[i] *= (i < 3 || i == 5) ? k : 1.0;
        auto u = Allocation::ForceToSetpoint(alloc_.SolveFaultTolerant(c, fish_.ThrusterMaxScale(), healthyThr_),
                                             fish_.ThrusterMaxScale());
        lastThrCmd_ = u;
        for (int i = 0; i < 8; ++i) if (thr_[i]) thr_[i]->SetSetpoint(g_cmd.stop.load() ? 0.0 : u[i]);
    }

    // Save onboard camera raw + annotated CV PNGs + optional SegmentationCamera mask safely from GUI thread
    void SaveLatestCameraSnaps(const std::string& rawPath, const std::string& debugPath, const std::string& segPath = "")
    {
        {
            std::lock_guard<std::mutex> lk(camMutex_);
            if (!lastCamRgb_.empty())
            {
                if (!rawPath.empty())
                    mola_cv::InspectionVision::SaveRawPng(rawPath, lastCamRgb_.data(), lastCamW_, lastCamH_, false);
                if (!debugPath.empty())
                    mola_cv::InspectionVision::SaveAnnotatedFrame(debugPath, lastCamRgb_.data(), lastCamW_, lastCamH_, lastTrack_, lastRawDets_);
            }
        }
        if (!segPath.empty())
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            if (!lastSegRaw_.empty() && segMapBuilt_)
            {
                std::vector<uint8_t> m4, viz;
                mola_ds::DecodeSegmentationMask(lastSegRaw_.data(), lastSegW_, lastSegH_, segIdToClass_, m4, viz);
                mola_cv::InspectionVision::SaveRawPng(segPath, viz.data(), lastSegW_, lastSegH_, false);
            }
        }
    }

    bool IsDatasetCollectorActive() const { return !capturePoses_.empty() || !v2Poses_.empty(); }
    int CollectedCount() const { return collectedImages_.load() + (v2Pool_ ? v2Pool_->WrittenCount() : 0); }

    void FinalizeReports()
    {
        ai_.Shutdown();
        fish_.FlushAll();
        std::printf("[FISH] Boids avg=%.3f ms/step | collisions=%d | csv=%s\n",
                    fish_.AvgStepMs(), fish_.CollisionCount(), fish_.CsvPath().c_str());
        if (useMultiPipe_)
            std::printf("[NAV] Coverage=%.2f / %.2f m (%.1f%%) | EKF RMS=%.3fm max=%.3fm | recoveries=%d closeups=%d\n",
                        planner_.VisitedLengthM(), planner_.TotalNetworkLengthM(), planner_.CoveragePct(),
                        ekf_.RmsErrorM(), ekf_.MaxErrorM(), planner_.RecoveryCount(), planner_.AdaptiveCloseupCount());
        if (opts_.reportDir.empty()) return;
        std::lock_guard<std::mutex> lk(camMutex_);
        vision_.ExportReports(opts_.reportDir, simTime_.load(), pipeProgressM_.load(), TotalPipeLength());
        std::printf("[REPORT] Exported %d confirmed defects (inspected %.1f / %.1f m) -> %s/inspection_report.json\n",
                    vision_.ConfirmedCount(), pipeProgressM_.load(), TotalPipeLength(), opts_.reportDir.c_str());
    }

    int ConfirmedDefects()
    {
        std::lock_guard<std::mutex> lk(camMutex_);
        return vision_.ConfirmedCount();
    }

    std::vector<mola_cv::MergedDefect> SnapshotDefects()
    {
        std::lock_guard<std::mutex> lk(camMutex_);
        return vision_.Defects();
    }

    double TotalPipeLength() const { return useMultiPipe_ ? planner_.TotalNetworkLengthM() : (waypoints_.empty() ? 10.0 : waypoints_.back().s); }

    std::string GetAutoState() const
    {
        std::lock_guard<std::mutex> lk(stateMutex_);
        return autoState_;
    }

    double GetCamConfidence() const { return camConf_.load(); }
    double GetFlsConfidence() const { return flsConf_.load(); }
    bool IsMissionComplete() const { return missionDone_.load(); }

    std::atomic<double> posX_{0}, posY_{0}, depth_{0}, altitude_{0}, heading_{0}, rollDeg_{0}, pitchDeg_{0}, speed_{0}, simTime_{0};
    std::atomic<double> pipeProgressM_{0}, pipeZApprox_{0}, lastFps_{0};
    Robot* robot_ = nullptr;

private:
    void SetAutoState(const std::string& s)
    {
        std::lock_guard<std::mutex> lk(stateMutex_);
        autoState_ = s;
    }

    void LoadWaypoints(const std::string& path)
    {
        if (path.empty() || !std::filesystem::exists(path)) return;
        std::ifstream f(path);
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line))
        {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string tok;
            Waypoint w;
            if (!std::getline(ss, tok, ',')) continue; w.s = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.x = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.y = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.z = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.yaw = std::atof(tok.c_str());
            std::getline(ss, w.tag, ',');
            waypoints_.push_back(w);
        }
    }

    int NearestWaypoint(double x, double y) const
    {
        int best = 0;
        double bestD2 = 1e18;
        for (size_t i = 0; i < waypoints_.size(); ++i)
        {
            double dx = waypoints_[i].x - x, dy = waypoints_[i].y - y;
            double d2 = dx * dx + dy * dy;
            if (d2 < bestD2) { bestD2 = d2; best = int(i); }
        }
        return best;
    }

    static double WrapAngle(double a)
    {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

    void OnCameraFrame(ColorCamera* cam)
    {
        unsigned int w = 0, h = 0;
        cam->GetResolution(w, h);
        const auto* ptr = static_cast<const uint8_t*>(cam->GetImageDataPointer());
        if (!ptr || w == 0 || h == 0) return;

        std::vector<uint8_t> rgb(ptr, ptr + size_t(w) * h * 3);
        std::vector<float> depthCopy;
        {
            std::lock_guard<std::mutex> lk(depthMutex_);
            if (lastDepthW_ == int(w) && lastDepthH_ == int(h) && !lastDepthM_.empty())
                depthCopy = lastDepthM_;
        }
        auto lLvl = static_cast<mola_env::LightLevel>(lightLevelAtomic_.load());
        bool lOn = g_cmd.lightsOn.load() && lLvl != mola_env::LightLevel::OFF;
        if (v2Poses_.empty() && opts_.opticalFx)
            env_.ApplyOpticalPostProcess(rgb.data(), depthCopy.empty() ? nullptr : depthCopy.data(),
                                         int(w), int(h), lOn, lLvl, sunElevAtomic_.load());

        Transform Tcam = cam->GetSensorFrame();
        double hfov = double(cam->GetHorizontalFov());
        double rz = depth_.load(), alt = altitude_.load(), pza = pipeZApprox_.load();
        double navPx = posX_.load(), navPy = posY_.load();
        if (capturePoses_.empty() && v2Poses_.empty() && replayRows_.empty())
        {
            std::lock_guard<std::mutex> lk(navCamMutex_);
            if (navCamValid_)
            {
                Tcam = navCamPose_;
                navPx = navPos_.getX(); navPy = navPos_.getY(); rz = navPos_.getZ();
            }
        }
        double t = simTime_.load();

        std::vector<mola_cv::RawDetection> dets;
        mola_cv::PipeTrackResult track{};
        if (capturePoses_.empty() && v2Poses_.empty())
        {
            int dm = detMode_.load();
            int tm = trkMode_.load();
            std::vector<mola_cv::RawDetection> cDets;
            mola_cv::PipeTrackResult cTrack{};
            if (dm != 1 || tm == 0)
                cTrack = vision_.ProcessCameraFrame(rgb.data(), int(w), int(h), Tcam, hfov, pza, rz, alt, cDets);

            mola_ai::AiOutputs aiOut;
            if ((dm != 0 && ai_.IsDetReady()) || (tm == 1 && ai_.IsSegReady()))
            {
                ai_.SubmitAsync(rgb.data(), int(w), int(h));
                aiOut = ai_.LatestOutputs();
                // Project AI 2D boxes through calibrated camera ray onto targetZ plane
                double fx = (w * 0.5) / std::tan(hfov * M_PI / 360.0);
                double cxImg = w * 0.5, cyImg = h * 0.5;
                double targetZ = (pza > 0.5) ? pza : (rz + std::clamp(alt, 0.5, 2.5));
                btVector3 camPos = Tcam.getOrigin();
                btMatrix3x3 camRot = Tcam.getBasis();
                for (auto& ad : aiOut.dets)
                {
                    double u = 0.5 * (ad.x0 + ad.x1), v = 0.5 * (ad.y0 + ad.y1);
                    btVector3 rc((u - cxImg) / fx, (v - cyImg) / fx, 1.0);
                    rc.normalize();
                    btVector3 rw = camRot * rc;
                    if (rw.getZ() > 0.08)
                    {
                        double dRay = std::clamp((targetZ - camPos.getZ()) / rw.getZ(), 0.5, 4.5);
                        btVector3 hit = camPos + rw * dRay;
                        ad.wx = hit.getX(); ad.wy = hit.getY(); ad.wz = hit.getZ();
                    }
                    else
                    {
                        ad.wx = navPx; ad.wy = navPy; ad.wz = targetZ;
                    }
                }
            }

            track = (tm == 1 && aiOut.hasValidSeg && aiOut.pipeTrack.valid) ? aiOut.pipeTrack : cTrack;
            if (dm == 0) dets = std::move(cDets);
            else if (dm == 1 && aiOut.hasValidDet) dets = std::move(aiOut.dets);
            else if (dm == 2)
            {
                dets = std::move(aiOut.dets);
                dets.insert(dets.end(), cDets.begin(), cDets.end());
            }
            else dets = std::move(cDets);
        }

        {
            std::lock_guard<std::mutex> lk(camMutex_);
            lastCamW_ = int(w); lastCamH_ = int(h);
            lastCamRgb_ = std::move(rgb);
            lastTrack_ = track;
            lastRawDets_ = dets;
        }
        camSeq_.fetch_add(1);
        if (capturePoses_.empty() && v2Poses_.empty())
        {
            camConf_.store(track.valid ? track.confidence : 0.0);
            camCenterNorm_.store(track.centerNorm);
            camAngleRad_.store(track.angleRad);
            if (track.valid) lastCamLockTime_.store(t);
            if (useMultiPipe_)
            {
                for (const auto& d : dets)
                    if (d.conf >= 0.38 && d.conf <= 0.78)
                    {
                        planner_.NotifySuspectDefect(d.conf, d.wx, d.wy, d.wz);
                        break;
                    }
            }
            if (lOn)
            {
                std::lock_guard<std::mutex> lk(camMutex_);
                vision_.UpdateDefectMap(dets, t, lastCamRgb_.data(), int(w), int(h), track, opts_.reportDir);
            }
        }
    }

    void OnSegFrame(SegmentationCamera* s)
    {
        unsigned int w = 0, h = 0;
        s->GetResolution(w, h);
        const auto* raw = static_cast<const uint16_t*>(s->GetImageDataPointer());
        const auto* disp = static_cast<const uint8_t*>(s->GetDisplayDataPointer());
        if (!raw || w == 0 || h == 0) return;
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            lastSegW_ = int(w); lastSegH_ = int(h);
            lastSegRaw_.assign(raw, raw + size_t(w) * h);
            if (disp) lastSegDisp_.assign(disp, disp + size_t(w) * h * 3);
        }
        segSeq_.fetch_add(1);
    }

    void OnDepthFrame(DepthCamera* d)
    {
        unsigned int w = 0, h = 0;
        d->GetResolution(w, h);
        const auto* ptr = static_cast<const float*>(d->GetImageDataPointer());
        if (!ptr || w == 0 || h == 0) return;
        std::lock_guard<std::mutex> lk(depthMutex_);
        lastDepthW_ = int(w); lastDepthH_ = int(h);
        lastDepthM_.assign(ptr, ptr + size_t(w) * h);
        depthSeq_.fetch_add(1);
    }

    static void SaveDepthVizPng(const std::string& path, const std::vector<float>& depthM, int w, int h)
    {
        if (depthM.empty() || w <= 0 || h <= 0) return;
        std::vector<uint8_t> rgb(size_t(w) * h * 3, 0);
        for (int i = 0; i < w * h; ++i)
        {
            float dm = depthM[i];
            if (!std::isfinite(dm) || dm <= 0.05f || dm >= 14.9f) continue;
            float t = std::clamp(1.0f - (dm - 0.35f) / 3.5f, 0.0f, 1.0f); // close = warm bright, far = deep blue
            rgb[i * 3 + 0] = uint8_t(std::clamp(t * 255.0f, 0.0f, 255.0f));
            rgb[i * 3 + 1] = uint8_t(std::clamp(std::sin(t * 3.14159f) * 235.0f, 0.0f, 255.0f));
            rgb[i * 3 + 2] = uint8_t(std::clamp((1.0f - t) * 220.0f + 25.0f, 0.0f, 255.0f));
        }
        mola_cv::InspectionVision::SaveRawPng(path, rgb.data(), w, h, false);
    }

    void BuildSegIdMap()
    {
        std::unordered_map<uint16_t, uint8_t> id2cls;
        std::unordered_map<uint16_t, std::string> id2name;
        int nPipe = 0, nCrack = 0, nCorr = 0;
        for (unsigned i = 0; Entity* e = GetEntity(i); ++i)
        {
            std::string name = e->GetName();
            uint8_t cls = mola_ds::ClassifyEntityName(name);
            auto items = e->Render();
            for (const auto& r : items)
            {
                if (r.objectId < 0) continue;
                uint16_t segId = uint16_t(r.objectId + 1); // matches OpenGLSegmentationCamera.cpp:275
                id2cls[segId] = cls;
                id2name[segId] = name;
                if (cls == 1) ++nPipe;
                else if (cls == 2) ++nCrack;
                else if (cls == 3) ++nCorr;
            }
        }
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            segIdToClass_ = std::move(id2cls);
            segIdToName_ = std::move(id2name);
            segMapBuilt_ = true;
        }
        std::printf("[SEG] Mapped %d entities (pipe=%d, crack=%d, corrosion=%d)\n",
                    int(segIdToName_.size()), nPipe, nCrack, nCorr);
        if (!opts_.collectDatasetDir.empty())
            mola_ds::WriteObjectIdMapJson(opts_.collectDatasetDir + "/object_id_map.json", segIdToName_, segIdToClass_);
        if (!opts_.collectV2Dir.empty())
            mola_ds::WriteObjectIdMapJson(opts_.collectV2Dir + "/object_id_map_" + opts_.v2SceneTag + ".json", segIdToName_, segIdToClass_);
        if (!opts_.recordDatasetDir.empty())
            mola_ds::WriteObjectIdMapJson(opts_.recordDatasetDir + "/object_id_map.json", segIdToName_, segIdToClass_);
    }

    void StepPairedCollector(double t)
    {
        if (capPoseIdx_ >= capturePoses_.size())
        {
            missionDone_.store(true);
            return;
        }
        SetAutoState("COLLECT_S1_S4");
        if (!autoLightsTriggered_)
        {
            autoLightsTriggered_ = true;
            if (opts_.forceLightsOff) lightLevel_ = mola_env::LightLevel::OFF;
            g_cmd.lightsOn.store(!opts_.forceLightsOff && lightLevel_ != mola_env::LightLevel::OFF);
            ApplyLightingState();
        }

        // Pin robot cleanly at current pose (zero drift across S1, S2, S3, S4!)
        const auto& p = capturePoses_[capPoseIdx_];
        Matrix3 basis;
        basis.setEulerZYX(Scalar(p.roll), Scalar(p.pitch), Scalar(p.yaw));
        Transform T(basis, Vector3(Scalar(p.x), Scalar(p.y), Scalar(p.z)));
        if (robot_) robot_->Respawn(this, T);
        posX_.store(p.x); posY_.store(p.y); depth_.store(p.z);
        heading_.store(p.yaw * 180.0 / M_PI);

        if (t < 0.35 || !segMapBuilt_) return;

        if (!capWaiting_)
        {
            double jv = opts_.jerlovList[capJIdx_];
            auto pLvl = opts_.particlesMode.empty()
                            ? (jv < 0.25 ? mola_env::ParticleLevel::LOW
                               : jv < 0.60 ? mola_env::ParticleLevel::MED
                               : jv < 0.88 ? mola_env::ParticleLevel::HIGH
                                           : mola_env::ParticleLevel::STORM)
                            : mola_env::ParseParticleLevel(opts_.particlesMode);
            env_.SetManualOverride(jv, pLvl, "PairedS");
            if (opts_.forceMudTest) env_.ForceTestMudPlume(p.x, p.y, p.z + 0.3, t, 1.0);
            env_.UpdateStep(t, 0.01, p.x, p.y, p.z, opts_.forceMudTest ? 0.45 : 1.15, 0.0, 0.04, 0.06, GetOcean());
            capWaitCamSeq_ = camSeq_.load() + 4; // 4 full camera updates flush PBO + OpenGL water uniform
            capWaitSegSeq_ = segSeq_.load() + 4;
            capWaiting_ = true;
            return;
        }
        if (opts_.forceMudTest)
            env_.UpdateStep(t, 0.01, p.x, p.y, p.z, 0.45, 0.0, 0.04, 0.06, GetOcean());

        bool camReady = camSeq_.load() >= capWaitCamSeq_;
        bool segReady = (capJIdx_ > 0) || (!segCam_) || (segSeq_.load() >= capWaitSegSeq_);
        if (!camReady || !segReady) return;

        SavePairedSample(p, capJIdx_);
        collectedImages_.fetch_add(1);
        capWaiting_ = false;
        capJIdx_++;
        if (capJIdx_ >= opts_.jerlovList.size())
        {
            capJIdx_ = 0;
            capPoseIdx_++;
            if (capPoseIdx_ >= capturePoses_.size())
            {
                std::printf("[DATASET] Completed %d poses x %d Jerlov levels = %d RGB images -> %s\n",
                            int(capturePoses_.size()), int(opts_.jerlovList.size()),
                            collectedImages_.load(), opts_.collectDatasetDir.c_str());
                missionDone_.store(true);
            }
        }
    }

    void StepV2Collector(double t, double dt)
    {
        if (v2Idx_ >= v2Poses_.size())
        {
            if (v2Pool_) v2Pool_->WaitIdleAndShutdown();
            missionDone_.store(true);
            return;
        }
        SetAutoState("COLLECT_V2");
        if (t < 0.25 || !segMapBuilt_) return;
        const auto& p = v2Poses_[v2Idx_];

        if (!v2Waiting_)
        {
            Matrix3 basis;
            basis.setEulerZYX(Scalar(p.roll), Scalar(p.pitch), Scalar(p.yaw));
            Transform T(basis, Vector3(Scalar(p.x), Scalar(p.y), Scalar(p.z)));
            if (robot_) robot_->Respawn(this, T);
            posX_.store(p.x); posY_.store(p.y); depth_.store(p.z);
            heading_.store(p.yaw * 180.0 / M_PI);

            auto wantedLight = mola_env::ParseLightLevel(p.lightLevel);
            if (wantedLight != lightLevel_ || !autoLightsTriggered_)
            {
                autoLightsTriggered_ = true;
                lightLevel_ = wantedLight;
                g_cmd.lightsOn.store(lightLevel_ != mola_env::LightLevel::OFF);
                ApplyLightingState();
            }
            if (GetAtmosphere())
            {
                Scalar az, el;
                GetAtmosphere()->GetSunPosition(az, el);
                if (std::abs(double(el) - p.sunElevDeg) > 0.5)
                {
                    GetAtmosphere()->SetSunPosition(az, Scalar(p.sunElevDeg));
                    sunElevAtomic_.store(p.sunElevDeg);
                }
            }
            auto pLvl = mola_env::ParseParticleLevel(p.particles);
            env_.SetManualOverride(p.jerlov, pLvl, "V2");
            if (p.mudStrength > 0.15)
                env_.ForceTestMudPlume(p.x, p.y, p.z + 0.35, t, p.mudStrength);
            env_.UpdateStep(t, dt, p.x, p.y, p.z, p.mudStrength > 0.15 ? 0.45 : 1.15, 0.0, 0.04, 0.06, GetOcean());
            effJerlovAtomic_.store(env_.EffectiveJerlov());
            mudIntAtomic_.store(env_.MudIntensity());

            if (fish_.ActiveCount() > 0)
            {
                std::array<double, 8> zeroT{};
                fish_.UpdateStep(t, dt, robot_, zeroT, g_cmd.lightsOn.load(), p.z + 1.2, 0.04, 0.06);
            }
            v2WaitCam_ = camSeq_.load() + 4;
            v2WaitSeg_ = segSeq_.load() + 4;
            v2WaitDepth_ = depthSeq_.load() + 4;
            v2Waiting_ = true;
            return;
        }
        if (p.mudStrength > 0.15)
            env_.UpdateStep(t, dt, p.x, p.y, p.z, 0.45, 0.0, 0.04, 0.06, GetOcean());

        if (camSeq_.load() < v2WaitCam_ ||
            (segCam_ && segSeq_.load() < v2WaitSeg_) ||
            (depthCam_ && depthSeq_.load() < v2WaitDepth_))
            return;

        mola_v2::V2FrameJob job;
        job.spec = p;
        job.simTime = t;
        job.effJerlov = env_.EffectiveJerlov();
        job.mudIntensity = env_.MudIntensity();
        job.lightLvl = lightLevel_;
        job.lightsOn = g_cmd.lightsOn.load() && lightLevel_ != mola_env::LightLevel::OFF;
        job.sunElevDeg = sunElevAtomic_.load();
        job.optSnap = env_.Snapshot();
        job.outRoot = opts_.collectV2Dir;
        job.hfovDeg = camera_ ? double(camera_->GetHorizontalFov()) : 90.0;
        if (camera_)
        {
            Transform Tcam = camera_->GetSensorFrame();
            Vector3 cp = Tcam.getOrigin();
            Matrix3 R = Tcam.getBasis();
            job.camPos[0] = cp.x(); job.camPos[1] = cp.y(); job.camPos[2] = cp.z();
            for (int r = 0; r < 3; ++r)
            {
                job.camMat[r * 3 + 0] = R.getRow(r).x();
                job.camMat[r * 3 + 1] = R.getRow(r).y();
                job.camMat[r * 3 + 2] = R.getRow(r).z();
            }
            Scalar cy, cpi, cr;
            R.getEulerZYX(cy, cpi, cr);
            job.camRpyDeg[0] = cr * 180.0 / M_PI;
            job.camRpyDeg[1] = cpi * 180.0 / M_PI;
            job.camRpyDeg[2] = cy * 180.0 / M_PI;
        }
        {
            std::lock_guard<std::mutex> lk(camMutex_);
            job.rgb = lastCamRgb_; job.width = lastCamW_; job.height = lastCamH_;
        }
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            job.segRaw = lastSegRaw_;
        }
        {
            std::lock_guard<std::mutex> lk(depthMutex_);
            job.depthM = lastDepthM_;
        }
        if (v2Pool_ && !job.rgb.empty())
            v2Pool_->Enqueue(std::move(job));

        v2Waiting_ = false;
        ++v2Idx_;
        if (v2Idx_ % 250 == 0 || v2Idx_ >= v2Poses_.size())
        {
            std::printf("[V2-COL] %zu/%zu poses queued (written=%d dupSkip=%d)\n",
                        v2Idx_, v2Poses_.size(),
                        v2Pool_ ? v2Pool_->WrittenCount() : 0,
                        v2Pool_ ? v2Pool_->DupSkipped() : 0);
        }
        if (v2Idx_ >= v2Poses_.size())
        {
            if (v2Pool_) v2Pool_->WaitIdleAndShutdown();
            std::printf("[V2-COL] DONE %zu poses -> %s (written=%d dupSkip=%d)\n",
                        v2Poses_.size(), opts_.collectV2Dir.c_str(),
                        v2Pool_ ? v2Pool_->WrittenCount() : 0,
                        v2Pool_ ? v2Pool_->DupSkipped() : 0);
            missionDone_.store(true);
        }
    }

    void SavePairedSample(const mola_ds::CapturePose& p, size_t jIdx)
    {
        std::vector<uint8_t> rgb, segDisp;
        std::vector<uint16_t> segRaw;
        int cw = 0, ch = 0, sw = 0, sh = 0;
        {
            std::lock_guard<std::mutex> lk(camMutex_);
            rgb = lastCamRgb_; cw = lastCamW_; ch = lastCamH_;
        }
        if (jIdx == 0)
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            segRaw = lastSegRaw_; segDisp = lastSegDisp_; sw = lastSegW_; sh = lastSegH_;
        }
        if (rgb.empty()) return;

        double jv = opts_.jerlovList[jIdx];
        char stag[32];
        std::snprintf(stag, sizeof stag, "S%d_j%02d", int(jIdx) + 1, int(std::round(jv * 100.0)));
        std::string splitDir = opts_.collectDatasetDir + "/" + p.split;
        std::string rgbPath = splitDir + "/images/" + stag + "/" + p.poseId + ".png";
        mola_cv::InspectionVision::SaveRawPng(rgbPath, rgb.data(), cw, ch, false);

        if (jIdx == 0 && !segRaw.empty())
        {
            std::vector<uint8_t> mask4, viz;
            auto st = mola_ds::DecodeSegmentationMask(segRaw.data(), sw, sh, segIdToClass_, mask4, viz);
            mola_cv::InspectionVision::SaveGrayPng(splitDir + "/masks/" + p.poseId + ".png", mask4.data(), sw, sh, false);
            mola_cv::InspectionVision::SaveRawPng(splitDir + "/masks_viz/" + p.poseId + ".png", viz.data(), sw, sh, false);
            if (!segDisp.empty())
                mola_cv::InspectionVision::SaveRawPng(splitDir + "/seg_stonefish/" + p.poseId + ".png", segDisp.data(), sw, sh, false);
            {
                std::lock_guard<std::mutex> lk(depthMutex_);
                if (!lastDepthM_.empty())
                    SaveDepthVizPng(splitDir + "/depth_viz/" + p.poseId + ".png", lastDepthM_, lastDepthW_, lastDepthH_);
            }
            mola_ds::WriteYoloLabels(splitDir + "/labels/" + p.poseId + ".txt", st, sw, sh);

            std::string metaPath = splitDir + "/meta/" + p.poseId + ".json";
            std::filesystem::create_directories(std::filesystem::path(metaPath).parent_path());
            std::ofstream mf(metaPath);
            mf << "{\n"
               << "  \"pose_id\": \"" << p.poseId << "\", \"split\": \"" << p.split << "\",\n"
               << "  \"target_id\": \"" << p.targetId << "\", \"target_type\": \"" << p.targetType << "\", \"view_tag\": \"" << p.viewTag << "\",\n"
               << "  \"pose_ned\": [" << p.x << ", " << p.y << ", " << p.z << ", " << p.roll << ", " << p.pitch << ", " << p.yaw << "],\n"
               << "  \"resolution\": [" << cw << ", " << ch << "], \"hfov_deg\": 90.0,\n"
               << "  \"particles_enabled\": true,\n"
               << "  \"jerlov_levels\": [";
            for (size_t k = 0; k < opts_.jerlovList.size(); ++k)
                mf << opts_.jerlovList[k] << (k + 1 < opts_.jerlovList.size() ? ", " : "");
            mf << "],\n"
               << "  \"pixels\": {\"pipe\": " << st.pipePixels << ", \"crack\": " << st.crackPixels
               << ", \"corrosion\": " << st.corrPixels << ", \"hardware\": " << st.hwPixels
               << ", \"particles\": " << st.particlePixels << "},\n"
               << "  \"particle_occlusion_ratio\": " << (double(st.particlePixels) / std::max(1, st.totalPixels)) << ",\n"
               << "  \"bboxes\": [";
            for (size_t k = 0; k < st.bboxes.size(); ++k)
            {
                const auto& b = st.bboxes[k];
                mf << "{\"class\": \"" << mola_ds::ClassName(uint8_t(b.clsId)) << "\", \"xyxy\": ["
                   << b.x0 << ", " << b.y0 << ", " << b.x1 << ", " << b.y1 << "], \"pixels\": " << b.pixels << "}"
                   << (k + 1 < st.bboxes.size() ? ", " : "");
            }
            mf << "]\n}\n";

            std::printf("[PAIR %02d/%02d] %-8s (%-5s %-9s %-8s) pipe=%6d crack=%5d corr=%5d part=%4d | saving S1..S%d\n",
                        int(capPoseIdx_) + 1, int(capturePoses_.size()), p.poseId.c_str(), p.split.c_str(),
                        p.targetType.c_str(), p.viewTag.c_str(),
                        st.pipePixels, st.crackPixels, st.corrPixels, st.particlePixels, int(opts_.jerlovList.size()));
        }
    }

    void MaybeRecordDynamicFrame(double t, double px, double py, double pz, double roll, double pitch, double yaw,
                                 const Vector3& vBody, double alt)
    {
        std::vector<uint8_t> rgb, segDisp;
        std::vector<uint16_t> segRaw;
        int cw = 0, ch = 0, sw = 0, sh = 0;
        {
            std::lock_guard<std::mutex> lk(camMutex_);
            rgb = lastCamRgb_; cw = lastCamW_; ch = lastCamH_;
        }
        {
            std::lock_guard<std::mutex> lk(segMutex_);
            segRaw = lastSegRaw_; segDisp = lastSegDisp_; sw = lastSegW_; sh = lastSegH_;
        }
        if (rgb.empty() || segRaw.empty()) return;

        int idx = ++dynRecordIdx_;
        char fid[48];
        std::snprintf(fid, sizeof fid, "%s_%03d_t%.1f", opts_.recordSplit.c_str(), idx, t);
        std::string splitDir = opts_.recordDatasetDir + "/" + opts_.recordSplit;

        mola_cv::InspectionVision::SaveRawPng(splitDir + "/images/" + opts_.recordStage + "/" + fid + ".png", rgb.data(), cw, ch, false);
        std::vector<uint8_t> mask4, viz;
        auto st = mola_ds::DecodeSegmentationMask(segRaw.data(), sw, sh, segIdToClass_, mask4, viz);
        mola_cv::InspectionVision::SaveGrayPng(splitDir + "/masks/" + fid + ".png", mask4.data(), sw, sh, false);
        mola_cv::InspectionVision::SaveRawPng(splitDir + "/masks_viz/" + fid + ".png", viz.data(), sw, sh, false);
        if (!segDisp.empty())
            mola_cv::InspectionVision::SaveRawPng(splitDir + "/seg_stonefish/" + fid + ".png", segDisp.data(), sw, sh, false);
        mola_ds::WriteYoloLabels(splitDir + "/labels/" + fid + ".txt", st, sw, sh);

        std::string metaPath = splitDir + "/meta/" + fid + ".json";
        std::filesystem::create_directories(std::filesystem::path(metaPath).parent_path());
        std::ofstream mf(metaPath);
        mf << "{\n"
           << "  \"frame_id\": \"" << fid << "\", \"split\": \"" << opts_.recordSplit << "\", \"stage\": \"" << opts_.recordStage << "\",\n"
           << "  \"sim_time_s\": " << t << ", \"jerlov\": " << (GetOcean() ? double(GetOcean()->GetWaterType()) : 0.90) << ",\n"
           << "  \"pose_ned\": [" << px << ", " << py << ", " << pz << ", " << roll << ", " << pitch << ", " << yaw << "],\n"
           << "  \"vel_body_mps\": [" << vBody.getX() << ", " << vBody.getY() << ", " << vBody.getZ() << "], \"altitude_m\": " << alt << ",\n"
           << "  \"pixels\": {\"pipe\": " << st.pipePixels << ", \"crack\": " << st.crackPixels
           << ", \"corrosion\": " << st.corrPixels << ", \"hardware\": " << st.hwPixels
           << ", \"particles\": " << st.particlePixels << "},\n"
           << "  \"particle_occlusion_ratio\": " << (double(st.particlePixels) / std::max(1, st.totalPixels)) << "\n}\n";

        std::printf("[REC %03d] t=%5.1fs %-18s roll=%+4.1f pitch=%+4.1f pipe=%6d crack=%5d corr=%5d part=%4d\n",
                    idx, t, fid, roll * 180.0 / M_PI, pitch * 180.0 / M_PI,
                    st.pipePixels, st.crackPixels, st.corrPixels, st.particlePixels);
    }

    void OnFlsFrame(FLS* s)
    {
        unsigned int beams = 0, bins = 0;
        s->GetResolution(beams, bins);
        const auto* ptr = static_cast<const uint8_t*>(s->GetImageDataPointer());
        if (!ptr || beams == 0 || bins == 0) return;
        auto res = vision_.ProcessFlsFrame(ptr, int(beams), int(bins), double(s->GetHorizontalFov()),
                                           double(s->GetRangeMin()), double(s->GetRangeMax()));
        flsConf_.store(res.valid ? res.confidence : 0.0);
        flsBearing_.store(res.bearingRad);
        flsMinObs_.store(res.minObsM);
        if (res.valid) lastFlsLockTime_.store(simTime_.load());
    }

    // Autonomous pipeline inspection controller:
    // Priority: 1) Vision camera tracking (TRACK_CAM)
    //           2) FLS sonar bearing tracking (TRACK_FLS)
    //           3) Known pipeline waypoint map fallback (TRACK_MAP - explicitly labeled!)
    void AutoPipelineControl(double t, double px, double py, double pz, double yaw,
                             const Vector3& vBody, const Vector3& vWorld, double alt, double c[6])
    {
        if (!autoLightsTriggered_)
        {
            autoLightsTriggered_ = true;
            if (!opts_.forceLightsOff)
            {
                g_cmd.lightsOn.store(true);
                g_cmd.lightsChanged.store(true);
            }
        }

        // Check end of pipeline
        if (!waypoints_.empty())
        {
            const auto& endWp = waypoints_.back();
            double distEnd = std::hypot(endWp.x - px, endWp.y - py);
            if (distEnd < 2.4 || pipeProgressM_.load() >= TotalPipeLength() - 2.2)
            {
                SetAutoState("END_OF_PIPE");
                missionDone_.store(true);
                // Smooth hover & brake
                c[0] = std::clamp(-1.4 * vBody.getX(), -0.5, 0.5);
                c[1] = std::clamp(-1.4 * vBody.getY(), -0.5, 0.5);
                c[2] = std::clamp(1.6 * ((endWp.z - 1.35) - pz) - 1.1 * vWorld.getZ(), -0.6, 0.6);
                c[5] = 0.0;
                return;
            }
        }

        // Target safe inspection depth: stay ~1.18 m above pipe centerline, never closer than 0.65 m DVL altitude
        double targetZ = pz;
        double wpYaw = yaw, wpLatErr = 0.0;
        bool hasWp = !waypoints_.empty();
        if (hasWp)
        {
            int idx = NearestWaypoint(px, py);
            int lookIdx = std::min(int(waypoints_.size()) - 1, idx + 3);
            const auto& curWp = waypoints_[idx];
            const auto& tgtWp = waypoints_[lookIdx];
            // Safe altitude above pipe centerline (closer CVI range during turbid dataset recording; gently lift over mattresses!)
            double standOff = opts_.recordDatasetDir.empty() ? 1.12 : 0.86;
            targetZ = curWp.z - standOff;
            if (alt > 0.08 && alt < 0.48) targetZ = std::min(targetZ, pz - 0.16);
            double dx = tgtWp.x - px, dy = tgtWp.y - py;
            wpYaw = std::atan2(dy, dx);
            // Cross-track lateral error in body frame (+ = pipe is to robot's right)
            double ex = curWp.x - px, ey = curWp.y - py;
            wpLatErr = -std::sin(yaw) * ex + std::cos(yaw) * ey;
        }
        else
        {
            if (alt > 0.05) targetZ = pz + (alt - 1.10);
        }

        // Initial dive phase only at mission start if spawning high above pipe
        if (t < 8.0 && pz < targetZ - 0.80)
        {
            SetAutoState("DIVE");
            c[0] = 0.18;
            c[2] = std::clamp(1.4 * (targetZ - pz) - 1.0 * vWorld.getZ(), -0.6, 0.65);
            return;
        }

        // Depth/Altitude PID
        c[2] = std::clamp(1.8 * (targetZ - pz) - 1.2 * vWorld.getZ(), -0.65, 0.65);

        // Speed PI/P controller fighting cross-current
        double speedErr = opts_.autoSpeed - vBody.getX();
        double surgeCmd = std::clamp(0.55 + 1.80 * speedErr, 0.08, 1.00);

        double camC = camConf_.load();
        double flsC = flsConf_.load();
        double camAge = t - lastCamLockTime_.load();
        double flsAge = t - lastFlsLockTime_.load();

        // Priority 1: Live Camera Vision Tracking (with corridor guardrail so concrete mattresses never hijack heading!)
        double yawErrWp = hasWp ? WrapAngle(wpYaw - yaw) : 0.0;
        bool camCorridorSafe = !hasWp || (std::fabs(wpLatErr) < 0.70 && std::fabs(yawErrWp) < 0.42);
        if (camC >= 0.35 && camAge < 1.2 && camCorridorSafe)
        {
            SetAutoState("TRACK_CAM");
            double latNorm = camCenterNorm_.load();
            double angErr = camAngleRad_.load();
            camLatFilt_ = 0.65 * camLatFilt_ + 0.35 * latNorm;
            camAngFilt_ = 0.65 * camAngFilt_ + 0.35 * angErr;
            c[1] = std::clamp(0.95 * camLatFilt_ - 0.55 * vBody.getY(), -0.60, 0.60);
            c[5] = std::clamp(1.15 * camAngFilt_ + 0.30 * camLatFilt_, -0.55, 0.55);
            if (std::fabs(camAngFilt_) > 0.25 || std::fabs(camLatFilt_) > 0.45) surgeCmd *= 0.78;
            c[0] = surgeCmd;
        }
        // Priority 2: FLS Sonar Bearing Tracking (e.g. buried mud section or occlusion)
        else if (flsC >= 0.24 && flsAge < 1.8 && (!hasWp || std::fabs(wpLatErr) < 0.85))
        {
            SetAutoState("TRACK_FLS");
            double bear = flsBearing_.load();
            c[5] = std::clamp(0.95 * bear, -0.55, 0.55);
            c[1] = std::clamp(hasWp ? (0.75 * wpLatErr - 0.50 * vBody.getY()) : (-0.50 * vBody.getY()), -0.55, 0.55);
            c[0] = surgeCmd * 0.82;
        }
        // Priority 3: Map Waypoint Fallback (explicitly labeled TRACK_MAP, never disguised as sensor!)
        else if (hasWp)
        {
            SetAutoState("TRACK_MAP");
            double yawErr = WrapAngle(wpYaw - yaw);
            c[5] = std::clamp(1.45 * yawErr, -0.65, 0.65);
            c[1] = std::clamp(0.85 * wpLatErr - 0.55 * vBody.getY(), -0.65, 0.65);
            c[0] = (std::fabs(yawErr) > 0.45) ? 0.15 : surgeCmd * 0.85;
        }
        else
        {
            SetAutoState("LOST");
            c[0] = 0.0;
            c[1] = 0.0;
            c[5] = 0.35 * std::sin(t * 0.8);
        }
    }

    void DemoScript(double t, double c[6])
    {
        if (t < 0.1)
        {
            g_cmd.lightsOn.store(!opts_.forceLightsOff); g_cmd.lightsChanged.store(true);
            g_cmd.depthHold.store(true);
            g_cmd.throttle.store(0.65f);
        }
        if (t < 2.5)       { c[2] = 0.35; }
        else if (t < 15.0) { c[0] = 1.0; }
        else if (t < 19.0) { c[5] = 0.7; }
        else if (t < 25.0) { c[0] = 0.8; c[1] = 0.3; }
    }

    void VerifyAxesScript(double t, double c[6])
    {
        if (t < 0.1)
        {
            g_cmd.lightsOn.store(true); g_cmd.lightsChanged.store(true);
            g_cmd.depthHold.store(false); g_cmd.stabilize.store(true);
        }
        int stage = -1;
        if      (t >= 1.0 && t < 3.5)  { stage = 0; c[0] = 1.0; }
        else if (t >= 5.0 && t < 7.5)  { stage = 1; c[1] = 1.0; }
        else if (t >= 9.0 && t < 11.5) { stage = 2; c[2] = 1.0; }
        else if (t >= 13.0 && t < 15.5){ stage = 3; c[5] = 1.0; }
        if (stage != lastStage_)
        {
            if (lastStage_ >= 0)
            {
                static const char* lbl[4] = {"SURGE(+X)", "SWAY(+Y)", "HEAVE(+Z down)", "YAW(+hdg right)"};
                double dx = posX_.load() - stageStart_[0], dy = posY_.load() - stageStart_[1];
                double dz = depth_.load() - stageStart_[2], dh = heading_.load() - stageStart_[3];
                if (dh > 180.0) dh -= 360.0;
                if (dh < -180.0) dh += 360.0;
                std::printf("[VERIFY] %-16s => dX=%+6.3fm dY=%+6.3fm dZ=%+6.3fm dHdg=%+6.1fdeg (roll=%.1f pitch=%.1f)\n",
                            lbl[lastStage_], dx, dy, dz, dh, rollDeg_.load(), pitchDeg_.load());
            }
            if (stage >= 0)
            {
                stageStart_[0] = posX_.load(); stageStart_[1] = posY_.load();
                stageStart_[2] = depth_.load(); stageStart_[3] = heading_.load();
            }
            lastStage_ = stage;
        }
    }

    template <class T> T* FindActuator(const std::string& suffix)
    {
        for (unsigned i = 0; Actuator* a = GetActuator(i); ++i)
        {
            const std::string& n = a->GetName();
            if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
                return dynamic_cast<T*>(a);
        }
        return nullptr;
    }

    template <class T> T* FindSensor(const std::string& suffix)
    {
        for (unsigned i = 0; Sensor* s = GetSensor(i); ++i)
        {
            const std::string& n = s->GetName();
            if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
                return dynamic_cast<T*>(s);
        }
        return nullptr;
    }

    void ApplyLightingState()
    {
        auto lvl = g_cmd.lightsOn.load() ? lightLevel_ : mola_env::LightLevel::OFF;
        lightLevelAtomic_.store(int(lvl));
        bool hasMultiBank = (allLights_[2] != nullptr);
        std::array<bool, 8> on{};
        double evDelta = 0.0;
        if (lvl == mola_env::LightLevel::LOW)
        {
            if (hasMultiBank) { on[2] = true; on[3] = true; on[4] = true; } // Side grazing + Lo L/R
            else { on[0] = true; }
            evDelta = -0.18;
        }
        else if (lvl == mola_env::LightLevel::MED)
        {
            on[0] = true; on[1] = true; on[2] = true; // Primary L/R + Side grazing
            evDelta = 0.0;
        }
        else if (lvl == mola_env::LightLevel::HIGH)
        {
            on[0] = true; on[1] = true; on[2] = true;
            on[5] = true; on[6] = true; on[7] = true; // All main + Hi banks
            evDelta = 0.35;
        }
        for (int i = 0; i < 8; ++i)
            if (allLights_[i]) allLights_[i]->Switch(on[i]);
        if (camera_)
            camera_->SetExposureCompensation(Scalar(opts_.exposureEv + evDelta));
    }

public:
    std::string GetActiveZoneStr() const
    {
        std::lock_guard<std::mutex> lk(stateMutex_);
        return activeZoneStr_;
    }

    int DetectorModeInt() const { return detMode_.load(); }
    int TrackerModeInt() const { return trkMode_.load(); }
    bool IsMultiPipeActive() const { return useMultiPipe_; }
    bool IsAiReady() const { return ai_.IsDetReady(); }
    mola_nav::EkfState EkfPose() const { return ekf_.State(); }
    std::vector<mola_auto::GraphSegment> NetworkSegments() const { return planner_.Segments(); }
    double BatteryPctVal() const { return batteryAtomic_.load(); }
    double EkfErrM() const { return ekfErrAtomic_.load(); }
    double EkfRmsM() const { return ekfRmsAtomic_.load(); }
    double AvgAiDetMs() const { return ai_.AvgDetMs(); }
    int FaultThrusterIdx() const { return opts_.faultThruster; }

private:

    struct ReplayRow { double t = 0, x = 0, y = 0, z = 0, roll = 0, pitch = 0, yaw = 0; };

    RunOptions opts_;
    int winW_, winH_;
    bool holdInit_ = false;
    Transform camMount_ = Transform::getIdentity(), navCamPose_ = Transform::getIdentity();
    Vector3 navPos_ = Vector3(0, 0, 0);
    bool camMountInit_ = false, navCamValid_ = false;
    std::mutex navCamMutex_;
    double holdDepth_ = 28.5;
    double holdYaw_ = 0.0, holdX_ = 0.0, holdY_ = 0.0;
    bool mudTestTriggered_ = false;
    double nextLogTime_ = 0.0;
    double nextSaveLogT_ = 0.0;
    int lastStage_ = -1;
    double stageStart_[4]{};
    bool autoLightsTriggered_ = false;
    bool useMultiPipe_ = false;
    std::atomic<bool> missionDone_{false};
    std::string activeZoneStr_ = "Spatial Auto";

    mola_env::EnvironmentController env_;
    mola_env::LightLevel lightLevel_ = mola_env::LightLevel::MED;
    mola_fish::FishSchool fish_;
    mola_ai::OnnxEngine ai_;
    mola_nav::UnderwaterEkf ekf_;
    mola_auto::MultiPipePlanner planner_;
    std::array<double, 8> lastThrCmd_{};
    std::array<bool, 8> healthyThr_{};
    std::array<double, 3> lastImuGyro_{}, lastImuAcc_{};
    double ekfAlt_ = 1.1;
    std::vector<ReplayRow> replayRows_;
    size_t rpIdx_ = 0;

public:
    std::atomic<double> effJerlovAtomic_{0.34}, mudIntAtomic_{0.0}, sunElevAtomic_{2.0};
    std::atomic<double> fishPeakNAtomic_{0.0}, fishBoidsMsAtomic_{0.0};
    std::atomic<double> ekfErrAtomic_{0.0}, ekfRmsAtomic_{0.0}, batteryAtomic_{100.0};
    std::atomic<int> fishNear5Atomic_{0}, fishColsAtomic_{0}, jammedThrAtomic_{-1}, lightLevelAtomic_{2};
    std::atomic<int> detMode_{0}, trkMode_{0};
    std::atomic<bool> fishBannerAtomic_{false};

private:

    mutable std::mutex stateMutex_;
    std::string autoState_ = "MANUAL";

    std::mutex camMutex_;
    int lastCamW_ = 0, lastCamH_ = 0;
    std::vector<uint8_t> lastCamRgb_;
    mola_cv::PipeTrackResult lastTrack_;
    std::vector<mola_cv::RawDetection> lastRawDets_;
    mola_cv::InspectionVision vision_;
    std::atomic<uint64_t> camSeq_{0};

    std::mutex segMutex_;
    int lastSegW_ = 0, lastSegH_ = 0;
    std::vector<uint16_t> lastSegRaw_;
    std::vector<uint8_t> lastSegDisp_;
    std::unordered_map<uint16_t, uint8_t> segIdToClass_;
    std::unordered_map<uint16_t, std::string> segIdToName_;
    bool segMapBuilt_ = false;
    std::atomic<uint64_t> segSeq_{0};

    std::mutex depthMutex_;
    int lastDepthW_ = 0, lastDepthH_ = 0;
    std::vector<float> lastDepthM_;
    std::atomic<uint64_t> depthSeq_{0};

    std::vector<mola_v2::V2PoseSpec> v2Poses_;
    std::unique_ptr<mola_v2::AsyncV2WriterPool> v2Pool_;
    size_t v2Idx_ = 0;
    bool v2Waiting_ = false;
    uint64_t v2WaitCam_ = 0, v2WaitSeg_ = 0, v2WaitDepth_ = 0;

    std::vector<mola_ds::CapturePose> capturePoses_;
    size_t capPoseIdx_ = 0, capJIdx_ = 0;
    bool capWaiting_ = false;
    uint64_t capWaitCamSeq_ = 0, capWaitSegSeq_ = 0;
    std::atomic<int> collectedImages_{0};
    double nextRecordTime_ = 2.0;
    int dynRecordIdx_ = 0;

    std::atomic<double> camConf_{0}, camCenterNorm_{0}, camAngleRad_{0}, lastCamLockTime_{-10.0};
    std::atomic<double> flsConf_{0}, flsBearing_{0}, flsMinObs_{99.0}, lastFlsLockTime_{-10.0};
    double camLatFilt_ = 0.0, camAngFilt_ = 0.0;

    std::vector<Waypoint> waypoints_;
    Allocation alloc_;
    std::array<Thruster*, 8> thr_{};
    std::array<Light*, 2> lights_{};
    std::array<Light*, 8> allLights_{};
    std::array<Servo*, 2> servos_{};
    std::array<Light*, 3> beacons_{};
    DVL* dvl_ = nullptr;
    IMU* imu_ = nullptr;
    Pressure* pressure_ = nullptr;
    ColorCamera* camera_ = nullptr;
    SegmentationCamera* segCam_ = nullptr;
    DepthCamera* depthCam_ = nullptr;
    FLS* fls_ = nullptr;
};

// ---------------------------------------------------------------- application: keyboard + HUD + GPU capture
class MolaApp : public GraphicalSimulationApp
{
public:
    MolaApp(std::string data, RenderSettings s, HelperSettings h, std::unique_ptr<MolaManager> sm, RunOptions opts)
        : GraphicalSimulationApp("MOLA AUV - Deep-Sea Pipeline Inspection (Stonefish 1.6)", data, s, h, std::move(sm)),
          opts_(std::move(opts)) {}
    ~MolaApp() { CloseVideoPipe(); }

    void StartSimulation() override
    {
        GraphicalSimulationApp::StartSimulation();
        bool startFree = opts_.freeCam || (opts_.scenario.find("defect_gallery") != std::string::npos);
        Follow(!startFree);
        if (opts_.camZoomScroll != 0.0f && GetTrackball())
            GetTrackball()->MouseScroll(opts_.camZoomScroll);
    }

protected:
    void ProcessInputs() override
    {
        GraphicalSimulationApp::ProcessInputs();
        auto* m = static_cast<MolaManager*>(GetSimulationManager());
        if (!m) return;
        double dtMs = GetDrawingTime();
        if (dtMs > 0.01) m->lastFps_.store(std::min(240.0, 1000.0 / dtMs));

        Uint32 nowMs = SDL_GetTicks();
        float dtSec = (lastTickMs_ == 0) ? 0.016f : std::clamp(float(nowMs - lastTickMs_) * 0.001f, 0.001f, 0.05f);
        lastTickMs_ = nowMs;

        if (OpenGLTrackball* tb = GetTrackball())
        {
            if (tb->IsEnabled())
            {
                int mx = 0, my = 0;
                Uint32 btns = SDL_GetMouseState(&mx, &my);
                bool leftOnly = (btns & SDL_BUTTON(SDL_BUTTON_LEFT)) != 0 &&
                                (btns & (SDL_BUTTON(SDL_BUTTON_RIGHT) | SDL_BUTTON(SDL_BUTTON_MIDDLE))) == 0;
                if (leftOnly && !leftDragActive_ && !(GetGui() && GetGui()->IsAnyActive()))
                {
                    GLfloat xPos = GLfloat(mx - GetWindowWidth() / 2.f) / GLfloat(GetWindowHeight() / 2.f);
                    GLfloat yPos = -GLfloat(my - GetWindowHeight() / 2.f) / GLfloat(GetWindowHeight() / 2.f);
                    tb->MouseDown(xPos, yPos, false);
                    leftDragActive_ = true;
                }
                else if (leftOnly && leftDragActive_)
                {
                    GLfloat xPos = GLfloat(mx - GetWindowWidth() / 2.f) / GLfloat(GetWindowHeight() / 2.f);
                    GLfloat yPos = -GLfloat(my - GetWindowHeight() / 2.f) / GLfloat(GetWindowHeight() / 2.f);
                    tb->MouseMove(xPos, yPos);
                }
                else if (!leftOnly && leftDragActive_)
                {
                    tb->MouseUp();
                    leftDragActive_ = false;
                }

                if (!following_)
                {
                    const Uint8* k = SDL_GetKeyboardState(nullptr);
                    auto ax = [&](SDL_Scancode p1, SDL_Scancode p2, SDL_Scancode n1, SDL_Scancode n2) {
                        return float((k[p1] || k[p2]) ? 1 : 0) - float((k[n1] || k[n2]) ? 1 : 0);
                    };
                    float fwdIn = ax(SDL_SCANCODE_W, SDL_SCANCODE_UP, SDL_SCANCODE_S, SDL_SCANCODE_DOWN);
                    float rightIn = ax(SDL_SCANCODE_D, SDL_SCANCODE_RIGHT, SDL_SCANCODE_A, SDL_SCANCODE_LEFT);
                    float upIn = float((k[SDL_SCANCODE_R] || k[SDL_SCANCODE_E] || k[SDL_SCANCODE_SPACE]) ? 1 : 0)
                               - float((k[SDL_SCANCODE_F] || k[SDL_SCANCODE_Q] || k[SDL_SCANCODE_C]) ? 1 : 0);
                    if (fwdIn != 0.f || rightIn != 0.f || upIn != 0.f)
                    {
                        bool fast = (k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]) != 0;
                        float speed = fast ? 19.25f : 5.5f;
                        glm::vec3 fwd = tb->GetLookingDirection();
                        glm::vec3 up = tb->GetUpDirection();
                        glm::vec3 right = glm::cross(fwd, up);
                        if (glm::length(right) > 1e-4f) right = glm::normalize(right);
                        glm::vec3 worldUp(0.f, 0.f, -1.f);
                        glm::vec3 dir = fwd * fwdIn + right * rightIn + worldUp * upIn;
                        if (glm::length(dir) > 1e-4f) dir = glm::normalize(dir);
                        tb->MoveCenter(dir * (speed * dtSec));
                    }
                }
            }
        }

        if (m->IsDatasetCollectorActive() && m->IsMissionComplete())
        {
            StopSimulation();
            Quit();
            return;
        }
        if ((opts_.exitAfterSec > 0.0 && m->simTime_.load() >= opts_.exitAfterSec) ||
            (opts_.autoStart && (opts_.exitAfterSec > 0.0 || !opts_.recordDatasetDir.empty()) && m->IsMissionComplete() && !doneHoldStarted_))
        {
            if (m->IsMissionComplete() && !doneHoldStarted_)
            {
                doneHoldStarted_ = true;
                doneExitAt_ = m->simTime_.load() + 1.5;
            }
        }
        bool shouldExit = (opts_.exitAfterSec > 0.0 && m->simTime_.load() >= opts_.exitAfterSec) ||
                          (doneHoldStarted_ && m->simTime_.load() >= doneExitAt_);
        if (shouldExit)
        {
            CloseVideoPipe();
            m->FinalizeReports();
            StopSimulation();
            Quit();
        }
    }

    void KeyDown(SDL_Event* e) override
    {
        const SDL_Keycode sym = e->key.keysym.sym;
        if (!following_ && (sym == SDLK_c || sym == SDLK_SPACE || sym == SDLK_q || sym == SDLK_e ||
                            sym == SDLK_w || sym == SDLK_s || sym == SDLK_a || sym == SDLK_d ||
                            sym == SDLK_r || sym == SDLK_f ||
                            sym == SDLK_UP || sym == SDLK_DOWN || sym == SDLK_LEFT || sym == SDLK_RIGHT))
        {
            UpdateAxes();
            return;
        }
        if (sym == SDLK_i || sym == SDLK_k)
        {
            float delta = (sym == SDLK_i) ? 0.08f : -0.08f;
            g_cmd.lightTilt.store(std::clamp(g_cmd.lightTilt.load() + delta, 0.0f, float(M_PI * 0.5)));
            g_cmd.tiltChanged.store(true);
            return;
        }
        if (e->key.repeat) { if (!IsRobotKey(sym)) GraphicalSimulationApp::KeyDown(e); return; }
        switch (sym)
        {
            case SDLK_m:
                g_cmd.autoMode.store(!g_cmd.autoMode.load());
                if (g_cmd.autoMode.load()) { g_cmd.lightsOn.store(true); g_cmd.lightsChanged.store(true); }
                break;
            case SDLK_l: g_cmd.lightsOn.store(!g_cmd.lightsOn.load()); g_cmd.lightsChanged.store(true); break;
            case SDLK_b: g_cmd.cycleLightReq.store(true); break;
            case SDLK_j: g_cmd.cycleDetReq.store(true); break;
            case SDLK_g: g_cmd.depthHold.store(!g_cmd.depthHold.load()); break;
            case SDLK_t: g_cmd.stabilize.store(!g_cmd.stabilize.load()); break;
            case SDLK_x: g_cmd.stop.store(!g_cmd.stop.load()); break;
            case SDLK_v: Follow(!following_); break;
            case SDLK_o: g_cmd.showPip.store(!g_cmd.showPip.load()); g_cmd.pipChanged.store(true); break;
            case SDLK_p: g_cmd.showSegPip.store(!g_cmd.showSegPip.load()); g_cmd.pipChanged.store(true); break;
            case SDLK_n: g_cmd.manualSnapReq.store(true); break;
            case SDLK_1: g_cmd.reqPreset.store(1); break;
            case SDLK_2: g_cmd.reqPreset.store(2); break;
            case SDLK_3: g_cmd.reqPreset.store(3); break;
            case SDLK_4: g_cmd.reqPreset.store(4); break;
            case SDLK_5:
                brightSun_ = !brightSun_;
                g_cmd.reqSunElev.store(brightSun_ ? 50.0f : 2.0f);
                break;
            case SDLK_EQUALS: case SDLK_KP_PLUS:  g_cmd.throttle.store(std::min(1.0f, g_cmd.throttle.load() + 0.1f)); break;
            case SDLK_MINUS:  case SDLK_KP_MINUS: g_cmd.throttle.store(std::max(0.1f, g_cmd.throttle.load() - 0.1f)); break;
            default:
                if (!IsRobotKey(sym)) GraphicalSimulationApp::KeyDown(e);
                break;
        }
        UpdateAxes();
    }

    void KeyUp(SDL_Event* e) override { UpdateAxes(); }

    void DoHUD() override
    {
        auto* m = static_cast<MolaManager*>(GetSimulationManager());
        GraphicalSimulationApp::DoHUD();
        IMGUI* gui = GetGui();
        GLfloat x = 10.f, y = GLfloat(GetWindowHeight()) - 365.f;
        gui->DoPanel(x, y, 485.f, 330.f);
        char buf[240];
        auto line = [&](int i, const char* t) { gui->DoLabel(x + 10.f, y + 16.f + 19.f * i, t); };
        std::snprintf(buf, sizeof buf, "Che do: %s | Tien do: %.1f / %.0f m | Loi: %d | Anh: %d",
                      m->GetAutoState().c_str(), m->pipeProgressM_.load(), m->TotalPipeLength(),
                      m->ConfirmedDefects(), m->CollectedCount());
        line(0, buf);
        std::snprintf(buf, sizeof buf, "Sau %.2fm | Day %.2fm | Huong %.0fdeg | Vx %.2fm/s | Roll %.1f",
                      m->depth_.load(), m->altitude_.load(), m->heading_.load(), m->speed_.load(), m->rollDeg_.load());
        line(1, buf);
        std::snprintf(buf, sizeof buf, "Toa do X=%.1f Y=%.1f | Cam %.0f%% | EKF err=%.2fm (RMS %.2f)",
                      m->posX_.load(), m->posY_.load(), m->GetCamConfidence() * 100.0,
                      m->EkfErrM(), m->EkfRmsM());
        line(2, buf);
        const char* lstr = mola_env::LightLevelStr(static_cast<mola_env::LightLevel>(m->lightLevelAtomic_.load()));
        const int dm = m->DetectorModeInt();
        const char* dstr = dm == 0 ? "Classic" : dm == 1 ? "AI-ONNX" : "Both";
        std::snprintf(buf, sizeof buf, "Ga %.0f%% | Den %s | AI: %s (%.1fms) | Pin %.0f%% | Thr %s",
                      g_cmd.throttle.load() * 100.f, lstr, dstr, m->AvgAiDetMs(), m->BatteryPctVal(),
                      m->FaultThrusterIdx() >= 0 ? "7/8 FAULT" : "8/8 OK");
        line(3, buf);
        std::snprintf(buf, sizeof buf, "Nuoc: %s | Jerlov %.2f | Bun %.0f%%",
                      m->GetActiveZoneStr().c_str(), m->effJerlovAtomic_.load(), m->mudIntAtomic_.load() * 100.0);
        line(4, buf);
        std::snprintf(buf, sizeof buf, "Ca <5m: %d | Va cham: %d (Max %.0f N) | Boids %.2fms",
                      m->fishNear5Atomic_.load(), m->fishColsAtomic_.load(), m->fishPeakNAtomic_.load(),
                      m->fishBoidsMsAtomic_.load());
        line(5, buf);
        int jt = m->jammedThrAtomic_.load();
        bool colBlink = m->fishBannerAtomic_.load() && (int(m->simTime_.load() * 6.0) % 2 == 0);
        if (colBlink || jt >= 0)
        {
            std::snprintf(buf, sizeof buf, "!! %s%s !!",
                          colBlink ? "CA VA CHAM ROBOT  " : "",
                          jt >= 0 ? "KET THRUSTER (50%)" : "");
            line(6, buf);
        }
        if (following_)
        {
            line(8, "M: MANUAL <-> AUTO  |  V: BAY TU DO  |  J: doi AI/Classic");
            line(9, "Lai AUV: W/S tien-lui | A/D xoay | Q/E ngang | R/F len-xuong");
        }
        else
        {
            line(8, "BAY TU DO: WASD/Mui ten bay | Space/R len | F/C xuong | V ve AUV");
            line(9, "Giu Shift nhanh x3.5 | Keo chuot xoay | Cuon zoom | M bat Auto");
        }
        line(10, "L den  B muc sang  I/K nghieng  +/- ga  G giu sau  X dung");
        line(11, "1 Trong | 2 Duc vua | 3 Duc nang | 4 Bao bun | 5 Mat troi | N chup");
        std::snprintf(buf, sizeof buf, "Camera: %s | PiP(O/P): %s (%s) | FPS: %.0f",
                      following_ ? "BAM ROBOT" : "BAY TU DO",
                      g_cmd.showPip.load() ? "BAT" : "tat",
                      g_cmd.showSegPip.load() ? "Cam+Seg" : "Cam",
                      m->lastFps_.load());
        line(13, buf);

        // Right-bottom 2D Pipeline Network Mini-Map + Coverage & Battery bars
        if (m && (m->IsMultiPipeActive() || m->TotalPipeLength() > 50.0) && GetWindowWidth() >= 1100 && GetWindowHeight() >= 760)
        {
            GLfloat mx = GLfloat(GetWindowWidth()) - 392.f;
            GLfloat my = GLfloat(GetWindowHeight()) - 308.f;
            gui->DoPanel(mx, my, 382.f, 298.f);
            double covFrac = std::clamp(m->pipeProgressM_.load() / std::max(1.0, m->TotalPipeLength()), 0.0, 1.0);
            double batFrac = std::clamp(m->BatteryPctVal() / 100.0, 0.0, 1.0);
            gui->DoProgressBar(mx + 12.f, my + 18.f, 358.f, Scalar(covFrac), "Bao phu mang ong (%)");
            gui->DoProgressBar(mx + 12.f, my + 52.f, 358.f, Scalar(batFrac), "Pin Li-ion (%)");

            constexpr int MW = 36, MH = 9;
            char grid[MH][MW + 1];
            uint8_t cls[MH][MW]{}; // 0=empty, 1=unvisited(.), 2=visited(#), 3=defect(*), 4=auv(@)
            for (int r = 0; r < MH; ++r) { std::memset(grid[r], ' ', MW); grid[r][MW] = '\0'; }
            auto toCol = [&](double wx) { return std::clamp(int((wx + 5.0) / 172.0 * (MW - 1)), 0, MW - 1); };
            auto toRow = [&](double wy) { return std::clamp(int((34.0 - wy) / 68.0 * (MH - 1)), 0, MH - 1); };
            for (const auto& s : m->NetworkSegments())
            {
                int c = toCol(0.5 * (s.x0 + s.x1)), r = toRow(0.5 * (s.y0 + s.y1));
                if (s.visited) { grid[r][c] = '#'; cls[r][c] = std::max<uint8_t>(cls[r][c], 2); }
                else           { if (grid[r][c] == ' ') grid[r][c] = '.'; if (cls[r][c] == 0) cls[r][c] = 1; }
            }
            for (const auto& d : m->SnapshotDefects())
            {
                if (d.hits < 2) continue;
                int c = toCol(d.wx), r = toRow(d.wy);
                grid[r][c] = '*'; cls[r][c] = 3;
            }
            auto ep = m->EkfPose();
            int ac = toCol(ep.x), ar = toRow(ep.y);
            grid[ar][ac] = '@'; cls[ar][ac] = 4;

            gui->DoLabel(mx + 12.f, my + 90.f, "MINI-MAP 2D (#:da tham  .:chua  *:loi  @:AUV)", glm::vec4(0.82f, 0.94f, 1.f, 1.f), 0.85f);
            for (int r = 0; r < MH; ++r)
                gui->DoLabel(mx + 14.f, my + 112.f + 19.f * r, grid[r], glm::vec4(0.35f, 0.95f, 0.60f, 1.f), 0.95f);
        }

        glFlush();
        if (m)
        {
            MaybeCaptureGpuSnapshots(m);
            MaybeRecordVideoFrame(m);
        }
    }

private:
    void CaptureMainViewportPng(const std::string& path)
    {
        int w = GetWindowWidth(), h = GetWindowHeight();
        if (w <= 0 || h <= 0) return;
        std::vector<uint8_t> pixels(size_t(w) * h * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
        mola_cv::InspectionVision::SaveRawPng(path, pixels.data(), w, h, true);
    }

    void MaybeCaptureGpuSnapshots(MolaManager* m)
    {
        double t = m->simTime_.load();
        if (nextSnapIdx_ < opts_.snapTimes.size() && t >= opts_.snapTimes[nextSnapIdx_])
        {
            std::string dir = opts_.snapDir.empty() ? "." : opts_.snapDir;
            char base[128];
            std::snprintf(base, sizeof base, "%s/%s_%02d_t%.0f", dir.c_str(), opts_.snapPrefix.c_str(),
                          int(nextSnapIdx_) + 1, t);
            CaptureMainViewportPng(std::string(base) + "_view.png");
            m->SaveLatestCameraSnaps(std::string(base) + "_cam.png", std::string(base) + "_cv.png", std::string(base) + "_seg.png");
            std::printf("[SNAP] Saved %s_{view,cam,cv,seg}.png at t=%.2fs (FPS=%.0f)\n",
                        base, t, m->lastFps_.load());
            ++nextSnapIdx_;
        }
        if (g_cmd.manualSnapReq.exchange(false))
        {
            std::string dir = opts_.snapDir.empty() ? "docs/screenshots" : opts_.snapDir;
            char base[128];
            std::snprintf(base, sizeof base, "%s/manual_t%.1f", dir.c_str(), t);
            CaptureMainViewportPng(std::string(base) + "_view.png");
            m->SaveLatestCameraSnaps(std::string(base) + "_cam.png", std::string(base) + "_cv.png", std::string(base) + "_seg.png");
            std::printf("[SNAP] Manual snapshot saved: %s_{view,cam,cv,seg}.png\n", base);
        }
    }

    void MaybeRecordVideoFrame(MolaManager* m)
    {
        if (opts_.recordVideoMp4.empty()) return;
        double t = m->simTime_.load();
        if (t < nextVideoT_) return;
        nextVideoT_ = t + 0.04;
        int w = GetWindowWidth(), h = GetWindowHeight();
        if (w <= 0 || h <= 0) return;
        if (!videoPipe_)
        {
            auto parent = std::filesystem::path(opts_.recordVideoMp4).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            std::string ffmpeg;
            if (const char* envFf = std::getenv("MOLA_FFMPEG"); envFf && envFf[0] != '\0')
                ffmpeg = envFf;
            else
                ffmpeg = "ffmpeg";

            bool ffmpegReady = false;
            if (ffmpeg.find('/') != std::string::npos || ffmpeg.find('\\') != std::string::npos)
            {
                ffmpegReady = std::filesystem::exists(ffmpeg);
            }
            else
            {
#ifdef _WIN32
                ffmpegReady = (std::system("where ffmpeg >nul 2>&1") == 0);
#else
                ffmpegReady = (std::system("command -v ffmpeg >/dev/null 2>&1") == 0);
#endif
            }
            if (!ffmpegReady)
            {
                std::fprintf(stderr, "[VIDEO] Warning: ffmpeg not found (%s). Install ffmpeg in PATH or set MOLA_FFMPEG; video recording disabled.\n",
                             ffmpeg.c_str());
                opts_.recordVideoMp4.clear();
                return;
            }
            char cmd[1024];
            std::snprintf(cmd, sizeof cmd,
                          "\"%s\" -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r 25 -i - "
                          "-vf vflip -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p \"%s\"",
                          ffmpeg.c_str(), w, h, opts_.recordVideoMp4.c_str());
#ifdef _WIN32
            videoPipe_ = _popen(cmd, "wb");
#else
            videoPipe_ = popen(cmd, "w");
#endif
            if (!videoPipe_)
            {
                std::fprintf(stderr, "[VIDEO] Warning: failed to start ffmpeg (%s); video recording disabled.\n",
                             ffmpeg.c_str());
                opts_.recordVideoMp4.clear();
                return;
            }
        }
        videoBuf_.resize(size_t(w) * h * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, videoBuf_.data());
        std::fwrite(videoBuf_.data(), 1, videoBuf_.size(), videoPipe_);
    }

    void CloseVideoPipe()
    {
        if (videoPipe_)
        {
            std::fflush(videoPipe_);
#ifdef _WIN32
            _pclose(videoPipe_);
#else
            pclose(videoPipe_);
#endif
            videoPipe_ = nullptr;
            std::printf("[VIDEO] Saved recorded MP4 -> %s\n", opts_.recordVideoMp4.c_str());
        }
    }

    static bool IsRobotKey(SDL_Keycode k)
    {
        switch (k)
        {
            case SDLK_w: case SDLK_s: case SDLK_a: case SDLK_d: case SDLK_q: case SDLK_e:
            case SDLK_r: case SDLK_f: case SDLK_c: case SDLK_SPACE:
            case SDLK_i: case SDLK_k: case SDLK_o: case SDLK_p:
            case SDLK_m: case SDLK_n: case SDLK_b: case SDLK_j: case SDLK_l:
            case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4: case SDLK_5:
            case SDLK_UP: case SDLK_DOWN: case SDLK_LEFT: case SDLK_RIGHT:
                return true;
            default: return false;
        }
    }

    static void UpdateAxes()
    {
        if (g_cmd.freeCam.load())
        {
            g_cmd.surge.store(0.f);
            g_cmd.yaw.store(0.f);
            g_cmd.sway.store(0.f);
            g_cmd.heave.store(0.f);
            return;
        }
        const Uint8* k = SDL_GetKeyboardState(nullptr);
        auto ax = [&](SDL_Scancode p1, SDL_Scancode p2, SDL_Scancode n1, SDL_Scancode n2) {
            return float((k[p1] || k[p2]) ? 1 : 0) - float((k[n1] || k[n2]) ? 1 : 0);
        };
        g_cmd.surge.store(ax(SDL_SCANCODE_W, SDL_SCANCODE_UP, SDL_SCANCODE_S, SDL_SCANCODE_DOWN));
        g_cmd.yaw.store  (ax(SDL_SCANCODE_D, SDL_SCANCODE_RIGHT, SDL_SCANCODE_A, SDL_SCANCODE_LEFT));
        g_cmd.sway.store (ax(SDL_SCANCODE_E, SDL_SCANCODE_E, SDL_SCANCODE_Q, SDL_SCANCODE_Q));
        g_cmd.heave.store(ax(SDL_SCANCODE_F, SDL_SCANCODE_F, SDL_SCANCODE_R, SDL_SCANCODE_R));
    }

    void Follow(bool on)
    {
        auto* m = static_cast<MolaManager*>(GetSimulationManager());
        OpenGLTrackball* tb = GetTrackball();
        if (!tb || !m || !m->robot_) return;
        if (!on && !camSnapped_)
        {
            tb->GlueToMoving(m->robot_->GetBaseLink());
            tb->UpdateCenterPos();
            tb->UpdateTransform();
        }
        camSnapped_ = true;
        tb->GlueToMoving(on ? m->robot_->GetBaseLink() : nullptr);
        following_ = on;
        g_cmd.freeCam.store(!on);
        UpdateAxes();
    }

    RunOptions opts_;
    bool following_ = false;
    bool camSnapped_ = false;
    bool brightSun_ = false;
    Uint32 lastTickMs_ = 0;
    bool leftDragActive_ = false;
    size_t nextSnapIdx_ = 0;
    bool doneHoldStarted_ = false;
    double doneExitAt_ = 0.0;
    FILE* videoPipe_ = nullptr;
    double nextVideoT_ = 0.0;
    std::vector<uint8_t> videoBuf_;
};

int main(int argc, const char* argv[])
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2)
    {
        std::printf("Usage: %s <mola_auv_sim dir> [scenario.scn] [low|medium|high] [options]\n"
                    "Options: --auto --demo --verify-axes --lights-off --lights-on --no-pip\n"
                    "         --jerlov <0..1> --sun-elev <deg> --speed <mps> --exit-after <sec>\n"
                    "         --waypoints <csv> --report-dir <dir> --snap-dir <dir> --snap-prefix <p> --snap-at <t1,t2>\n",
                    argv[0]);
        return 1;
    }
    RunOptions opts;
    opts.pkgDir = argv[1];
    opts.scenario = argc > 2 && argv[2][0] != '-' ? argv[2] : opts.pkgDir + "/scenarios/pipeline_inspection.scn";
    opts.quality  = argc > 3 && argv[3][0] != '-' ? argv[3] : "high";

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--demo") opts.demo = true;
        else if (a == "--verify-axes") opts.verifyAxes = true;
        else if (a == "--auto") opts.autoStart = true;
        else if (a == "--lights-off") opts.forceLightsOff = true;
        else if (a == "--lights-on") opts.forceLightsOn = true;
        else if (a == "--no-pip") g_cmd.showPip.store(false);
        else if (a == "--seg-pip") g_cmd.showSegPip.store(true);
        else if (a == "--jerlov" && i + 1 < argc) opts.initJerlov = std::atof(argv[++i]);
        else if (a == "--sun-elev" && i + 1 < argc) opts.initSunElev = std::atof(argv[++i]);
        else if (a == "--exposure" && i + 1 < argc) opts.exposureEv = std::atof(argv[++i]);
        else if (a == "--speed" && i + 1 < argc) opts.autoSpeed = std::atof(argv[++i]);
        else if (a == "--exit-after" && i + 1 < argc) opts.exitAfterSec = std::atof(argv[++i]);
        else if (a == "--cam-zoom" && i + 1 < argc) opts.camZoomScroll = float(std::atof(argv[++i]));
        else if (a == "--waypoints" && i + 1 < argc) opts.waypointsCsv = argv[++i];
        else if (a == "--report-dir" && i + 1 < argc) opts.reportDir = argv[++i];
        else if (a == "--snap-dir" && i + 1 < argc) opts.snapDir = argv[++i];
        else if (a == "--snap-prefix" && i + 1 < argc) opts.snapPrefix = argv[++i];
        else if (a == "--collect-dataset" && i + 1 < argc) opts.collectDatasetDir = argv[++i];
        else if (a == "--poses" && i + 1 < argc) opts.posesCsv = argv[++i];
        else if (a == "--jerlov-list" && i + 1 < argc)
        {
            opts.jerlovList.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) opts.jerlovList.push_back(std::atof(tok.c_str()));
        }
        else if (a == "--record-dataset" && i + 1 < argc) opts.recordDatasetDir = argv[++i];
        else if (a == "--record-split" && i + 1 < argc) opts.recordSplit = argv[++i];
        else if (a == "--record-stage" && i + 1 < argc) opts.recordStage = argv[++i];
        else if (a == "--record-every" && i + 1 < argc) opts.recordEverySec = std::atof(argv[++i]);
        else if (a == "--particles" && i + 1 < argc) opts.particlesMode = argv[++i];
        else if (a == "--light-level" && i + 1 < argc) opts.lightLevelStr = argv[++i];
        else if (a == "--turbidity-zones" && i + 1 < argc) opts.turbidityZonesPath = argv[++i];
        else if (a == "--force-mud-test") opts.forceMudTest = true;
        else if (a == "--no-optical-fx") opts.opticalFx = false;
        else if (a == "--fish" && i + 1 < argc) { opts.fishCount = std::atoi(argv[++i]); opts.fishCountSet = true; }
        else if (a == "--vivid") opts.vivid = true;
        else if (a == "--tex-compress" && i + 1 < argc) opts.texCompress = std::clamp(std::atoi(argv[++i]), 0, 2);
        else if (a == "--tex-max" && i + 1 < argc) opts.texMax = std::max(0, std::atoi(argv[++i]));
        else if (a == "--tex-lazy" && i + 1 < argc) opts.texLazy = std::atoi(argv[++i]) ? 1 : 0;
        else if (a == "--tex-dedup" && i + 1 < argc) opts.texDedup = std::atoi(argv[++i]) ? 1 : 0;
        else if (a == "--window" && i + 1 < argc)
        {
            int w = 0, h = 0;
            if (std::sscanf(argv[++i], "%dx%d", &w, &h) == 2 && w >= 640 && h >= 360) { opts.winW = w; opts.winH = h; }
            else std::printf("[WARN] --window expects WxH with at least 640x360, ignored\n");
        }
        else if (a == "--fish-aggression" && i + 1 < argc) opts.fishAggression = std::atof(argv[++i]);
        else if (a == "--fish-seed" && i + 1 < argc) opts.fishSeed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--no-fish") opts.noFish = true;
        else if (a == "--test-fish-collision") opts.testFishCollision = true;
        else if (a == "--collect-v2" && i + 1 < argc) opts.collectV2Dir = argv[++i];
        else if (a == "--v2-poses" && i + 1 < argc) opts.v2PosesCsv = argv[++i];
        else if (a == "--v2-scene-tag" && i + 1 < argc) opts.v2SceneTag = argv[++i];
        else if (a == "--detector" && i + 1 < argc) opts.detectorModeStr = argv[++i];
        else if (a == "--pipe-tracker" && i + 1 < argc) opts.pipeTrackerModeStr = argv[++i];
        else if (a == "--onnx-det" && i + 1 < argc) opts.onnxDetPath = argv[++i];
        else if (a == "--onnx-seg" && i + 1 < argc) opts.onnxSegPath = argv[++i];
        else if (a == "--replay-images" && i + 1 < argc) opts.replayImagesPath = argv[++i];
        else if (a == "--eval-out" && i + 1 < argc) opts.evalOutJson = argv[++i];
        else if (a == "--nav" && i + 1 < argc) opts.navMode = argv[++i];
        else if (a == "--fault-thruster" && i + 1 < argc) opts.faultThruster = std::atoi(argv[++i]);
        else if (a == "--battery-test") opts.batteryTest = true;
        else if (a == "--rt-factor" && i + 1 < argc) opts.rtFactor = std::atof(argv[++i]);
        else if (a == "--import-defects" && i + 1 < argc) opts.importDefectsPath = argv[++i];
        else if (a == "--import-route" && i + 1 < argc) opts.importRoutePath = argv[++i];
        else if (a == "--save-log" && i + 1 < argc) opts.saveLogCsv = argv[++i];
        else if (a == "--replay-log" && i + 1 < argc) opts.replayLogCsv = argv[++i];
        else if (a == "--record-video" && i + 1 < argc) opts.recordVideoMp4 = argv[++i];
        else if (a == "--free-cam") opts.freeCam = true;
        else if (a == "--snap-at" && i + 1 < argc)
        {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) opts.snapTimes.push_back(std::atof(tok.c_str()));
            std::sort(opts.snapTimes.begin(), opts.snapTimes.end());
        }
    }

    if (!opts.replayImagesPath.empty())
        return RunOfflineReplayBenchmark(opts);

    if (opts.autoStart) g_cmd.autoMode.store(true);
    if (opts.forceLightsOff) { g_cmd.lightsOn.store(false); g_cmd.lightsChanged.store(true); }
    else if (opts.forceLightsOn || opts.autoStart) { g_cmd.lightsOn.store(true); g_cmd.lightsChanged.store(true); }
    if (!opts.collectV2Dir.empty()) g_cmd.showPip.store(false);

    // "minimal" = preset for weak / low-VRAM GPUs: small window, no shadows/AO/SSR/AA, fewer fish.
    // The onboard camera, FLS and physics are unchanged, so autonomy and AI behave the same.
    const bool minimal = opts.quality == "minimal";
    if (minimal && !opts.fishCountSet) opts.fishCount = 60;
    // GPU texture VRAM options (read by OpenGLContent): defaults preserve original behaviour on high/medium/low.
    {
        auto setEnv = [](const char* k, const std::string& v) {
#ifdef _WIN32
            _putenv_s(k, v.c_str());
#else
            setenv(k, v.c_str(), 1);
#endif
        };
        const int tc = opts.texCompress >= 0 ? opts.texCompress : (minimal ? 1 : 0);
        const int tm = opts.texMax >= 0 ? opts.texMax : (minimal ? 1024 : 0);
        const int tl = opts.texLazy >= 0 ? opts.texLazy : (minimal ? 1 : 0);
        const int td = opts.texDedup >= 0 ? opts.texDedup : (minimal ? 1 : 0);
        if (opts.vivid)
        {
            // Read by OpenGLOcean::SetWaterType. Showcase only (NOT physical): never collect datasets with it.
            setEnv("STONEFISH_ABSORPTION_SCALE", "0.10 0.55 1.0");
            std::printf("[GFX] --vivid: water absorption scaled by (0.10 0.55 1.0), not physical\n");
        }
        setEnv("STONEFISH_TEX_COMPRESS", std::to_string(tc));
        setEnv("STONEFISH_TEX_MAX", std::to_string(tm));
        setEnv("STONEFISH_TEX_LAZY", std::to_string(tl));
        setEnv("STONEFISH_TEX_DEDUP", std::to_string(td));
        if (tc > 0 || tm > 0 || tl > 0 || td > 0)
            std::printf("[GFX] Texture opts: compress=%d max=%d lazy=%d dedup=%d\n", tc, tm, tl, td);
    }
    RenderSettings s;
    s.windowW = opts.collectV2Dir.empty() ? (minimal ? 1024 : 1600) : 800;
    s.windowH = opts.collectV2Dir.empty() ? (minimal ? 576 : 900) : 450;
    if (opts.winW > 0 && opts.collectV2Dir.empty()) { s.windowW = opts.winW; s.windowH = opts.winH; }
    RenderQuality q = (opts.quality == "low" || minimal) ? RenderQuality::LOW : opts.quality == "medium" ? RenderQuality::MEDIUM : RenderQuality::HIGH;
    if (!opts.collectV2Dir.empty())
    {
        s.shadows = RenderQuality::MEDIUM;
        s.ao = RenderQuality::DISABLED;
        s.atmosphere = RenderQuality::MEDIUM;
        s.ocean = RenderQuality::HIGH;
        s.aa = RenderQuality::MEDIUM;
        s.ssr = RenderQuality::DISABLED;
    }
    else
    {
        s.shadows = q; s.ao = opts.quality == "low" ? RenderQuality::DISABLED : q; s.atmosphere = q; s.ocean = q; s.aa = q;
        s.ssr = opts.quality == "low" ? RenderQuality::DISABLED : q;
        if (minimal) s.shadows = s.ao = s.aa = s.ssr = RenderQuality::DISABLED;
    }
    s.verticalSync = opts.collectV2Dir.empty();

    HelperSettings h;
    h.showFluidDynamics = h.showCoordSys = h.showBulletDebugInfo = false;
    h.showSensors = h.showActuators = h.showForces = false;

    auto sm = std::make_unique<MolaManager>(Scalar(100), opts, s.windowW, s.windowH);
    sm->SetRealtimeFactor(opts.collectV2Dir.empty() ? opts.rtFactor : 2.5);
    MolaApp app(opts.pkgDir + "/data/", s, h, std::move(sm), opts);
    app.Run();
    return 0;
}
