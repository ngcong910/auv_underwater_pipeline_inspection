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
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using namespace sf;
using tinyxml2::XMLElement;
using tinyxml2::XMLNode;

// ---------------------------------------------------------------- shared command & runtime config
struct Command
{
    std::atomic<float> surge{0}, sway{0}, heave{0}, yaw{0};
    std::atomic<float> throttle{0.55f};
    std::atomic<float> lightTilt{0.0f};
    std::atomic<bool> depthHold{true}, stabilize{true}, stop{false};
    std::atomic<bool> lightsOn{true}, lightsChanged{true};
    std::atomic<bool> tiltChanged{true};
    std::atomic<bool> showPip{true}, pipChanged{true};
    std::atomic<bool> showSegPip{false};
    std::atomic<bool> autoMode{false};
    std::atomic<float> reqJerlov{-1.0f};
    std::atomic<float> reqSunElev{-999.0f};
    std::atomic<bool> manualSnapReq{false};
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
    double autoSpeed = 0.42;
    double exitAfterSec = 0.0;
    float camZoomScroll = 0.0f;
};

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
    }

    void BuildScenario() override
    {
        MolaParser parser(this, "..", opts_.pkgDir + "/data");
        if (!parser.Parse(opts_.scenario))
            cError("Scenario parse failed: %s", opts_.scenario.c_str());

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
        servos_[0] = FindActuator<Servo>("Servo_LightL");
        servos_[1] = FindActuator<Servo>("Servo_LightR");

        beacons_[0] = FindActuator<Light>("Beacon_PLET_Green");
        beacons_[1] = FindActuator<Light>("Beacon_ValveSkid_Amber");
        beacons_[2] = FindActuator<Light>("Beacon_End_Red");

        dvl_ = FindSensor<DVL>("dvl");
        camera_ = FindSensor<ColorCamera>("camera");
        segCam_ = FindSensor<SegmentationCamera>("seg_camera");
        depthCam_ = FindSensor<DepthCamera>("depth_camera");
        fls_ = FindSensor<FLS>("FLS");

        if (camera_)
        {
            camera_->SetExposureCompensation(Scalar(opts_.exposureEv));
            camera_->InstallNewDataHandler([this](ColorCamera* cam) { OnCameraFrame(cam); });
        }
        if (segCam_)
        {
            segCam_->InstallNewDataHandler([this](SegmentationCamera* s) { OnSegFrame(s); });
        }
        if (depthCam_)
        {
            depthCam_->InstallNewDataHandler([this](DepthCamera* d) { OnDepthFrame(d); });
        }
        if (fls_)
        {
            fls_->InstallNewDataHandler([this](FLS* s) { OnFlsFrame(s); });
        }

        ApplyPipLayout(g_cmd.showPip.load());

        int foundThr = 0; for (auto* t : thr_) foundThr += t != nullptr;
        int foundBcn = 0; for (auto* b : beacons_) foundBcn += b != nullptr;
        cInfo("[MOLA-SIM] robot=%s thrusters=%d/8 lights=%d/2 beacons=%d/3 cam=%s seg=%s depth=%s fls=%s dvl=%s wpts=%d poses=%d",
              robot_ ? "ok" : "MISSING", foundThr,
              int(lights_[0] != nullptr) + int(lights_[1] != nullptr), foundBcn,
              camera_ ? "ok" : "no", segCam_ ? "ok" : "no", depthCam_ ? "ok" : "no",
              fls_ ? "ok" : "no", dvl_ ? "ok" : "no", int(waypoints_.size()), int(capturePoses_.size()));
        SetCallSimulationStepCompleted(true);
    }

    void ApplyPipLayout(bool show)
    {
        const unsigned camW = 360;
        const unsigned x = winW_ > int(camW + 20) ? unsigned(winW_ - camW - 15) : 10u;
        const bool segOn = show && g_cmd.showSegPip.load();
        if (camera_) camera_->SetDisplayOnScreen(show, x, 82, 0.30f);
        if (segCam_) segCam_->SetDisplayOnScreen(segOn, x, 332, 0.30f);
        if (fls_)    fls_->SetDisplayOnScreen(show && !segOn, x, 332, 0.40f);
    }

    void SimulationStepCompleted(Scalar dt) override
    {
        const double t = simTime_.load() + dt;
        simTime_.store(t);

        // Apply interactive environment requests
        float rj = g_cmd.reqJerlov.exchange(-1.0f);
        if (rj >= 0.0f && GetOcean()) GetOcean()->SetWaterType(Scalar(rj));
        float rs = g_cmd.reqSunElev.exchange(-999.0f);
        if (rs > -100.0f && GetAtmosphere())
        {
            Scalar az, el;
            GetAtmosphere()->GetSunPosition(az, el);
            GetAtmosphere()->SetSunPosition(az, Scalar(rs));
        }

        // Apply spotlight switch & tilt
        if (g_cmd.lightsChanged.exchange(false))
            for (auto* l : lights_) if (l) l->Switch(g_cmd.lightsOn.load());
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

        SolidEntity* base = robot_ ? robot_->GetBaseLink() : nullptr;
        double c[6] = {g_cmd.surge.load(), g_cmd.sway.load(), g_cmd.heave.load(), 0, 0, g_cmd.yaw.load()};
        bool autoActive = g_cmd.autoMode.load() && !opts_.verifyAxes && !opts_.demo;

        if (base)
        {
            // Body origin frame (+X forward, +Y right, +Z down)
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

            if (!holdInit_) { holdDepth_ = pz; holdInit_ = true; }

            // Track progress along pipeline if waypoints loaded
            double nearS = 0.0, pipeZ = pz + 1.2;
            if (!waypoints_.empty())
            {
                int idx = NearestWaypoint(px, py);
                nearS = waypoints_[idx].s;
                pipeZ = waypoints_[idx].z - 0.25;
                pipeProgressM_.store(std::max(pipeProgressM_.load(), nearS));
                pipeZApprox_.store(pipeZ);
            }

            if (opts_.verifyAxes) VerifyAxesScript(t, c);
            else if (opts_.demo)  DemoScript(t, c);
            else if (autoActive)  AutoPipelineControl(t, px, py, pz, yaw, vBody, vWorld, alt, c);
            else
            {
                SetAutoState("MANUAL");
                if (g_cmd.depthHold.load())
                {
                    if (std::fabs(c[2]) > 0.01) holdDepth_ = pz;
                    else c[2] = std::clamp(1.6 * (holdDepth_ - pz) - 1.1 * vWorld.getZ(), -1.0, 1.0);
                }
                else holdDepth_ = pz;
            }

            // Roll/Pitch stabilization (always active when stabilize is ON or in AUTO)
            if (g_cmd.stabilize.load() || autoActive)
            {
                c[3] = std::clamp(-2.2 * roll - 0.7 * w.getX(), -1.0, 1.0);
                c[4] = std::clamp(-2.2 * pitch - 0.7 * w.getY(), -1.0, 1.0);
            }

            if ((opts_.demo || opts_.verifyAxes || autoActive) && t >= nextLogTime_)
            {
                nextLogTime_ = t + 2.0;
                std::printf("[TELEM] t=%5.1fs state=%-11s s=%5.1f/%4.0fm pos=(%6.2f,%6.2f,%5.2f) alt=%.2f hdg=%6.1f vx=%4.2f dets=%d fps=%.0f\n",
                            t, GetAutoState().c_str(), pipeProgressM_.load(), TotalPipeLength(),
                            px, py, pz, alt, heading_.load(), vBody.getX(), ConfirmedDefects(), lastFps_.load());
            }

            // Mode B: Dynamic live dataset recording (e.g. Hard Test with cross-current + harsh grazing light)
            if (!opts_.recordDatasetDir.empty() && segMapBuilt_ && !missionDone_.load() && t >= nextRecordTime_)
            {
                nextRecordTime_ = t + std::max(0.4, opts_.recordEverySec);
                MaybeRecordDynamicFrame(t, px, py, pz, roll, pitch, yaw, vBody, alt);
            }
        }

        double k = g_cmd.stop.load() ? 0.0 : (autoActive ? 1.0 : (opts_.verifyAxes ? 0.6 : double(g_cmd.throttle.load())));
        for (int i = 0; i < 6; ++i) c[i] *= (i < 3 || i == 5) ? k : 1.0;
        auto u = alloc_.Solve(c);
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

    bool IsDatasetCollectorActive() const { return !capturePoses_.empty(); }
    int CollectedCount() const { return collectedImages_.load(); }

    void FinalizeReports()
    {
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

    double TotalPipeLength() const { return waypoints_.empty() ? 10.0 : waypoints_.back().s; }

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

        Transform Tcam = cam->GetSensorFrame();
        double hfov = double(cam->GetHorizontalFov());
        double rz = depth_.load(), alt = altitude_.load(), pza = pipeZApprox_.load();
        double t = simTime_.load();

        std::vector<mola_cv::RawDetection> dets;
        mola_cv::PipeTrackResult track;
        if (capturePoses_.empty())
            track = vision_.ProcessCameraFrame(ptr, int(w), int(h), Tcam, hfov, pza, rz, alt, dets);

        {
            std::lock_guard<std::mutex> lk(camMutex_);
            lastCamW_ = int(w); lastCamH_ = int(h);
            lastCamRgb_.assign(ptr, ptr + size_t(w) * h * 3);
            lastTrack_ = track;
            lastRawDets_ = dets;
        }
        camSeq_.fetch_add(1);
        if (capturePoses_.empty())
        {
            camConf_.store(track.valid ? track.confidence : 0.0);
            camCenterNorm_.store(track.centerNorm);
            camAngleRad_.store(track.angleRad);
            if (track.valid) lastCamLockTime_.store(t);
            if (g_cmd.lightsOn.load())
                vision_.UpdateDefectMap(dets, t, ptr, int(w), int(h), track, opts_.reportDir);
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
            g_cmd.lightsOn.store(!opts_.forceLightsOff);
            for (auto* l : lights_) if (l) l->Switch(!opts_.forceLightsOff);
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
            if (GetOcean()) GetOcean()->SetWaterType(Scalar(jv));
            capWaitCamSeq_ = camSeq_.load() + 4; // 4 full camera updates flush PBO + OpenGL water uniform
            capWaitSegSeq_ = segSeq_.load() + 4;
            capWaiting_ = true;
            return;
        }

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

    RunOptions opts_;
    int winW_, winH_;
    bool holdInit_ = false;
    double holdDepth_ = 28.5;
    double nextLogTime_ = 0.0;
    int lastStage_ = -1;
    double stageStart_[4]{};
    bool autoLightsTriggered_ = false;
    std::atomic<bool> missionDone_{false};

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

    std::vector<mola_ds::CapturePose> capturePoses_;
    size_t capPoseIdx_ = 0, capJIdx_ = 0;
    bool capWaiting_ = false;
    uint64_t capWaitCamSeq_ = 0, capWaitSegSeq_ = 0;
    std::atomic<int> collectedImages_{0};
    double nextRecordTime_ = 2.0;
    int dynRecordIdx_ = 0;

    std::atomic<double> camConf_{0}, camCenterNorm_{0}, camAngleRad_{0}, lastCamLockTime_{-10.0};
    std::atomic<double> flsConf_{0}, flsBearing_{0}, lastFlsLockTime_{-10.0};
    double camLatFilt_ = 0.0, camAngFilt_ = 0.0;

    std::vector<Waypoint> waypoints_;
    Allocation alloc_;
    std::array<Thruster*, 8> thr_{};
    std::array<Light*, 2> lights_{};
    std::array<Servo*, 2> servos_{};
    std::array<Light*, 3> beacons_{};
    DVL* dvl_ = nullptr;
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

    void StartSimulation() override
    {
        GraphicalSimulationApp::StartSimulation();
        Follow(true);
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
            m->FinalizeReports();
            StopSimulation();
            Quit();
        }
    }

    void KeyDown(SDL_Event* e) override
    {
        const SDL_Keycode sym = e->key.keysym.sym;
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
            case SDLK_g: g_cmd.depthHold.store(!g_cmd.depthHold.load()); break;
            case SDLK_t: g_cmd.stabilize.store(!g_cmd.stabilize.load()); break;
            case SDLK_x: g_cmd.stop.store(!g_cmd.stop.load()); break;
            case SDLK_v: Follow(!following_); break;
            case SDLK_o: g_cmd.showPip.store(!g_cmd.showPip.load()); g_cmd.pipChanged.store(true); break;
            case SDLK_p: g_cmd.showSegPip.store(!g_cmd.showSegPip.load()); g_cmd.pipChanged.store(true); break;
            case SDLK_n: g_cmd.manualSnapReq.store(true); break;
            case SDLK_1: g_cmd.reqJerlov.store(0.15f); break;
            case SDLK_2: g_cmd.reqJerlov.store(0.45f); break;
            case SDLK_3: g_cmd.reqJerlov.store(0.75f); break;
            case SDLK_4: g_cmd.reqJerlov.store(0.90f); break;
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
        // Capture clean 3D viewport (+ PiP) from OpenGL GL_BACK before HUD overlay, plus onboard robot camera PNGs!
        if (m) MaybeCaptureGpuSnapshots(m);

        GraphicalSimulationApp::DoHUD();
        IMGUI* gui = GetGui();
        GLfloat x = 10.f, y = GLfloat(GetWindowHeight()) - 315.f;
        gui->DoPanel(x, y, 440.f, 275.f);
        char buf[200];
        auto line = [&](int i, const char* t) { gui->DoLabel(x + 10.f, y + 16.f + 19.f * i, t); };
        std::snprintf(buf, sizeof buf, "Che do: %s | Tien do: %.1f / %.0f m | Loi: %d | Anh: %d",
                      m->GetAutoState().c_str(), m->pipeProgressM_.load(), m->TotalPipeLength(),
                      m->ConfirmedDefects(), m->CollectedCount());
        line(0, buf);
        std::snprintf(buf, sizeof buf, "Sau %.2fm | Day %.2fm | Huong %.0fdeg | Vx %.2fm/s",
                      m->depth_.load(), m->altitude_.load(), m->heading_.load(), m->speed_.load());
        line(1, buf);
        std::snprintf(buf, sizeof buf, "Toa do X=%.1f Y=%.1f | CamLock %.0f%% | FLS %.0f%%",
                      m->posX_.load(), m->posY_.load(), m->GetCamConfidence() * 100.0, m->GetFlsConfidence() * 100.0);
        line(2, buf);
        std::snprintf(buf, sizeof buf, "Ga %.0f%% | Den %s | Giu sau %s | Can bang %s%s",
                      g_cmd.throttle.load() * 100.f,
                      g_cmd.lightsOn.load() ? "BAT" : "tat",
                      g_cmd.depthHold.load() ? "BAT" : "tat",
                      g_cmd.stabilize.load() ? "BAT" : "tat",
                      g_cmd.stop.load() ? " | DUNG" : "");
        line(3, buf);
        line(5, "M: MANUAL <-> AUTO  |  W/S A/D Q/E R/F lai 6-DOF");
        line(6, "L den  I/K nghieng den  +/- ga  G giu sau  X dung");
        line(7, "1/2/3/4: Jerlov S1(0.15) S2(0.45) S3(0.75) S4(0.90)");
        line(8, "5: sang/toi mat troi  |  P: PiP SegCam <-> FLS");
        line(9, "V camera theo robot  O bat/tat PiP  N chup  Esc thoat");
        std::snprintf(buf, sizeof buf, "Camera: %s | PiP: %s (%s) | FPS: %.0f",
                      following_ ? "theo robot" : "tu do",
                      g_cmd.showPip.load() ? "BAT" : "tat",
                      g_cmd.showSegPip.load() ? "Cam+Seg" : "Cam+FLS",
                      m->lastFps_.load());
        line(11, buf);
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

    static bool IsRobotKey(SDL_Keycode k)
    {
        switch (k)
        {
            case SDLK_w: case SDLK_s: case SDLK_a: case SDLK_d: case SDLK_q: case SDLK_e:
            case SDLK_r: case SDLK_f: case SDLK_i: case SDLK_k: case SDLK_o: case SDLK_p:
            case SDLK_m: case SDLK_n: case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4: case SDLK_5:
            case SDLK_UP: case SDLK_DOWN: case SDLK_LEFT: case SDLK_RIGHT:
                return true;
            default: return false;
        }
    }

    static void UpdateAxes()
    {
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
        if (!tb || !m->robot_) return;
        tb->GlueToMoving(on ? m->robot_->GetBaseLink() : nullptr);
        following_ = on;
    }

    RunOptions opts_;
    bool following_ = false;
    bool brightSun_ = false;
    size_t nextSnapIdx_ = 0;
    bool doneHoldStarted_ = false;
    double doneExitAt_ = 0.0;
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
        else if (a == "--snap-at" && i + 1 < argc)
        {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) opts.snapTimes.push_back(std::atof(tok.c_str()));
            std::sort(opts.snapTimes.begin(), opts.snapTimes.end());
        }
    }

    if (opts.autoStart) g_cmd.autoMode.store(true);
    if (opts.forceLightsOff) { g_cmd.lightsOn.store(false); g_cmd.lightsChanged.store(true); }
    else if (opts.forceLightsOn || opts.autoStart) { g_cmd.lightsOn.store(true); g_cmd.lightsChanged.store(true); }

    RenderSettings s;
    s.windowW = 1600;
    s.windowH = 900;
    RenderQuality q = opts.quality == "low" ? RenderQuality::LOW : opts.quality == "medium" ? RenderQuality::MEDIUM : RenderQuality::HIGH;
    s.shadows = q; s.ao = opts.quality == "low" ? RenderQuality::DISABLED : q; s.atmosphere = q; s.ocean = q; s.aa = q;
    s.ssr = opts.quality == "low" ? RenderQuality::DISABLED : q;
    s.verticalSync = true;

    HelperSettings h;
    h.showFluidDynamics = h.showCoordSys = h.showBulletDebugInfo = false;
    h.showSensors = h.showActuators = h.showForces = false;

    auto sm = std::make_unique<MolaManager>(Scalar(100), opts, s.windowW, s.windowH);
    sm->SetRealtimeFactor(1.0);
    MolaApp app(opts.pkgDir + "/data/", s, h, std::move(sm), opts);
    app.Run();
    return 0;
}
