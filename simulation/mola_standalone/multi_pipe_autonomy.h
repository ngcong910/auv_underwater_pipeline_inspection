#pragma once
// Stage 5.2 Multi-Pipe Graph Autonomy, VFH Avoidance, Adaptive Inspection,
// Collision Recovery, Thruster-Fault Support, and 20% Battery RTH.

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace mola_auto
{

struct GraphSegment
{
    std::string pipeId;
    int segIdx = 0;
    double x0 = 0, y0 = 0, z0 = 29.7;
    double x1 = 0, y1 = 0, z1 = 29.7;
    double lengthM = 3.0;
    bool visited = false;
};

struct TourWaypoint
{
    double s = 0, x = 0, y = 0, z = 29.5, yaw = 0;
    std::string tag;
};

struct AutoStepOutput
{
    std::string stateLabel = "TRACK_MAP";
    double cmd[6]{}; // surge, sway, heave, roll_sp, pitch_sp, yaw_rate
    bool captureCloseupReq = false;
};

class MultiPipePlanner
{
public:
    bool LoadNetworkJson(const std::string& jsonPath)
    {
        std::ifstream ifs(jsonPath);
        if (!ifs) return false;
        std::ostringstream ss; ss << ifs.rdbuf();
        std::string txt = ss.str();

        segs_.clear();
        totalNetLenM_ = 0.0;
        size_t pipesRoot = txt.find("\"pipes\"");
        if (pipesRoot == std::string::npos) pipesRoot = 0;
        for (const std::string pid : {"main", "branch_t", "branch_y"})
        {
            size_t pk = txt.find("\"pipe_id\": \"" + pid + "\"", pipesRoot);
            if (pk == std::string::npos) pk = txt.find("\"" + pid + "\":", pipesRoot);
            if (pk == std::string::npos) continue;
            size_t sk = txt.find("\"segments\"", pk);
            if (sk == std::string::npos) continue;
            size_t arrStart = txt.find('[', sk);
            if (arrStart == std::string::npos) continue;
            int depth = 1;
            size_t arrEnd = arrStart + 1;
            while (arrEnd < txt.size() && depth > 0)
            {
                if (txt[arrEnd] == '[') ++depth;
                else if (txt[arrEnd] == ']') --depth;
                ++arrEnd;
            }
            size_t pos = arrStart + 1;
            int idx = 0;
            // Scan segment objects strictly inside this branch's segments array
            while (true)
            {
                size_t ps = txt.find("\"p_start\"", pos);
                if (ps == std::string::npos || ps >= arrEnd) break;
                auto readV = [&](size_t s0, double& x, double& y, double& z) -> bool {
                    size_t b = txt.find('[', s0), e = txt.find(']', s0);
                    if (b == std::string::npos || e == std::string::npos || e <= b) return false;
                    std::string sub = txt.substr(b + 1, e - b - 1);
                    for (char& c : sub) if (c == ',') c = ' ';
                    std::istringstream iss(sub);
                    return bool(iss >> x >> y >> z);
                };
                GraphSegment g;
                g.pipeId = pid;
                g.segIdx = idx++;
                if (!readV(ps, g.x0, g.y0, g.z0)) break;
                size_t pe = txt.find("\"p_end\"", ps);
                if (pe == std::string::npos || !readV(pe, g.x1, g.y1, g.z1)) break;
                g.lengthM = std::sqrt(std::pow(g.x1 - g.x0, 2) + std::pow(g.y1 - g.y0, 2) + std::pow(g.z1 - g.z0, 2));
                totalNetLenM_ += g.lengthM;
                segs_.push_back(g);
                pos = pe + 10;
            }
        }
        return !segs_.empty();
    }

    void SetTour(const std::vector<TourWaypoint>& wps)
    {
        wps_ = wps;
        curWpIdx_ = 0;
        maxTourS_ = wps.empty() ? 10.0 : wps.back().s;
    }

    bool LoadTourCsv(const std::string& path)
    {
        std::ifstream f(path);
        if (!f) return false;
        std::vector<TourWaypoint> wps;
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line))
        {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string tok;
            TourWaypoint w;
            if (!std::getline(ss, tok, ',')) continue; w.s = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.x = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.y = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.z = std::atof(tok.c_str());
            if (!std::getline(ss, tok, ',')) continue; w.yaw = std::atof(tok.c_str());
            std::getline(ss, w.tag, ',');
            wps.push_back(w);
        }
        if (wps.empty()) return false;
        SetTour(wps);
        return true;
    }

    int LoadRevisitDefectsJson(const std::string& jsonPath)
    {
        std::ifstream ifs(jsonPath);
        if (!ifs) return 0;
        std::ostringstream ss; ss << ifs.rdbuf();
        std::string txt = ss.str();
        std::vector<TourWaypoint> rev;
        size_t pos = 0;
        double lastS = wps_.empty() ? 0.0 : wps_.back().s;
        while ((pos = txt.find("\"position_ned\"", pos)) != std::string::npos)
        {
            size_t b = txt.find('[', pos), e = txt.find(']', pos);
            if (b == std::string::npos || e == std::string::npos || e <= b) break;
            std::string sub = txt.substr(b + 1, e - b - 1);
            for (char& c : sub) if (c == ',') c = ' ';
            double x = 0, y = 0, z = 29.7;
            std::istringstream iss(sub);
            if (iss >> x >> y >> z)
            {
                lastS += 5.0;
                rev.push_back({lastS, x, y, z, 0.0, "revisit"});
            }
            pos = e + 1;
            if (rev.size() >= 12) break;
        }
        if (!rev.empty())
            SetTour(rev);
        return int(rev.size());
    }

    void SetHomePose(double x, double y, double z)
    {
        homeX_ = x; homeY_ = y; homeZ_ = z; homeSet_ = true;
    }

    void SetBatteryDrainScale(double scale) { battDrainScale_ = std::max(0.0, scale); }
    void ForceInitialBatteryPct(double pct) { batteryPct_ = std::clamp(pct, 5.0, 100.0); }

    void NotifyFishImpact(double rollDeg, double latErrM)
    {
        if (std::abs(rollDeg) > 2.8 || latErrM > 0.75)
        {
            if (!inRecovery_) ++recoveryCount_;
            inRecovery_ = true;
            recoveryUntilSimT_ = lastT_ + 3.2;
        }
    }

    void NotifySuspectDefect(double conf, double x, double y, double z)
    {
        if (conf >= 0.38 && conf <= 0.78 && !closeUpActive_ && (lastT_ - lastCloseUpT_ > 9.0))
        {
            closeUpActive_ = true;
            closeUpStartT_ = lastT_;
            closeUpX_ = x; closeUpY_ = y; closeUpZ_ = z;
            ++adaptiveCloseupCount_;
        }
    }

    // Measure real physical coverage on robot ground-truth position separately from EKF control
    void UpdatePhysicalCoverage(double px, double py, double pz)
    {
        if (lastPosInit_)
            distanceTraveledM_ += std::sqrt(std::pow(px - prevX_, 2) + std::pow(py - prevY_, 2) + std::pow(pz - prevZ_, 2));
        prevX_ = px; prevY_ = py; prevZ_ = pz; lastPosInit_ = true;

        double vis = 0.0;
        for (auto& g : segs_)
        {
            if (!g.visited)
            {
                double mx = 0.5 * (g.x0 + g.x1), my = 0.5 * (g.y0 + g.y1);
                if (std::hypot(px - mx, py - my) <= 2.4) g.visited = true;
            }
            if (g.visited) vis += g.lengthM;
        }
        visitedNetLenM_ = vis;
    }

    // Main 100 Hz intelligent navigation step using EKF pose (never GT!) + Camera + FLS VFH
    AutoStepOutput StepControl(
        double t, double dt, double estX, double estY, double estZ, double estYaw, double rollDeg,
        double vxBody, double vyBody, double vzWorld, double altM,
        double camConf, double camLatNorm, double camAngleRad, double camAge,
        double flsConf, double flsBearingRad, double flsMinObsM, double flsAge,
        double effJerlov, double mudIntensity, double baseSpeedMps,
        const std::array<double, 8>& lastThrCmd)
    {
        lastT_ = t;
        if (!homeSet_) SetHomePose(estX, estY, estZ);

        // Simulated Li-ion battery drain proportional to thruster power draw
        double powerDraw = 0.12;
        for (double u : lastThrCmd) powerDraw += u * u * 0.25;
        batteryPct_ = std::max(0.0, batteryPct_ - dt * 0.045 * powerDraw * battDrainScale_);

        AutoStepOutput out{};

        // 1) Low battery (< 20%): trigger Return-To-Home
        if (batteryPct_ <= 20.0)
        {
            rthActive_ = true;
            out.stateLabel = "RTH_LOW_BATT";
            double dx = homeX_ - estX, dy = homeY_ - estY;
            double distHome = std::hypot(dx, dy);
            if (distHome < 1.8)
            {
                out.stateLabel = "RTH_ARRIVED";
                out.cmd[0] = std::clamp(-1.2 * vxBody, -0.4, 0.4);
                out.cmd[1] = std::clamp(-1.2 * vyBody, -0.4, 0.4);
                out.cmd[2] = std::clamp(1.5 * ((homeZ_ - 0.5) - estZ) - 1.0 * vzWorld, -0.5, 0.5);
                return out;
            }
            double tgtYaw = std::atan2(dy, dx);
            double yErr = WrapRad(tgtYaw - estYaw);
            out.cmd[5] = std::clamp(1.4 * yErr, -0.7, 0.7);
            out.cmd[0] = (std::abs(yErr) > 0.6) ? 0.12 : 0.75;
            out.cmd[1] = std::clamp(-0.4 * vyBody, -0.4, 0.4);
            out.cmd[2] = std::clamp(1.5 * (homeZ_ - estZ) - 1.0 * vzWorld, -0.6, 0.6);
            return out;
        }

        if (wps_.empty())
        {
            out.stateLabel = "LOST";
            return out;
        }

        // Advance sequential Eulerian tour index monotonically so T/Y junctions & U-turns never loop!
        while (curWpIdx_ + 1 < wps_.size())
        {
            const auto& cw = wps_[curWpIdx_];
            const auto& nw = wps_[curWpIdx_ + 1];
            double d = std::hypot(cw.x - estX, cw.y - estY);
            double dNext = std::hypot(nw.x - estX, nw.y - estY);
            if (d < 1.85 || (d < 3.4 && dNext + 0.15 < d))
                ++curWpIdx_;
            else
                break;
        }
        // Check end of entire tour
        if (curWpIdx_ + 1 >= wps_.size() && std::hypot(wps_.back().x - estX, wps_.back().y - estY) < 2.2)
        {
            tourCompleted_ = true;
            out.stateLabel = "END_OF_NET";
            out.cmd[0] = std::clamp(-1.4 * vxBody, -0.4, 0.4);
            out.cmd[1] = std::clamp(-1.4 * vyBody, -0.4, 0.4);
            out.cmd[2] = std::clamp(1.5 * ((wps_.back().z - 1.2) - estZ) - 1.0 * vzWorld, -0.5, 0.5);
            return out;
        }

        const auto& wp = wps_[curWpIdx_];
        const auto& lookWp = wps_[std::min(wps_.size() - 1, curWpIdx_ + 2)];
        double dxWp = lookWp.x - estX, dyWp = lookWp.y - estY;
        double wpYaw = std::atan2(dyWp, dxWp);
        double yawErrWp = WrapRad(wpYaw - estYaw);
        double ex = wp.x - estX, ey = wp.y - estY;
        double latErrWp = -std::sin(estYaw) * ex + std::cos(estYaw) * ey;

        // Clear recovery once aligned & level
        if (inRecovery_ && (t > recoveryUntilSimT_ || (std::abs(rollDeg) < 2.0 && std::abs(latErrWp) < 0.45)))
            inRecovery_ = false;
        if (inRecovery_)
        {
            out.stateLabel = "RECOVER_PIPE";
            out.cmd[5] = std::clamp(1.6 * yawErrWp, -0.75, 0.75);
            out.cmd[1] = std::clamp(0.95 * latErrWp - 0.55 * vyBody, -0.65, 0.65);
            out.cmd[0] = (std::abs(yawErrWp) > 0.5) ? 0.08 : 0.32;
            out.cmd[2] = std::clamp(1.7 * ((wp.z - 1.1) - estZ) - 1.1 * vzWorld, -0.6, 0.6);
            return out;
        }

        // 2) Adaptive 3-Angle Close-Up Behavior (slow, descend closer, snap 3 viewpoints over 2.4s)
        if (closeUpActive_)
        {
            double age = t - closeUpStartT_;
            if (age > 2.4)
            {
                closeUpActive_ = false;
                lastCloseUpT_ = t;
            }
            else
            {
                out.stateLabel = "CLOSE_UP_3ANG";
                int phase = int(age / 0.8); // 0, 1, 2
                double offsetLat = (phase == 0 ? -0.22 : phase == 2 ? 0.22 : 0.0);
                double targetZ = wp.z - 0.72;
                out.cmd[0] = std::clamp(0.16 * (0.20 - vxBody), -0.25, 0.25);
                out.cmd[1] = std::clamp(0.8 * (latErrWp + offsetLat) - 0.5 * vyBody, -0.45, 0.45);
                out.cmd[2] = std::clamp(1.7 * (targetZ - estZ) - 1.1 * vzWorld, -0.5, 0.5);
                out.cmd[5] = std::clamp(1.2 * yawErrWp, -0.5, 0.5);
                out.captureCloseupReq = (std::fmod(age, 0.8) < 0.04);
                return out;
            }
        }

        // Turbidity-aware adaptive speed & standoff altitude
        bool turbid = (effJerlov > 0.65 || mudIntensity > 0.35);
        double targetSpeed = turbid ? (baseSpeedMps * 0.62) : baseSpeedMps;
        double standOff = turbid ? 0.86 : 1.10;
        double targetZ = wp.z - standOff;
        if (altM > 0.08 && altM < 0.48) targetZ = std::min(targetZ, estZ - 0.16);
        out.cmd[2] = std::clamp(1.8 * (targetZ - estZ) - 1.2 * vzWorld, -0.65, 0.65);

        // VFH obstacle/fish avoidance impulse via FLS min range, capped strictly so robot stays <= 1.8m from pipe!
        double vfhSway = 0.0;
        if (flsMinObsM > 0.2 && flsMinObsM < 1.8 && std::abs(latErrWp) < 1.55)
        {
            double avoidDir = (flsBearingRad >= 0.0) ? -1.0 : 1.0; // Steer opposite FLS peak clutter
            vfhSway = avoidDir * std::clamp((1.8 - flsMinObsM) * 0.42, 0.0, 0.42);
            if (std::abs(latErrWp + vfhSway) > 1.75) vfhSway *= 0.25;
        }

        // Sharp Junction Turn / Dead-End U-Turn handling
        if (std::abs(yawErrWp) > 0.55)
        {
            out.stateLabel = (std::abs(yawErrWp) > 2.0) ? "U_TURN" : "JUNCTION_TURN";
            out.cmd[5] = std::clamp(1.65 * yawErrWp, -0.82, 0.82);
            out.cmd[1] = std::clamp(0.80 * latErrWp - 0.5 * vyBody, -0.55, 0.55);
            out.cmd[0] = (std::abs(yawErrWp) > 1.0) ? 0.06 : 0.22;
            return out;
        }

        double speedErr = targetSpeed - vxBody;
        double surgeCmd = std::clamp(0.55 + 1.80 * speedErr, 0.12, 1.00);
        if (std::abs(vfhSway) > 0.15)
        {
            out.stateLabel = "AVOID_VFH";
            out.cmd[0] = surgeCmd * 0.68;
            out.cmd[1] = std::clamp(0.75 * latErrWp + vfhSway - 0.5 * vyBody, -0.65, 0.65);
            out.cmd[5] = std::clamp(1.25 * yawErrWp, -0.55, 0.55);
            return out;
        }

        // Standard Pipe Following: Vision Camera -> FLS -> Map Graph Waypoint
        bool camSafe = (camConf >= 0.35 && camAge < 1.2 && std::abs(latErrWp) < 0.75 && std::abs(yawErrWp) < 0.42);
        if (camSafe)
        {
            out.stateLabel = "TRACK_CAM";
            camLatFilt_ = 0.65 * camLatFilt_ + 0.35 * camLatNorm;
            camAngFilt_ = 0.65 * camAngFilt_ + 0.35 * camAngleRad;
            out.cmd[1] = std::clamp(0.92 * camLatFilt_ - 0.55 * vyBody, -0.60, 0.60);
            out.cmd[5] = std::clamp(1.10 * camAngFilt_ + 0.28 * camLatFilt_, -0.55, 0.55);
            out.cmd[0] = surgeCmd;
        }
        else if (flsConf >= 0.24 && flsAge < 1.8 && std::abs(latErrWp) < 0.90)
        {
            out.stateLabel = "TRACK_FLS";
            out.cmd[5] = std::clamp(0.95 * flsBearingRad, -0.55, 0.55);
            out.cmd[1] = std::clamp(0.78 * latErrWp - 0.50 * vyBody, -0.55, 0.55);
            out.cmd[0] = surgeCmd * 0.85;
        }
        else
        {
            out.stateLabel = "TRACK_MAP";
            out.cmd[5] = std::clamp(1.50 * yawErrWp, -0.68, 0.68);
            out.cmd[1] = std::clamp(0.88 * latErrWp - 0.55 * vyBody, -0.65, 0.65);
            out.cmd[0] = surgeCmd * 0.88;
        }
        return out;
    }

    double CoveragePct() const { return totalNetLenM_ > 0.1 ? (100.0 * visitedNetLenM_ / totalNetLenM_) : 0.0; }
    double VisitedLengthM() const { return visitedNetLenM_; }
    double TotalNetworkLengthM() const { return totalNetLenM_; }
    double DistanceTraveledM() const { return distanceTraveledM_; }
    double BatteryPct() const { return batteryPct_; }
    bool IsRthActive() const { return rthActive_; }
    bool IsTourCompleted() const { return tourCompleted_; }
    int RecoveryCount() const { return recoveryCount_; }
    int AdaptiveCloseupCount() const { return adaptiveCloseupCount_; }
    const std::vector<GraphSegment>& Segments() const { return segs_; }
    bool HasActiveWaypoint() const { return !wps_.empty() && curWpIdx_ < wps_.size(); }
    TourWaypoint CurrentWaypoint() const { return HasActiveWaypoint() ? wps_[curWpIdx_] : TourWaypoint{}; }
    size_t CurrentWpIdx() const { return curWpIdx_; }
    size_t TotalWps() const { return wps_.size(); }

private:
    static double WrapRad(double a)
    {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

    std::vector<GraphSegment> segs_;
    std::vector<TourWaypoint> wps_;
    size_t curWpIdx_ = 0;
    double totalNetLenM_ = 292.71, visitedNetLenM_ = 0.0, maxTourS_ = 424.0;
    double distanceTraveledM_ = 0.0, prevX_ = 0, prevY_ = 0, prevZ_ = 0;
    bool lastPosInit_ = false;

    double homeX_ = 2.6, homeY_ = 0.0, homeZ_ = 28.55;
    bool homeSet_ = false;
    double batteryPct_ = 100.0, battDrainScale_ = 1.0;
    bool rthActive_ = false, tourCompleted_ = false;

    bool inRecovery_ = false;
    double recoveryUntilSimT_ = -1.0;
    int recoveryCount_ = 0;

    bool closeUpActive_ = false;
    double closeUpStartT_ = -1.0, lastCloseUpT_ = -20.0;
    double closeUpX_ = 0, closeUpY_ = 0, closeUpZ_ = 0;
    int adaptiveCloseupCount_ = 0;

    double lastT_ = 0.0;
    double camLatFilt_ = 0.0, camAngFilt_ = 0.0;
};

} // namespace mola_auto
