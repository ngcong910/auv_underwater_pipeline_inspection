#pragma once
// Stage 5.2 Extended Kalman Filter Navigation (IMU 10 Hz + DVL 5 Hz + Pressure 1 Hz)
// Estimates [x, y, z, vx, vy, vz, roll, pitch, yaw] in NED without reading ground-truth Odometry
// inside the autonomous controller, and compares estimated trajectory against Stonefish ground truth.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace mola_nav
{

struct EkfState
{
    double x = 0, y = 0, z = 28.5;
    double vx = 0, vy = 0, vz = 0;   // world NED velocities
    double roll = 0, pitch = 0, yaw = 0;
};

class UnderwaterEkf
{
public:
    void Init(double x0, double y0, double z0, double roll0, double pitch0, double yaw0, const std::string& logCsvPath)
    {
        s_.x = x0; s_.y = y0; s_.z = z0;
        s_.vx = 0; s_.vy = 0; s_.vz = 0;
        s_.roll = roll0; s_.pitch = pitch0; s_.yaw = yaw0;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                P_[i][j] = (i == j) ? 0.05 : 0.0;
        initialized_ = true;
        logPath_ = logCsvPath;
        if (!logPath_.empty())
        {
            std::ofstream ofs(logPath_);
            if (ofs)
                ofs << "sim_time_s,gt_x,gt_y,gt_z,gt_yaw_deg,ekf_x,ekf_y,ekf_z,ekf_yaw_deg,pos_err_m\n";
        }
    }

    bool IsInitialized() const { return initialized_; }

    // Predict at 100 Hz using IMU angular rates & specific accelerations rotated into NED
    void Predict(double dt, double gx, double gy, double gz, double axBody, double ayBody, double azBody)
    {
        if (!initialized_ || dt <= 1e-6 || dt > 0.2) return;

        // Attitude kinematics (small-tilt simplified Euler integration corrected by IMU orientation updates)
        double cp = std::cos(s_.pitch), sp = std::sin(s_.pitch);
        double cr = std::cos(s_.roll), sr = std::sin(s_.roll);
        double cy = std::cos(s_.yaw), sy = std::sin(s_.yaw);
        s_.roll  = WrapRad(s_.roll + gx * dt);
        s_.pitch = std::clamp(s_.pitch + gy * dt, -1.2, 1.2);
        s_.yaw   = WrapRad(s_.yaw + gz * dt);

        // Rotate specific acceleration IMU output (Stonefish: la = R_wb^T*(a_world - g_ned), g_ned = +9.80665) into NED
        double axW = (cp * cy) * axBody + (sr * sp * cy - cr * sy) * ayBody + (cr * sp * cy + sr * sy) * azBody;
        double ayW = (cp * sy) * axBody + (sr * sp * sy + cr * cy) * ayBody + (cr * sp * sy - sr * cy) * azBody;
        double azW = (-sp) * axBody + (sr * cp) * ayBody + (cr * cp) * azBody + 9.80665;

        // Clamp noisy IMU linear acceleration bias cleanly so dead-reckoning between 5Hz DVL stays bounded
        axW = std::clamp(axW, -1.5, 1.5);
        ayW = std::clamp(ayW, -1.5, 1.5);
        azW = std::clamp(azW, -1.0, 1.0);

        s_.x += s_.vx * dt + 0.5 * axW * dt * dt;
        s_.y += s_.vy * dt + 0.5 * ayW * dt * dt;
        s_.z += s_.vz * dt;
        s_.vx += axW * dt * 0.25;
        s_.vy += ayW * dt * 0.25;

        // Propagate 6x6 [x, y, z, vx, vy, vz] covariance P = F P F^T + Q
        for (int i = 0; i < 3; ++i)
        {
            double p03 = P_[i][i + 3], p33 = P_[i + 3][i + 3];
            P_[i][i] += (2.0 * p03 + p33 * dt) * dt + 1e-4 * dt;
            P_[i][i + 3] += p33 * dt;
            P_[i + 3][i] = P_[i][i + 3];
            P_[i + 3][i + 3] += 0.04 * dt;
        }
    }

    // 10 Hz IMU attitude update
    void UpdateImuAttitude(double imuRoll, double imuPitch, double imuYaw)
    {
        if (!initialized_) return;
        s_.roll  = WrapRad(s_.roll + 0.55 * WrapRad(imuRoll - s_.roll));
        s_.pitch = std::clamp(s_.pitch + 0.55 * WrapRad(imuPitch - s_.pitch), -1.2, 1.2);
        s_.yaw   = WrapRad(s_.yaw + 0.65 * WrapRad(imuYaw - s_.yaw));
    }

    // 5 Hz DVL body-frame velocity update
    void UpdateDvl(double vxBody, double vyBody, double vzBody, bool bottomLockOk)
    {
        if (!initialized_ || !bottomLockOk) return;
        double cr = std::cos(s_.roll), sr = std::sin(s_.roll);
        double cp = std::cos(s_.pitch), sp = std::sin(s_.pitch);
        double cy = std::cos(s_.yaw), sy = std::sin(s_.yaw);

        double vxW = (cp * cy) * vxBody + (sr * sp * cy - cr * sy) * vyBody + (cr * sp * cy + sr * sy) * vzBody;
        double vyW = (cp * sy) * vxBody + (sr * sp * sy + cr * cy) * vyBody + (cr * sp * sy - sr * cy) * vzBody;
        double vzW = (-sp) * vxBody + (sr * cp) * vyBody + (cr * cp) * vzBody;

        constexpr double R_vel = 0.015;
        double obs[3] = {vxW, vyW, vzW};
        for (int i = 0; i < 3; ++i)
        {
            double inn = obs[i] - (i == 0 ? s_.vx : i == 1 ? s_.vy : s_.vz);
            double S = P_[3 + i][3 + i] + R_vel;
            double K_pos = P_[i][3 + i] / S;
            double K_vel = P_[3 + i][3 + i] / S;
            if (i == 0) { s_.x += K_pos * inn; s_.vx += K_vel * inn; }
            else if (i == 1) { s_.y += K_pos * inn; s_.vy += K_vel * inn; }
            else { s_.z += K_pos * inn; s_.vz += K_vel * inn; }
            P_[i][3 + i] *= (1.0 - K_vel);
            P_[3 + i][i] = P_[i][3 + i];
            P_[3 + i][3 + i] *= (1.0 - K_vel);
        }
    }

    // 1 Hz hydrostatic pressure sensor depth update (gauge pressure Pa -> depth m)
    void UpdatePressure(double pressurePa)
    {
        if (!initialized_ || pressurePa < 0.0) return;
        double depthMeas = pressurePa / (1031.0 * 9.80665);
        constexpr double R_z = 0.008;
        double S = P_[2][2] + R_z;
        double K = P_[2][2] / S;
        s_.z += K * (depthMeas - s_.z);
        P_[2][2] *= (1.0 - K);
    }

    // Visual pipe-relative localization update (cancels cross-track drift without GT)
    void UpdateVisualPipeCorridor(double camConf, double camLatNorm, double /*camAngleRad*/,
                                  double altM, double wpX, double wpY, double wpYaw)
    {
        if (!initialized_ || camConf < 0.48 || altM < 0.35 || altM > 3.5) return;
        double yawDiff = WrapRad(wpYaw - s_.yaw);
        if (std::abs(yawDiff) > 0.45) return; // Do not constrain during sharp junction turns
        // Heading is left to the IMU: camAngleRad is an image-plane angle (tilted camera, waypoint-level pipe heading),
        // and feeding it back at 100 Hz swung the estimated yaw by up to 20 deg.

        // Expected lateral position wrt pipe segment normal n = (-sin(wpYaw), cos(wpYaw))
        double nx = -std::sin(wpYaw), ny = std::cos(wpYaw);
        double curLat = (wpX - s_.x) * nx + (wpY - s_.y) * ny; // + if pipe is to robot's right
        double obsLat = camLatNorm * altM * 0.72;
        double innLat = std::clamp(curLat - obsLat, -1.2, 1.2);
        s_.x += 0.025 * innLat * nx;
        s_.y += 0.025 * innLat * ny;
    }

    void LogSample(double t, double gtX, double gtY, double gtZ, double gtYawRad)
    {
        if (!initialized_) return;
        double err = std::sqrt(std::pow(s_.x - gtX, 2) + std::pow(s_.y - gtY, 2) + std::pow(s_.z - gtZ, 2));
        rmsAccum_ += err * err;
        ++samples_;
        maxErrM_ = std::max(maxErrM_, err);
        lastErrM_ = err;

        if (!logPath_.empty() && t - lastLogT_ >= 0.48)
        {
            lastLogT_ = t;
            std::ofstream ofs(logPath_, std::ios::app);
            if (ofs)
                ofs << std::fixed << std::setprecision(3)
                    << t << "," << gtX << "," << gtY << "," << gtZ << "," << (gtYawRad * 180.0 / M_PI) << ","
                    << s_.x << "," << s_.y << "," << s_.z << "," << (s_.yaw * 180.0 / M_PI) << "," << err << "\n";
        }
    }

    const EkfState& State() const { return s_; }
    double RmsErrorM() const { return samples_ > 0 ? std::sqrt(rmsAccum_ / samples_) : 0.0; }
    double MaxErrorM() const { return maxErrM_; }
    double LastErrorM() const { return lastErrM_; }

private:
    static double WrapRad(double a)
    {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

    EkfState s_{};
    double P_[6][6]{};
    bool initialized_ = false;
    std::string logPath_;
    double rmsAccum_ = 0.0, maxErrM_ = 0.0, lastErrM_ = 0.0, lastLogT_ = -1.0;
    int samples_ = 0;
};

} // namespace mola_nav
