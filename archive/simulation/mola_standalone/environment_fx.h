#pragma once
// Stage 3 Underwater Environment Controller for MOLA AUV Pipeline Simulation
// Verified Stonefish 1.6 limits:
//   1. Ocean::SetWaterType(Scalar t) indexes absorption_[trunc(t*63)+1] in OpenGLOcean.cpp -> clamp t <= 0.985!
//   2. Ocean::SetParticles(bool) toggles built-in shader flakes but exposes no particle density/size setter.
//   3. sf::Light only exposes Switch(bool), no dynamic luminous intensity setter -> 3 brightness levels use
//      physical multi-lamp banks (Light_Side grazing + Light_{L,R,Side}_{Lo,Hi}) + exposure offset.
//   4. Benthic mud resuspension & Jaffe-McGlamery backscatter are applied dynamically using:
//      (a) live Ocean::SetWaterType() local elevation around AUV, and
//      (b) documented CPU radiative-transfer post-processing on ColorCamera + DepthCamera buffer.

#include <entities/forcefields/Ocean.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mola_env
{

enum class ParticleLevel { OFF = 0, LOW = 1, MED = 2, HIGH = 3, STORM = 4 };
enum class LightLevel    { OFF = 0, LOW = 1, MED = 2, HIGH = 3 };

inline const char* ParticleLevelStr(ParticleLevel p)
{
    switch (p)
    {
        case ParticleLevel::OFF:   return "off";
        case ParticleLevel::LOW:   return "low";
        case ParticleLevel::MED:   return "med";
        case ParticleLevel::HIGH:  return "high";
        case ParticleLevel::STORM: return "storm";
    }
    return "med";
}

inline const char* LightLevelStr(LightLevel l)
{
    switch (l)
    {
        case LightLevel::OFF:  return "off";
        case LightLevel::LOW:  return "on_low";
        case LightLevel::MED:  return "on_med";
        case LightLevel::HIGH: return "on_high";
    }
    return "on_med";
}

inline ParticleLevel ParseParticleLevel(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "off" || s == "0" || s == "none") return ParticleLevel::OFF;
    if (s == "low" || s == "1") return ParticleLevel::LOW;
    if (s == "med" || s == "medium" || s == "2") return ParticleLevel::MED;
    if (s == "high" || s == "3") return ParticleLevel::HIGH;
    if (s == "storm" || s == "mud" || s == "4") return ParticleLevel::STORM;
    return ParticleLevel::MED;
}

inline LightLevel ParseLightLevel(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "off" || s == "0") return LightLevel::OFF;
    if (s == "low" || s == "on_low" || s == "1") return LightLevel::LOW;
    if (s == "high" || s == "on_high" || s == "3") return LightLevel::HIGH;
    return LightLevel::MED;
}

struct TurbidityZone
{
    std::string id;
    std::string name;
    double cx = 0.0;
    double cy = 0.0;
    double radius = 15.0;
    double jerlov = 0.34;
    double backscatter = 0.45;
    double silt = 0.35;
    double snow = 0.50;
    double targetVisM = 3.5;
};

struct MudCloud
{
    double x = 0.0;
    double y = 0.0;
    double z = 30.0;
    double createdT = 0.0;
    double ttlSec = 16.0;
    double peakStrength = 1.0;
};

struct SnowFlake
{
    float u = 0.0f;       // [0..1] normalized screen x
    float v = 0.0f;       // [0..1] normalized screen y
    float layer = 0.5f;   // 0.15 (far) .. 1.0 (very close to lens)
    float radius = 1.4f;
    float alpha = 0.3f;
    float phase = 0.0f;
};

struct OpticalSnapshot
{
    double effJerlov = 0.34;
    double effSilt = 0.35;
    double effSnow = 0.50;
    double mudIntensity = 0.0;
    ParticleLevel particleLevel = ParticleLevel::MED;
    std::vector<SnowFlake> flakes;
};

class EnvironmentController
{
public:
    EnvironmentController() { InitFlakes(42); }

    bool LoadZonesJson(const std::string& path)
    {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string txt = ss.str();

        zones_.clear();
        size_t pos = txt.find("\"zones\"");
        if (pos == std::string::npos) return false;
        pos = txt.find('[', pos);
        if (pos == std::string::npos) return false;

        auto extractStr = [](const std::string& obj, const std::string& key, const std::string& def) -> std::string {
            size_t k = obj.find("\"" + key + "\"");
            if (k == std::string::npos) return def;
            size_t q1 = obj.find('"', obj.find(':', k) + 1);
            if (q1 == std::string::npos) return def;
            size_t q2 = obj.find('"', q1 + 1);
            return (q2 == std::string::npos) ? def : obj.substr(q1 + 1, q2 - q1 - 1);
        };
        auto extractNum = [](const std::string& obj, const std::string& key, double def) -> double {
            size_t k = obj.find("\"" + key + "\"");
            if (k == std::string::npos) return def;
            size_t c = obj.find(':', k);
            if (c == std::string::npos) return def;
            return std::atof(obj.c_str() + c + 1);
        };
        auto extractPair = [](const std::string& obj, const std::string& key, double& x, double& y) {
            size_t k = obj.find("\"" + key + "\"");
            if (k == std::string::npos) return;
            size_t b = obj.find('[', k);
            if (b == std::string::npos) return;
            const char* p = obj.c_str() + b + 1;
            x = std::atof(p);
            size_t cm = obj.find(',', b);
            if (cm != std::string::npos) y = std::atof(obj.c_str() + cm + 1);
        };

        size_t cur = pos;
        while (true)
        {
            size_t o1 = txt.find('{', cur);
            size_t arrEnd = txt.find(']', cur);
            if (o1 == std::string::npos || (arrEnd != std::string::npos && o1 > arrEnd)) break;
            size_t o2 = txt.find('}', o1);
            if (o2 == std::string::npos) break;
            std::string obj = txt.substr(o1, o2 - o1 + 1);
            TurbidityZone z;
            z.id = extractStr(obj, "id", "Z");
            z.name = extractStr(obj, "name", z.id);
            extractPair(obj, "center_xy", z.cx, z.cy);
            z.radius = std::max(1.0, extractNum(obj, "radius_m", 15.0));
            z.jerlov = extractNum(obj, "jerlov", 0.34);
            z.backscatter = extractNum(obj, "backscatter_gain", 0.5);
            z.silt = extractNum(obj, "silt_density", 0.4);
            z.snow = extractNum(obj, "marine_snow", 0.5);
            z.targetVisM = extractNum(obj, "target_vis_m", 3.5);
            zones_.push_back(z);
            cur = o2 + 1;
        }
        return !zones_.empty();
    }

    void SetManualOverride(double jerlov, ParticleLevel pLevel, const std::string& label)
    {
        manualOverride_ = true;
        manualJerlov_ = std::clamp(jerlov, 0.0, 0.985);
        particleLevel_ = pLevel;
        activePresetName_ = label;
    }

    void SetExplicitParticleCli(bool forced, ParticleLevel p)
    {
        cliParticlesForced_ = forced;
        if (forced) particleLevel_ = p;
    }

    void EnableSpatialZoneMode()
    {
        manualOverride_ = false;
        activePresetName_ = "Spatial Auto";
    }

    void ApplyPresetKey(int key1to4)
    {
        ParticleLevel prev = particleLevel_;
        switch (key1to4)
        {
            case 1: SetManualOverride(0.15, cliParticlesForced_ ? prev : ParticleLevel::LOW,   "Trong (Clear)"); break;
            case 2: SetManualOverride(0.45, cliParticlesForced_ ? prev : ParticleLevel::MED,   "Duc vua (Moderate)"); break;
            case 3: SetManualOverride(0.78, cliParticlesForced_ ? prev : ParticleLevel::HIGH,  "Duc nang (Heavy)"); break;
            case 4: SetManualOverride(0.96, cliParticlesForced_ ? prev : ParticleLevel::STORM, "Bao bun (Mud Storm)"); break;
            default: break;
        }
    }

    void ForceTestMudPlume(double x, double y, double z, double simTime, double strength = 1.0)
    {
        mudClouds_.push_back({x, y, z, simTime, 16.0, std::clamp(strength, 0.2, 1.0)});
    }

    void UpdateStep(double simTime, double dt, double auvX, double auvY, double auvZ,
                    double altitudeM, double downThrustNorm, double currVx, double currVy,
                    sf::Ocean* ocean)
    {
        // 1) Benthic mud resuspension when AUV operates near seabed (<0.6m) or blasts downward thrust
        bool nearBottom = (altitudeM > 0.04 && altitudeM < 0.60);
        bool jetBottom  = (altitudeM > 0.04 && altitudeM < 1.25 && downThrustNorm > 0.30);
        if ((nearBottom || jetBottom) && (simTime - lastMudSpawnT_ > 0.6))
        {
            double strength = nearBottom ? std::clamp(0.65 + (0.60 - altitudeM) * 0.7, 0.5, 1.0)
                                         : std::clamp(0.45 + 0.5 * downThrustNorm, 0.4, 0.95);
            double ttl = 14.0 + 4.0 * strength; // 14-18s persistence (within 10-20s requirement)
            mudClouds_.push_back({auvX, auvY, auvZ + std::max(0.1, altitudeM), simTime, ttl, strength});
            if (mudClouds_.size() > 36) mudClouds_.erase(mudClouds_.begin());
            lastMudSpawnT_ = simTime;
        }

        // Prune expired clouds and evaluate local mud intensity at camera/AUV
        double mud = 0.0;
        std::vector<MudCloud> alive;
        alive.reserve(mudClouds_.size());
        for (const auto& c : mudClouds_)
        {
            double age = simTime - c.createdT;
            if (age < 0.0 || age > c.ttlSec) continue;
            alive.push_back(c);
            double fade = 1.0 - std::pow(age / c.ttlSec, 1.6);
            double d = std::hypot(auvX - c.x, auvY - c.y);
            double vz = std::abs((auvZ + 0.2) - c.z);
            double spatial = std::exp(-(d * d) / (2.0 * 1.8 * 1.8)) * std::exp(-(vz * vz) / (2.0 * 1.6 * 1.6));
            mud = std::max(mud, c.peakStrength * fade * spatial);
        }
        mudClouds_.swap(alive);
        mudIntensity_ = std::clamp(mud, 0.0, 1.0);

        // 2) Determine base turbidity from manual override OR spatial zones
        double baseJ = manualJerlov_;
        double baseBs = 0.25 + 0.95 * baseJ;
        double baseSilt = 0.15 + 0.85 * baseJ;
        double baseSnow = 0.35 + 0.65 * baseJ;
        if (!manualOverride_ && !zones_.empty())
        {
            double wSum = 0.35; // baseline weight outside zone cores
            double jSum = 0.28 * wSum;
            double bSum = 0.35 * wSum;
            double sSum = 0.30 * wSum;
            double nSum = 0.45 * wSum;
            std::string domZone = "Baseline";
            double bestW = 0.0;
            for (const auto& z : zones_)
            {
                double dist = std::hypot(auvX - z.cx, auvY - z.cy);
                if (dist < z.radius * 1.6)
                {
                    double t = std::max(0.0, 1.0 - dist / (z.radius * 1.5));
                    double w = t * t * (3.0 - 2.0 * t);
                    wSum += w;
                    jSum += w * z.jerlov;
                    bSum += w * z.backscatter;
                    sSum += w * z.silt;
                    nSum += w * z.snow;
                    if (w > bestW) { bestW = w; domZone = z.id; }
                }
            }
            baseJ = jSum / wSum;
            baseBs = bSum / wSum;
            baseSilt = sSum / wSum;
            baseSnow = nSum / wSum;
            activeZoneId_ = domZone;
        }
        else if (manualOverride_)
        {
            activeZoneId_ = activePresetName_;
        }

        // Raise effective Jerlov when benthic mud cloud envelops robot
        effJerlov_ = std::clamp(baseJ + 0.38 * mudIntensity_, 0.0, 0.985);
        effBackscatter_ = std::clamp(baseBs + 0.65 * mudIntensity_, 0.05, 1.60);
        effSilt_ = std::clamp(baseSilt + 0.85 * mudIntensity_, 0.05, 1.00);
        effSnow_ = std::clamp(baseSnow + 0.50 * mudIntensity_, 0.10, 1.00);

        if (!cliParticlesForced_ && !manualOverride_)
        {
            if (effJerlov_ < 0.25) particleLevel_ = ParticleLevel::LOW;
            else if (effJerlov_ < 0.60) particleLevel_ = ParticleLevel::MED;
            else if (effJerlov_ < 0.88) particleLevel_ = ParticleLevel::HIGH;
            else particleLevel_ = ParticleLevel::STORM;
        }

        // Sync Stonefish ocean shader if available and changed meaningfully
        if (ocean)
        {
            if (std::abs(effJerlov_ - lastAppliedOceanJ_) > 0.008)
            {
                ocean->SetWaterType(sf::Scalar(std::clamp(effJerlov_, 0.0, 0.985)));
                lastAppliedOceanJ_ = effJerlov_;
            }
            bool wantPart = (particleLevel_ != ParticleLevel::OFF);
            if (wantPart != lastParticlesOn_)
            {
                ocean->SetParticles(wantPart);
                lastParticlesOn_ = wantPart;
            }
        }

        // 3) Advect marine snow flakes smoothly downward + horizontally with current
        double stepDt = std::clamp(dt, 0.001, 0.1);
        float vxScreen = float(0.18 * currVx + 0.04 * std::sin(simTime * 0.7));
        float vyScreen = float(0.055 + 0.06 * std::abs(currVy)); // downward marine snow settling
        for (auto& f : flakes_)
        {
            float parallax = 0.25f + 0.95f * f.layer;
            f.u += (vxScreen + 0.015f * std::sin(float(simTime * 1.3 + f.phase))) * parallax * float(stepDt);
            f.v += vyScreen * parallax * float(stepDt);
            while (f.u >= 1.0f) f.u -= 1.0f;
            while (f.u < 0.0f)  f.u += 1.0f;
            while (f.v >= 1.0f) f.v -= 1.0f;
            while (f.v < 0.0f)  f.v += 1.0f;
        }
        simTime_ = simTime;
    }

    // Fast separable-Gaussian + 1024-bin depth-LUT Jaffe-McGlamery radiative transfer + mud + marine snow.
    // Thread-safe static entry point for both OnCameraFrame() and off-thread V2 dataset workers.
    static void ApplyOpticalSnapshot(uint8_t* rgb, const float* depth, int w, int h,
                                     bool lightsOn, LightLevel lightLvl, double sunElevDeg,
                                     const OpticalSnapshot& snap)
    {
        if (!rgb || w <= 0 || h <= 0) return;

        const double j = snap.effJerlov;
        const double jNorm = std::clamp((j - 0.10) / 0.88, 0.0, 1.0);
        const double cAttn = (0.055 + 1.45 * std::pow(jNorm, 2.15) + (j > 0.86 ? (j - 0.86) * 38.0 : 0.0))
                           * (1.0 + 1.35 * snap.mudIntensity);
        const double bVeil = std::clamp((0.06 + 0.88 * std::pow(jNorm, 1.10) + 0.45 * snap.mudIntensity), 0.0, 1.25);

        const float veilR = float(14.0 + 52.0 * snap.effSilt + 42.0 * snap.mudIntensity);
        const float veilG = float(52.0 + 48.0 * (1.0 - 0.3 * snap.mudIntensity) + 24.0 * snap.effSilt);
        const float veilB = float(88.0 * (1.0 - 0.45 * snap.mudIntensity) + 18.0 * jNorm);

        const double sunFactor = (sunElevDeg > 15.0) ? 0.85 : (0.14 + 0.30 * (1.0 - jNorm));
        const float ambientDark = float(lightsOn ? 1.0 : std::clamp(sunFactor * std::exp(-1.15 * jNorm), 0.05, 0.85));

        double lightPower = 0.0;
        if (lightsOn)
        {
            if (lightLvl == LightLevel::LOW) lightPower = 0.68;
            else if (lightLvl == LightLevel::HIGH) lightPower = 1.32;
            else lightPower = 1.00;
        }

        // Separable 1D Gaussian spotlight factors (reduces exp() per frame from 5.76M to <4k!)
        const float invW = 1.0f / float(std::max(1, w));
        const float invH = 1.0f / float(std::max(1, h));
        const float kMain = lightsOn ? 5.2f : 0.8f;
        std::vector<float> mainX(w), sideX(w), mainY(h), sideY(h);
        for (int x = 0; x < w; ++x)
        {
            float nx = (float(x) * invW) - 0.50f;
            mainX[x] = std::exp(-nx * nx * kMain);
            float nxs = nx - 0.22f;
            sideX[x] = lightsOn ? (0.35f * std::exp(-nxs * nxs * 8.0f)) : 0.0f;
        }
        for (int y = 0; y < h; ++y)
        {
            float ny = (float(y) * invH) - 0.56f;
            mainY[y] = std::exp(-ny * ny * kMain);
            sideY[y] = lightsOn ? std::exp(-ny * ny * 8.0f) : 0.0f;
        }

        // 1024-entry depth optical lookup table for d in [0.0, 20.0] m
        struct DepthLut { float trans; float expBoost; float bsWeight; float farDark; };
        DepthLut dlut[1024];
        for (int i = 0; i < 1024; ++i)
        {
            double d = double(i) * (20.0 / 1023.0);
            dlut[i].trans = float(std::exp(-cAttn * d));
            dlut[i].expBoost = float(lightsOn ? (0.45 * lightPower * std::exp(-0.55 * d)) : 0.0);
            dlut[i].bsWeight = float(1.0 - std::exp(-0.85 * cAttn * d));
            dlut[i].farDark = float(lightsOn ? 1.0 : std::exp(-0.35 * jNorm * d));
        }
        const float vSunConst = float(0.12 + 0.25 * sunFactor);
        const float bVeilF = float(bVeil);
        const float lightPowF = float(lightPower);

        // Shallow tropical water god-rays (volumetric sun shafts): only active in bright clear shallow scenes
        // (sunElevDeg >= 45 deg and effJerlov <= 0.15), so murky/industrial scenes remain untouched.
        const bool enableGodRays = (sunElevDeg >= 45.0 && j <= 0.15 && snap.mudIntensity < 0.10);
        float godRayStrength = 0.0f;
        float godRayLut[1024];
        if (enableGodRays)
        {
            float elevFactor = float(std::clamp((sunElevDeg - 45.0) / 25.0, 0.25, 1.0));
            float clearFactor = float(std::clamp((0.15 - j) / 0.15, 0.0, 1.0));
            godRayStrength = elevFactor * clearFactor;
            float shimmer = snap.flakes.empty() ? 0.0f : (snap.flakes[0].u * 6.283185f);
            for (int i = 0; i < 1024; ++i)
            {
                // s mapped from [-0.5, 1.5]
                float s = -0.5f + 2.0f * (float(i) / 1023.0f);
                float w1 = 0.5f + 0.5f * std::sin(s * 24.0f + shimmer * 0.45f);
                float w2 = 0.5f + 0.5f * std::sin(s * 41.0f - shimmer * 0.30f + 1.35f);
                float w3 = 0.5f + 0.5f * std::sin(s * 13.0f + 0.6f);
                float beam = (0.52f * w1 * w1 * w1 + 0.36f * w2 * w2 * w2 * w2 + 0.12f * w3 * w3);
                godRayLut[i] = beam;
            }
        }

        for (int y = 0; y < h; ++y)
        {
            const float my = mainY[y];
            const float sy = sideY[y];
            const float vNorm = float(y) * invH;
            const float rayVert = enableGodRays ? (std::pow(std::max(0.0f, 1.0f - vNorm * 0.92f), 1.45f) * godRayStrength) : 0.0f;
            uint8_t* rowRgb = rgb + size_t(y) * size_t(w) * 3;
            const float* rowD = depth ? (depth + size_t(y) * size_t(w)) : nullptr;
            for (int x = 0; x < w; ++x)
            {
                float rawD = (rowD && rowD[x] > 0.05f && rowD[x] < 19.5f) ? rowD[x] : 12.0f;
                int dbin = std::clamp(int(rawD * (1023.0f / 20.0f)), 0, 1023);
                const DepthLut& dl = dlut[dbin];

                float beamProfile = std::min(1.35f, mainX[x] * my + sideX[x] * sy);
                float directGain = ambientDark * (1.0f + dl.expBoost * beamProfile) * dl.trans * dl.farDark;

                float bsLight = lightsOn ? (0.35f + 0.75f * lightPowF * beamProfile) : 0.14f;
                float vMix = std::min(0.94f, dl.bsWeight * bVeilF * bsLight * 0.72f);
                float vScale = lightsOn ? (0.45f + 0.70f * lightPowF * (0.4f + 0.6f * beamProfile)) : vSunConst;
                float addScale = vMix * vScale;

                uint8_t* p3 = rowRgb + size_t(x) * 3;
                float or_ = float(p3[0]) * directGain + veilR * addScale;
                float og_ = float(p3[1]) * directGain + veilG * addScale;
                float ob_ = float(p3[2]) * directGain + veilB * addScale;
                if (enableGodRays && rayVert > 0.005f)
                {
                    float uNorm = float(x) * invW;
                    float sVal = uNorm - 0.30f * vNorm;
                    int sIdx = std::clamp(int((sVal + 0.5f) * 511.5f), 0, 1023);
                    float dWeight = std::clamp((rawD - 0.9f) / 6.5f, 0.12f, 1.0f);
                    float shaft = godRayLut[sIdx] * rayVert * dWeight;
                    or_ += shaft * 26.0f;
                    og_ += shaft * 38.0f;
                    ob_ += shaft * 36.0f;
                }
                p3[0] = static_cast<uint8_t>(std::clamp(or_, 0.0f, 255.0f));
                p3[1] = static_cast<uint8_t>(std::clamp(og_, 0.0f, 255.0f));
                p3[2] = static_cast<uint8_t>(std::clamp(ob_, 0.0f, 255.0f));
            }
        }

        // Forward-scattering blur approximation when mud plume or mud storm is dense
        if (snap.mudIntensity > 0.22 || j > 0.85)
        {
            double blurAmt = std::clamp(0.45 * snap.mudIntensity + (j > 0.85 ? (j - 0.85) * 3.0 : 0.0), 0.0, 0.65);
            int stride = w * 3;
            std::vector<uint8_t> tmp(rgb, rgb + size_t(w) * size_t(h) * 3);
            for (int y = 2; y < h - 2; ++y)
            {
                for (int x = 2; x < w - 2; ++x)
                {
                    size_t p = size_t(y) * size_t(w) + size_t(x);
                    for (int c = 0; c < 3; ++c)
                    {
                        int sum = tmp[3 * p + c] * 2
                                + tmp[3 * p - 6 + c] + tmp[3 * p + 6 + c]
                                + tmp[3 * p - stride * 2 + c] + tmp[3 * p + stride * 2 + c];
                        double avg = double(sum) / 6.0;
                        rgb[3 * p + c] = static_cast<uint8_t>(std::clamp(double(tmp[3 * p + c]) * (1.0 - blurAmt) + avg * blurAmt, 0.0, 255.0));
                    }
                }
            }
        }

        // Render marine snow + suspended silt particles
        int maxFlakes = 0;
        switch (snap.particleLevel)
        {
            case ParticleLevel::OFF:   maxFlakes = 0; break;
            case ParticleLevel::LOW:   maxFlakes = 55; break;
            case ParticleLevel::MED:   maxFlakes = 150; break;
            case ParticleLevel::HIGH:  maxFlakes = 320; break;
            case ParticleLevel::STORM: maxFlakes = int(snap.flakes.size()); break;
        }
        if (maxFlakes > 0)
        {
            int count = std::min(maxFlakes, int(snap.flakes.size()));
            float beamScale = lightsOn ? (lightLvl == LightLevel::HIGH ? 1.25f : lightLvl == LightLevel::LOW ? 0.72f : 1.0f) : 0.16f;
            float fr = float(190.0 + 35.0 * snap.mudIntensity);
            float fg = float(210.0 - 15.0 * snap.mudIntensity);
            float fb = float(215.0 - 55.0 * snap.mudIntensity);
            for (int i = 0; i < count; ++i)
            {
                const auto& f = snap.flakes[i];
                int cx = int(f.u * float(w));
                int cy = int(f.v * float(h));
                int rad = std::max(1, int(std::round(f.radius * (1.0f + 0.6f * float(snap.mudIntensity)))));
                float nx = f.u - 0.50f, ny = f.v - 0.56f;
                float cone = lightsOn ? (0.30f + 0.90f * std::exp(-(nx * nx + ny * ny) * 4.5f)) : 0.18f;
                float a = std::clamp(f.alpha * beamScale * cone * float(0.45 + 0.55 * snap.effSnow), 0.0f, 0.78f);
                for (int dy = -rad; dy <= rad; ++dy)
                {
                    int py = cy + dy;
                    if (py < 0 || py >= h) continue;
                    for (int dx = -rad; dx <= rad; ++dx)
                    {
                        int px = cx + dx;
                        if (px < 0 || px >= w) continue;
                        float r2 = float(dx * dx + dy * dy) / float(rad * rad + 0.5f);
                        if (r2 > 1.0f) continue;
                        float wDot = a * (1.0f - r2);
                        size_t idx = size_t(py) * size_t(w) + size_t(px);
                        rgb[3 * idx + 0] = static_cast<uint8_t>(std::clamp(rgb[3 * idx + 0] * (1.0f - wDot) + fr * wDot, 0.0f, 255.0f));
                        rgb[3 * idx + 1] = static_cast<uint8_t>(std::clamp(rgb[3 * idx + 1] * (1.0f - wDot) + fg * wDot, 0.0f, 255.0f));
                        rgb[3 * idx + 2] = static_cast<uint8_t>(std::clamp(rgb[3 * idx + 2] * (1.0f - wDot) + fb * wDot, 0.0f, 255.0f));
                    }
                }
            }
        }
    }

    OpticalSnapshot Snapshot() const
    {
        OpticalSnapshot s;
        s.effJerlov = effJerlov_;
        s.effSilt = effSilt_;
        s.effSnow = effSnow_;
        s.mudIntensity = mudIntensity_;
        s.particleLevel = particleLevel_;
        s.flakes = flakes_;
        return s;
    }

    void ApplyOpticalPostProcess(uint8_t* rgb, const float* depth, int w, int h,
                                 bool lightsOn, LightLevel lightLvl, double sunElevDeg) const
    {
        ApplyOpticalSnapshot(rgb, depth, w, h, lightsOn, lightLvl, sunElevDeg, Snapshot());
    }

    double EffectiveJerlov() const { return effJerlov_; }
    double MudIntensity() const { return mudIntensity_; }
    int ActiveMudCloudCount() const { return int(mudClouds_.size()); }
    ParticleLevel GetParticleLevel() const { return particleLevel_; }
    const std::string& ActiveZoneLabel() const { return activeZoneId_; }
    bool IsManualOverride() const { return manualOverride_; }

private:
    void InitFlakes(uint32_t seed)
    {
        flakes_.clear();
        flakes_.reserve(600);
        uint32_t s = seed ^ 0x9E3779B9u;
        auto nextF = [&]() -> float {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            return float(s & 0x00FFFFFFu) / float(0x01000000u);
        };
        for (int i = 0; i < 600; ++i)
        {
            SnowFlake f;
            f.u = nextF();
            f.v = nextF();
            f.layer = 0.2f + 0.8f * nextF();
            f.radius = (f.layer > 0.78f) ? (2.2f + 2.3f * nextF()) : (0.9f + 1.3f * nextF());
            f.alpha = 0.16f + 0.34f * f.layer;
            f.phase = 6.283f * nextF();
            flakes_.push_back(f);
        }
    }

    std::vector<TurbidityZone> zones_;
    std::vector<MudCloud> mudClouds_;
    std::vector<SnowFlake> flakes_;
    bool manualOverride_ = false;
    bool cliParticlesForced_ = false;
    double manualJerlov_ = 0.34;
    double effJerlov_ = 0.34;
    double effBackscatter_ = 0.45;
    double effSilt_ = 0.35;
    double effSnow_ = 0.50;
    double mudIntensity_ = 0.0;
    double lastMudSpawnT_ = -10.0;
    double lastAppliedOceanJ_ = -1.0;
    double simTime_ = 0.0;
    bool lastParticlesOn_ = true;
    ParticleLevel particleLevel_ = ParticleLevel::MED;
    std::string activePresetName_ = "Spatial Auto";
    std::string activeZoneId_ = "Spatial Auto";
};

} // namespace mola_env
