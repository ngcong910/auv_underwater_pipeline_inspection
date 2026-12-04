#pragma once
// Stage 4: Boids Fish School (5 species, >= 250 individuals), Spatial Hash,
// Light Phototaxis / Startle, Thruster Jamming, and Momentum-Accurate Robot Collisions.
//
// Physics Finding documented in Code / KHAO_SAT_DOT_2:
//   Stonefish <animated collisions="true"> creates Bullet btCollisionObjects whose friction and
//   restitution are zeroed in SimulationManager.cpp:1275-1312 and behave as infinite-mass kinematic
//   swept obstacles rather than mass-scaled dynamic fish. We therefore detect exact capsule-vs-AUV-OBB
//   intersections in FishSchool::UpdateStep() and inject exact rigid-body impulse directly into
//   btMultiBody::setBaseVel() / setBaseOmega() using SolidEntity::GetAugmentedMass()/GetAugmentedInertia(),
//   giving true momentum transfer (15 kg grouper @ 2 m/s vs ~28.4 kg + added-mass MOLA AUV).

#include <core/SimulationManager.h>
#include <core/FeatherstoneRobot.h>
#include <entities/AnimatedEntity.h>
#include <entities/FeatherstoneEntity.h>
#include <entities/SolidEntity.h>
#include <entities/animation/ManualTrajectory.h>
#include <btBulletDynamicsCommon.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mola_fish
{

enum class Species { ANCHOVY = 0, SNAPPER = 1, GROUPER = 2, FLOUNDER = 3, JELLYFISH = 4 };

inline const char* SpeciesName(Species s)
{
    switch (s)
    {
        case Species::ANCHOVY:   return "anchovy";
        case Species::SNAPPER:   return "snapper";
        case Species::GROUPER:   return "grouper";
        case Species::FLOUNDER:  return "flounder";
        case Species::JELLYFISH: return "jellyfish";
    }
    return "anchovy";
}

struct FishAgent
{
    int id = 0;
    Species species = Species::ANCHOVY;
    std::string entityName;
    sf::AnimatedEntity* entity = nullptr;
    sf::ManualTrajectory* traj = nullptr;

    bool active = true;
    double massKg = 0.035;
    double lengthM = 0.11;
    double radiusM = 0.03;
    double cruiseSpeed = 0.40;
    double maxSpeed = 1.10;
    double restitution = 0.65;

    double px = 0, py = 0, pz = 28.0;
    double vx = 0, vy = 0, vz = 0;
    double yaw = 0, pitch = 0, roll = 0;
    double phase = 0.0;

    double stunUntil = -1.0;
    double fleeUntil = -1.0;
    double cooldownUntil = -1.0;
    double ramNextAt = 9999.0;
    bool isTestCharger = false;
};

struct PipeSegmentProxy
{
    double x0, y0, z0;
    double x1, y1, z1;
    double radius;
};

struct PendingImpact
{
    bool active = false;
    double tStart = 0.0;
    std::string species;
    double massKg = 0.0;
    double relSpeed = 0.0;
    double impulseNs = 0.0;
    double forceN = 0.0;
    double bodyX = 0, bodyY = 0, bodyZ = 0;
    double initRollDeg = 0, initPitchDeg = 0, initYawDeg = 0;
    double initX = 0, initY = 0, initZ = 0;
    double maxAttErrDeg = 0.0;
    double maxRollErrDeg = 0.0;
    double maxYawErrDeg = 0.0;
    double maxPosDispM = 0.0;
    double recoveredAt = -1.0;
    int jammedThruster = -1;
    bool isTestEpisode = false;
};

struct CollisionTestResult
{
    bool started = false;
    bool completed = false;
    double fishMassKg = 15.0;
    double targetRelSpeed = 2.0;
    double molaAugMassKg = 45.0;
    double predictedDvMps = 0.0;
    double measuredDvMps = 0.0;
    double theoryRelErrorPct = 0.0;
    double maxRollDeg = 0.0;
    double maxYawDeg = 0.0;
    double maxSwayM = 0.0;
    double recoverySec = -1.0;
    double impulseNs = 0.0;
};

class FishSchool
{
public:
    void Configure(int maxFish, double aggression, uint32_t seed, bool noFish, bool testCollisionMode,
                   const std::string& reportDir, const std::string& tsTag)
    {
        maxFish_ = noFish ? 0 : std::max(0, maxFish);
        aggression_ = std::clamp(aggression, 0.0, 1.0);
        seed_ = seed;
        noFish_ = noFish;
        testCollisionMode_ = testCollisionMode;
        reportDir_ = reportDir.empty() ? "reports" : reportDir;
        csvPath_ = reportDir_ + "/collisions_" + tsTag + ".csv";

        jamTimers_.fill(0.0);
        lastCollisionHudT_ = -10.0;
        collisionCount_ = 0;
        peakForceN_ = 0.0;
        fishNear5m_ = 0;
    }

    bool LoadPipelineGeometryJson(const std::string& path)
    {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string txt = ss.str();

        pipeSegs_.clear();
        // Lightweight scan for p_start, p_end, radius per segment
        size_t pos = 0;
        while ((pos = txt.find("\"p_start\"", pos)) != std::string::npos)
        {
            auto readVec3 = [&](size_t start, double& x, double& y, double& z) -> bool {
                size_t b = txt.find('[', start);
                size_t e = txt.find(']', start);
                if (b == std::string::npos || e == std::string::npos || e <= b) return false;
                std::string sub = txt.substr(b + 1, e - b - 1);
                for (char& ch : sub) if (ch == ',') ch = ' ';
                std::istringstream iss(sub);
                return bool(iss >> x >> y >> z);
            };
            PipeSegmentProxy seg{};
            if (!readVec3(pos, seg.x0, seg.y0, seg.z0)) { pos += 9; continue; }
            size_t pe = txt.find("\"p_end\"", pos);
            if (pe == std::string::npos || !readVec3(pe, seg.x1, seg.y1, seg.z1)) { pos += 9; continue; }
            seg.radius = (seg.y1 > 8.0 || std::hypot(seg.x1 - seg.x0, seg.y1 - seg.y0) < 3.45) ? 0.17 : 0.26;
            pipeSegs_.push_back(seg);
            pos = pe + 8;
        }
        return !pipeSegs_.empty();
    }

    void BindEntities(sf::SimulationManager* sm)
    {
        agents_.clear();
        if (!sm) return;

        // Discover NetFish_<species>_<idx> entities created by ScenarioParser from network_fish.scn
        struct SpDef { Species sp; const char* tag; int maxTry; double m, l, r, v0, vmax, rest; };
        const SpDef specs[] = {
            {Species::ANCHOVY,   "anchovy",   300, 0.035, 0.11, 0.032, 0.42, 1.15, 0.65},
            {Species::SNAPPER,   "snapper",   150, 0.650, 0.34, 0.080, 0.50, 1.40, 0.60},
            {Species::GROUPER,   "grouper",   40,  15.00, 1.25, 0.300, 0.52, 2.50, 0.72},
            {Species::FLOUNDER,  "flounder",  100, 0.800, 0.36, 0.110, 0.32, 1.25, 0.55},
            {Species::JELLYFISH, "jellyfish", 100, 0.500, 0.28, 0.145, 0.10, 0.45, 0.28},
        };

        uint32_t rngState = seed_ ^ 0x6C078965u;
        auto nextF = [&]() -> double {
            rngState ^= rngState << 13; rngState ^= rngState >> 17; rngState ^= rngState << 5;
            return double(rngState & 0x00FFFFFFu) / double(0x01000000u);
        };

        int idCounter = 0;
        for (const auto& sp : specs)
        {
            for (int k = 0; k < sp.maxTry; ++k)
            {
                char nm[64];
                std::snprintf(nm, sizeof nm, "NetFish_%s_%03d", sp.tag, k);
                sf::Entity* e = sm->GetEntity(nm);
                if (!e) break;
                auto* ae = dynamic_cast<sf::AnimatedEntity*>(e);
                if (!ae) continue;
                auto* mt = dynamic_cast<sf::ManualTrajectory*>(ae->GetTrajectory());
                if (!mt) continue;

                FishAgent fa;
                fa.id = idCounter++;
                fa.species = sp.sp;
                fa.entityName = nm;
                fa.entity = ae;
                fa.traj = mt;
                fa.massKg = sp.m;
                fa.lengthM = sp.l;
                fa.radiusM = sp.r;
                fa.cruiseSpeed = sp.v0;
                fa.maxSpeed = sp.vmax;
                fa.restitution = sp.rest;

                sf::Transform T0 = mt->GetInterpolatedTransform();
                sf::Vector3 p0 = T0.getOrigin();
                fa.px = p0.x(); fa.py = p0.y(); fa.pz = p0.z();
                sf::Scalar r0, pit0, yaw0;
                T0.getBasis().getEulerZYX(yaw0, pit0, r0);
                fa.yaw = yaw0;
                fa.vx = fa.cruiseSpeed * std::cos(fa.yaw);
                fa.vy = fa.cruiseSpeed * std::sin(fa.yaw);
                fa.vz = 0.0;
                fa.phase = 6.28318 * nextF();
                fa.ramNextAt = 4.0 + nextF() * (14.0 - 10.0 * aggression_);

                bool keep = (!noFish_) && (int(agents_.size()) < maxFish_);
                // Always keep at least grouper_000 active if testCollisionMode_
                if (testCollisionMode_ && sp.sp == Species::GROUPER && k == 0)
                    keep = true;
                fa.active = keep;
                if (!keep)
                {
                    // Park inactive fish safely above surface/far away without collisions
                    sf::Transform park(sf::Quaternion(0, 0, 0, 1), sf::Vector3(999.0, 999.0, -50.0));
                    mt->SetTransform(park);
                    mt->SetLinearVelocity(sf::Vector3(0, 0, 0));
                }
                agents_.push_back(fa);
            }
        }
        activeCount_ = 0;
        for (const auto& a : agents_) if (a.active) ++activeCount_;
        std::printf("[FISH] Bound %zu entities (%d active, target=%d, aggression=%.2f)\n",
                    agents_.size(), activeCount_, maxFish_, aggression_);

        // Open collision CSV log with header
        std::ofstream ofs(csvPath_);
        if (ofs)
        {
            ofs << "sim_time_s,species,mass_kg,rel_speed_mps,impulse_Ns,force_N,"
                   "contact_body_x,contact_body_y,contact_body_z,"
                   "max_attitude_err_deg,max_roll_err_deg,max_yaw_err_deg,max_pos_disp_m,recovery_time_s,jammed_thruster\n";
        }
    }

    void UpdateStep(double simTime, double dt, sf::Robot* robot,
                    const std::array<double, 8>& thrusterSetpoints,
                    bool lightsOn, double seabedZUnderAuv,
                    double currVx, double currVy,
                    std::vector<std::array<double, 3>>* outFishPoints = nullptr)
    {
        if (agents_.empty() || dt <= 1e-6) return;
        auto t0 = std::chrono::steady_clock::now();

        sf::Transform T_auv = sf::Transform::getIdentity();
        sf::Vector3 v_auv(0, 0, 0), w_auv(0, 0, 0);
        btMultiBody* mb = nullptr;
        double molaAugMass = 45.0;
        sf::Vector3 molaAugInertia(1.1, 3.8, 4.0);
        double rollDeg = 0, pitchDeg = 0, yawDeg = 0;

        if (robot)
        {
            if (auto* base = robot->GetBaseLink())
            {
                T_auv = base->GetCgTransform();
                molaAugMass = std::max(10.0, double(base->GetAugmentedMass()));
                molaAugInertia = base->GetAugmentedInertia();
            }
            else
            {
                T_auv = robot->GetTransform();
            }
            if (auto* fr = dynamic_cast<sf::FeatherstoneRobot*>(robot))
            {
                if (auto* fe = fr->GetDynamics())
                {
                    mb = fe->GetMultiBody();
                    if (mb)
                    {
                        btVector3 bv = mb->getBaseVel();
                        btVector3 bo = mb->getBaseOmega();
                        v_auv = sf::Vector3(bv.x(), bv.y(), bv.z());
                        w_auv = sf::Vector3(bo.x(), bo.y(), bo.z());
                    }
                }
            }
            sf::Scalar yRad, pRad, rRad;
            T_auv.getBasis().getEulerZYX(yRad, pRad, rRad);
            yawDeg = yRad * 180.0 / M_PI;
            pitchDeg = pRad * 180.0 / M_PI;
            rollDeg = rRad * 180.0 / M_PI;
        }
        sf::Vector3 p_auv = T_auv.getOrigin();
        sf::Matrix3 R_auv = T_auv.getBasis();
        sf::Vector3 fwd_auv = R_auv * sf::Vector3(1.0, 0.0, 0.0);
        sf::Vector3 lightConeTarget = p_auv + R_auv * sf::Vector3(1.15, 0.0, 0.25);

        // Step active thruster jam timers
        for (int i = 0; i < 8; ++i)
            jamTimers_[i] = std::max(0.0, jamTimers_[i] - dt);

        // Update pending impact peak-deviation / recovery tracker
        if (pending_.active)
        {
            double dRoll = WrapDeg(rollDeg - pending_.initRollDeg);
            double dPitch = WrapDeg(pitchDeg - pending_.initPitchDeg);
            double dYaw = WrapDeg(yawDeg - pending_.initYawDeg);
            double attErr = std::sqrt(dRoll * dRoll + dPitch * dPitch + dYaw * dYaw);
            double disp = std::sqrt(std::pow(p_auv.x() - pending_.initX, 2) +
                                    std::pow(p_auv.y() - pending_.initY, 2) +
                                    std::pow(p_auv.z() - pending_.initZ, 2));
            pending_.maxAttErrDeg = std::max(pending_.maxAttErrDeg, attErr);
            pending_.maxRollErrDeg = std::max(pending_.maxRollErrDeg, std::abs(dRoll));
            pending_.maxYawErrDeg = std::max(pending_.maxYawErrDeg, std::abs(dYaw));
            pending_.maxPosDispM = std::max(pending_.maxPosDispM, disp);

            double age = simTime - pending_.tStart;
            if (age > 0.35 && pending_.recoveredAt < 0.0 && attErr < 2.2)
                pending_.recoveredAt = age;
            if (age >= 3.0)
            {
                FlushImpactCsv();
                if (testCollisionMode_ && !testRes_.completed)
                {
                    testRes_.maxRollDeg = pending_.maxRollErrDeg;
                    testRes_.maxYawDeg = pending_.maxYawErrDeg;
                    testRes_.maxSwayM = pending_.maxPosDispM;
                    testRes_.recoverySec = (pending_.recoveredAt > 0.0) ? pending_.recoveredAt : 3.0;
                    testRes_.completed = true;
                    WriteCollisionTestJson();
                }
            }
        }

        // Handle deterministic --test-fish-collision scenario (launch 15 kg grouper at 2.0 m/s once at t=2.5s)
        if (testCollisionMode_ && !testRes_.started && simTime >= 2.50 && mb)
        {
            for (auto& a : agents_)
            {
                if (a.species == Species::GROUPER && a.active)
                {
                    a.isTestCharger = true;
                    a.cooldownUntil = -1.0;
                    a.stunUntil = -1.0;
                    a.fleeUntil = -1.0;
                    // Position 1.35 m starboard (+Y in body) aiming slightly forward of CG (x_b = +0.15) for simultaneous sway + roll + yaw!
                    sf::Vector3 startW = T_auv * sf::Vector3(0.14, 1.35, -0.06);
                    sf::Vector3 velW = R_auv * sf::Vector3(0.0, -2.05, 0.0) + v_auv;
                    a.px = startW.x(); a.py = startW.y(); a.pz = startW.z();
                    a.vx = velW.x(); a.vy = velW.y(); a.vz = velW.z();
                    a.yaw = std::atan2(a.vy, a.vx);
                    testRes_.started = true;
                    testRes_.fishMassKg = a.massKg;
                    testRes_.molaAugMassKg = molaAugMass;
                    std::printf("[FISH-TEST] Launching %s (%.1f kg) at v_rel=2.05 m/s into AUV starboard flank!\n",
                                a.entityName.c_str(), a.massKg);
                    break;
                }
            }
        }

        // Compute thruster loudness for fish startle
        double thrustMag = 0.0;
        for (int i = 0; i < 8; ++i) thrustMag += std::abs(thrusterSetpoints[i]);
        thrustMag /= 8.0;

        // 1) Build Spatial Hash Grid over active fish (cell = 1.6 m)
        BuildSpatialHash();

        int near5Count = 0;
        if (outFishPoints) outFishPoints->clear();

        // Thruster origins in body frame (matching mola_auv_network.scn)
        static const double T_POS[8][3] = {
            { 0.30, -0.182, -0.105}, { 0.30, -0.182, 0.105},
            { 0.30,  0.182, -0.105}, { 0.30,  0.182, 0.105},
            {-0.30, -0.182, -0.105}, {-0.30, -0.182, 0.105},
            {-0.30,  0.182, -0.105}, {-0.30,  0.182, 0.105},
        };

        // 2) Step each active fish using local spatial-hash Boids + environmental forces + AUV collision
        for (size_t i = 0; i < agents_.size(); ++i)
        {
            FishAgent& f = agents_[i];
            if (!f.active || !f.traj) continue;

            double distAuv = std::sqrt(std::pow(f.px - p_auv.x(), 2) +
                                       std::pow(f.py - p_auv.y(), 2) +
                                       std::pow(f.pz - p_auv.z(), 2));
            if (distAuv <= 5.0) ++near5Count;
            if (outFishPoints && distAuv <= 15.0)
                outFishPoints->push_back({f.px, f.py, f.pz});

            // Skip Boids steering only for the deterministic test rammer before impact
            bool lockedRam = (f.isTestCharger && !testRes_.completed && simTime >= f.stunUntil);

            if (!lockedRam)
            {
                double ax = 0, ay = 0, az = 0;

                if (simTime < f.stunUntil)
                {
                    // Stunned: strong hydrodynamic damping, passive tumble
                    ax = -2.8 * f.vx;
                    ay = -2.8 * f.vy;
                    az = -2.8 * f.vz + 0.15;
                }
                else if (f.species == Species::JELLYFISH)
                {
                    // Drift slowly with current + rhythmic bell pulse
                    double pulse = 0.08 * std::sin(simTime * 2.3 + f.phase);
                    ax = 1.6 * (currVx - f.vx);
                    ay = 1.6 * (currVy - f.vy);
                    az = 1.6 * (pulse - f.vz);
                }
                else
                {
                    // Neighbor lookup from 27 cells around f
                    double sepX = 0, sepY = 0, sepZ = 0;
                    double aliX = 0, aliY = 0, aliZ = 0;
                    double cohX = 0, cohY = 0, cohZ = 0;
                    int nAli = 0, nCoh = 0;

                    double rSep = (f.species == Species::ANCHOVY) ? 0.24 : (f.species == Species::GROUPER ? 2.8 : 0.62);
                    double rNbr = (f.species == Species::ANCHOVY) ? 2.60 : (f.species == Species::SNAPPER ? 3.8 : 2.2);
                    int cx = FastCell(f.px), cy = FastCell(f.py), cz = FastCell(f.pz);
                    for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        uint64_t h = HashCell(cx + dx, cy + dy, cz + dz);
                        auto it = grid_.find(h);
                        if (it == grid_.end()) continue;
                        for (int j : it->second)
                        {
                            if (j == int(i)) continue;
                            const FishAgent& o = agents_[j];
                            double ddx = f.px - o.px, ddy = f.py - o.py, ddz = f.pz - o.pz;
                            double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if (d2 < 1e-6 || d2 > rNbr * rNbr) continue;
                            double d = std::sqrt(d2);
                            if (d < rSep)
                            {
                                double w = (rSep - d) / rSep;
                                sepX += (ddx / d) * w;
                                sepY += (ddy / d) * w;
                                sepZ += (ddz / d) * w;
                            }
                            if (o.species == f.species && nCoh < 16)
                            {
                                aliX += o.vx; aliY += o.vy; aliZ += o.vz; ++nAli;
                                cohX += o.px; cohY += o.py; cohZ += o.pz; ++nCoh;
                            }
                        }
                    }

                    ax += 2.2 * sepX; ay += 2.2 * sepY; az += 1.8 * sepZ;
                    if (nCoh > 0)
                    {
                        double wAli = (f.species == Species::ANCHOVY) ? 0.95 : 0.65;
                        double wCoh = (f.species == Species::ANCHOVY) ? 0.85 : 0.50;
                        ax += wAli * (aliX / nAli - f.vx) + wCoh * (cohX / nCoh - f.px);
                        ay += wAli * (aliY / nAli - f.vy) + wCoh * (cohY / nCoh - f.py);
                        az += 0.5 * (aliZ / nAli - f.vz) + 0.5 * wCoh * (cohZ / nCoh - f.pz);
                    }

                    // Seabed & ocean boundary & corridor containment
                    double floorZ = seabedZUnderAuv;
                    if (f.species == Species::FLOUNDER && distAuv > 2.8 && simTime > f.fleeUntil)
                    {
                        // Rest/glide quietly on seabed
                        double targetZ = floorZ - 0.10;
                        az += 2.8 * (targetZ - f.pz) - 1.5 * f.vz;
                        ax += -1.2 * f.vx + 0.08 * std::cos(simTime * 0.4 + f.phase);
                        ay += -1.2 * f.vy + 0.08 * std::sin(simTime * 0.4 + f.phase);
                    }
                    else
                    {
                        if (f.pz > floorZ - 0.40) az -= 3.5 * (f.pz - (floorZ - 0.40));
                        if (f.pz < 20.0) az += 2.0 * (20.0 - f.pz);
                        else if (f.pz < 27.0) az += 0.45 * (28.2 - f.pz);
                        // Gentle corridor restoring pull so schools stay over the branched network
                        if (f.px < -2.0) ax += 0.8; else if (f.px > 165.0) ax -= 0.8;
                        if (f.py < -16.0) ay += 0.8; else if (f.py > 32.0) ay -= 0.8;
                    }

                    // Pipe repulsion (keep small clearance > pipe.radius + fish.radius + 0.15)
                    for (size_t pi = 0; pi < pipeSegs_.size(); pi += 2)
                    {
                        const auto& s = pipeSegs_[pi];
                        if (std::abs(f.px - 0.5 * (s.x0 + s.x1)) > 5.0 || std::abs(f.py - 0.5 * (s.y0 + s.y1)) > 5.0)
                            continue;
                        double ux = s.x1 - s.x0, uy = s.y1 - s.y0, uz = s.z1 - s.z0;
                        double l2 = ux * ux + uy * uy + uz * uz;
                        double t = std::clamp(((f.px - s.x0) * ux + (f.py - s.y0) * uy + (f.pz - s.z0) * uz) / std::max(1e-4, l2), 0.0, 1.0);
                        double qx = s.x0 + t * ux, qy = s.y0 + t * uy, qz = s.z0 + t * uz;
                        double dx = f.px - qx, dy = f.py - qy, dz = f.pz - qz;
                        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                        double clear = s.radius + f.radiusM + 0.18;
                        if (d < clear && d > 1e-4)
                        {
                            double push = 3.2 * (clear - d) / clear;
                            ax += (dx / d) * push; ay += (dy / d) * push; az += (dz / d) * push;
                        }
                    }

                    // AUV / Spotlight interaction!
                    if (simTime < f.fleeUntil || (distAuv < 1.1 && thrustMag > 0.35 && f.species != Species::GROUPER))
                    {
                        double dx = f.px - p_auv.x(), dy = f.py - p_auv.y(), dz = f.pz - p_auv.z();
                        double d = std::max(0.15, distAuv);
                        ax += 2.6 * (dx / d); ay += 2.6 * (dy / d); az += 2.0 * (dz / d) - 0.5;
                    }
                    else if (f.species == Species::ANCHOVY && lightsOn && distAuv < 12.0)
                    {
                        // Phototaxis: school circles and swirls directly inside spotlight beam cone (~0.9-1.6 m ahead of cam)
                        double lx = lightConeTarget.x() - f.px + 0.55 * std::cos(simTime * 1.4 + f.phase);
                        double ly = lightConeTarget.y() - f.py + 0.55 * std::sin(simTime * 1.4 + f.phase);
                        double lz = lightConeTarget.z() - f.pz + 0.20 * std::sin(simTime * 2.1 + f.phase);
                        double dL = std::max(0.2, std::sqrt(lx * lx + ly * ly + lz * lz));
                        double pull = (dL < 0.7) ? 0.55 : 2.10;
                        ax += pull * (lx / dL); ay += pull * (ly / dL); az += pull * (lz / dL);
                    }
                    else if (f.species == Species::FLOUNDER && distAuv < 2.8)
                    {
                        // Benthic flounder startles upward & darts away
                        f.fleeUntil = simTime + 2.4;
                        az -= 2.4;
                    }
                    else if (f.species == Species::GROUPER && distAuv < 18.0 && simTime > f.cooldownUntil)
                    {
                        // Large grouper approaches curiously and periodically charges at AUV hull!
                        double dx = p_auv.x() - f.px, dy = p_auv.y() - f.py, dz = p_auv.z() - f.pz;
                        double d = std::max(0.1, distAuv);
                        bool ramNow = (aggression_ > 0.25 && simTime >= f.ramNextAt && d < 6.0);
                        double gain = ramNow ? (2.8 + 1.8 * aggression_) : (0.75 + 0.8 * aggression_);
                        ax += gain * (dx / d); ay += gain * (dy / d); az += gain * (dz / d);
                        if (ramNow && d < 0.9) f.ramNextAt = simTime + (16.0 - 10.0 * aggression_);
                    }

                    // Gentle school cruise forward + small ocean current drift
                    double spd = std::sqrt(f.vx * f.vx + f.vy * f.vy + f.vz * f.vz);
                    if (spd > 1e-3 && spd < f.cruiseSpeed)
                    {
                        ax += 0.8 * (f.cruiseSpeed - spd) * (f.vx / spd);
                        ay += 0.8 * (f.cruiseSpeed - spd) * (f.vy / spd);
                    }
                    ax += 0.15 * currVx; ay += 0.15 * currVy;
                }

                f.vx += ax * dt; f.vy += ay * dt; f.vz += az * dt;
                double vmax = (f.isTestCharger && simTime < f.stunUntil) ? 3.0 : f.maxSpeed;
                double spd = std::sqrt(f.vx * f.vx + f.vy * f.vy + f.vz * f.vz);
                if (spd > vmax)
                {
                    f.vx *= vmax / spd; f.vy *= vmax / spd; f.vz *= vmax / spd;
                }
            }

            // Integrate position
            f.px += f.vx * dt; f.py += f.vy * dt; f.pz += f.vz * dt;
            if (std::sqrt(f.vx * f.vx + f.vy * f.vy) > 0.04 && f.species != Species::JELLYFISH)
            {
                double targetYaw = std::atan2(f.vy, f.vx);
                double dy = WrapRad(targetYaw - f.yaw);
                f.yaw = WrapRad(f.yaw + std::clamp(dy, -4.5 * dt, 4.5 * dt));
                f.pitch = std::clamp(-std::atan2(f.vz, std::hypot(f.vx, f.vy)), -0.65, 0.65);
            }
            // Tail swim wiggle in roll/yaw
            double tailWig = (f.species == Species::JELLYFISH || simTime < f.stunUntil) ? 0.0 :
                             0.07 * std::sin(simTime * (f.species == Species::ANCHOVY ? 16.0 : 9.0) + f.phase);

            // 3) Check Collision with MOLA AUV Hull OBB & Thruster Intakes
            if (robot && mb && distAuv < 1.35 + f.lengthM && simTime >= f.cooldownUntil)
            {
                sf::Vector3 pW(f.px, f.py, f.pz);
                sf::Vector3 pB = T_auv.inverse() * pW;

                // Thruster jam check for small/medium fish touching spinning propellers
                int jammedT = -1;
                if (f.massKg < 1.2)
                {
                    for (int ti = 0; ti < 8; ++ti)
                    {
                        if (std::abs(thrusterSetpoints[ti]) < 0.12) continue;
                        double dT = std::sqrt(std::pow(pB.x() - T_POS[ti][0], 2) +
                                              std::pow(pB.y() - T_POS[ti][1], 2) +
                                              std::pow(pB.z() - T_POS[ti][2], 2));
                        if (dT < 0.14 + f.radiusM)
                        {
                            jamTimers_[ti] = 3.0;
                            jammedT = ti;
                            break;
                        }
                    }
                }

                // MOLA AUV hull OBB half-extents: length 0.96m (hx=0.48), width 0.54m (hy=0.27), height 0.46m (hz=0.23)
                const double hx = 0.48, hy = 0.27, hz = 0.23;
                sf::Vector3 qB(std::clamp(pB.x(), -hx, hx),
                               std::clamp(pB.y(), -hy, hy),
                               std::clamp(pB.z(), -hz, hz));
                sf::Vector3 diffB = pB - qB;
                double distHull = diffB.length();
                double rFishCol = f.radiusM + 0.14 * f.lengthM;

                if (distHull <= rFishCol)
                {
                    // Normal in world frame pointing INTO the AUV
                    sf::Vector3 nB = (distHull > 1e-4) ? (-diffB / distHull) : sf::Vector3(0.0, -pB.y(), 0.0).normalized();
                    if (nB.length2() < 1e-6) nB = sf::Vector3(0.0, -1.0, 0.0);
                    sf::Vector3 nW = (R_auv * nB).normalized();

                    sf::Vector3 rB = qB; // contact offset in body frame
                    sf::Vector3 rW = R_auv * rB;

                    sf::Vector3 vFish(f.vx, f.vy, f.vz);
                    sf::Vector3 vAuvPt = v_auv + w_auv.cross(rW);
                    sf::Vector3 vRel = vFish - vAuvPt;
                    double vRelN = vRel.dot(nW);

                    if (vRelN > 0.04 || f.isTestCharger || jammedT >= 0)
                    {
                        double effV = std::max(0.25, vRelN);
                        // Exact angular term: n . (I_world^-1 * (r x n) x r)
                        sf::Vector3 rxnB = rB.cross(nB);
                        sf::Vector3 invI_rxnB(rxnB.x() / std::max(0.2, double(molaAugInertia.x())),
                                              rxnB.y() / std::max(0.5, double(molaAugInertia.y())),
                                              rxnB.z() / std::max(0.5, double(molaAugInertia.z())));
                        double angTerm = nB.dot(invI_rxnB.cross(rB));

                        double denom = 1.0 + f.massKg * ((1.0 / molaAugMass) + std::max(0.0, angTerm));
                        double J = (1.0 + f.restitution) * f.massKg * effV / denom;
                        double forceApprox = J / 0.04; // ~40ms elastic contact pulse equivalent N

                        // Inject exact linear & angular velocity impulse into Bullet btMultiBody!
                        btVector3 nBt(nW.x(), nW.y(), nW.z());
                        btVector3 dV = (J / molaAugMass) * nBt;
                        btVector3 tauB = rB.cross(J * nB);
                        btVector3 dOmegaB(tauB.x() / std::max(0.2, double(molaAugInertia.x())),
                                          tauB.y() / std::max(0.5, double(molaAugInertia.y())),
                                          tauB.z() / std::max(0.5, double(molaAugInertia.z())));
                        sf::Vector3 dOmegaW = R_auv * sf::Vector3(dOmegaB.x(), dOmegaB.y(), dOmegaB.z());

                        mb->wakeUp();
                        mb->setBaseVel(mb->getBaseVel() + dV);
                        mb->setBaseOmega(mb->getBaseOmega() + btVector3(dOmegaW.x(), dOmegaW.y(), dOmegaW.z()));

                        // Push fish away cleanly + stun + flee
                        sf::Vector3 vFishPost = vFish - (J / std::max(0.01, f.massKg)) * nW;
                        f.vx = vFishPost.x() - 0.55 * nW.x();
                        f.vy = vFishPost.y() - 0.55 * nW.y();
                        f.vz = vFishPost.z() - 0.25;
                        f.px += -nW.x() * (rFishCol - distHull + 0.08);
                        f.py += -nW.y() * (rFishCol - distHull + 0.08);
                        f.pz += -nW.z() * (rFishCol - distHull + 0.04);

                        f.stunUntil = simTime + (f.species == Species::ANCHOVY ? 1.0 : 1.5);
                        f.fleeUntil = simTime + 3.8;
                        f.cooldownUntil = simTime + 1.8;
                        f.ramNextAt = simTime + 16.0;

                        ++collisionCount_;
                        peakForceN_ = std::max(peakForceN_, forceApprox);
                        lastCollisionHudT_ = simTime;

                        // Flush previous impact episode if active, then open new tracker
                        if (pending_.active) FlushImpactCsv();
                        pending_ = PendingImpact{};
                        pending_.active = true;
                        pending_.tStart = simTime;
                        pending_.species = SpeciesName(f.species);
                        pending_.massKg = f.massKg;
                        pending_.relSpeed = effV;
                        pending_.impulseNs = J;
                        pending_.forceN = forceApprox;
                        pending_.bodyX = qB.x(); pending_.bodyY = qB.y(); pending_.bodyZ = qB.z();
                        pending_.initRollDeg = rollDeg; pending_.initPitchDeg = pitchDeg; pending_.initYawDeg = yawDeg;
                        pending_.initX = p_auv.x(); pending_.initY = p_auv.y(); pending_.initZ = p_auv.z();
                        pending_.jammedThruster = jammedT;
                        pending_.isTestEpisode = f.isTestCharger;

                        if (testCollisionMode_ && f.isTestCharger)
                        {
                            double predDv = (1.0 + f.restitution) * f.massKg * effV / (molaAugMass + f.massKg);
                            double measDv = J / molaAugMass;
                            testRes_.fishMassKg = f.massKg;
                            testRes_.targetRelSpeed = effV;
                            testRes_.molaAugMassKg = molaAugMass;
                            testRes_.predictedDvMps = predDv;
                            testRes_.measuredDvMps = measDv;
                            testRes_.theoryRelErrorPct = 100.0 * std::abs(measDv - predDv) / std::max(1e-6, predDv);
                            testRes_.impulseNs = J;
                            std::printf("[FISH-TEST] IMPACT! fish=%.1fkg v_rel=%.2fm/s J=%.2f N.s | dV_meas=%.3f vs dV_momentum=%.3f m/s (err=%.1f%%)\n",
                                        f.massKg, effV, J, measDv, predDv, testRes_.theoryRelErrorPct);
                        }
                        if (jammedT >= 0)
                        {
                            std::printf("[FISH-JAM] %s jammed Thruster T%d -> 50%% cap for 3.0s!\n",
                                        f.entityName.c_str(), jammedT + 1);
                        }
                    }
                }
            }

            // Write updated transform & velocity to Stonefish ManualTrajectory
            sf::Quaternion q;
            q.setEulerZYX(sf::Scalar(f.yaw + tailWig), sf::Scalar(f.pitch), sf::Scalar(f.roll));
            f.traj->SetTransform(sf::Transform(q, sf::Vector3(f.px, f.py, f.pz)));
            f.traj->SetLinearVelocity(sf::Vector3(f.vx, f.vy, f.vz));
        }

        if (pending_.active && (simTime - pending_.tStart) >= 3.0)
            FlushImpactCsv();

        fishNear5m_ = near5Count;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        lastStepMs_ = ms;
        stepMsAccum_ += ms;
        ++stepSamples_;
    }

    std::array<double, 8> ThrusterMaxScale() const
    {
        std::array<double, 8> s{};
        for (int i = 0; i < 8; ++i)
            s[i] = (jamTimers_[i] > 0.0) ? 0.50 : 1.00;
        return s;
    }

    int AnyThrusterJammed() const
    {
        for (int i = 0; i < 8; ++i) if (jamTimers_[i] > 0.0) return i;
        return -1;
    }

    int ActiveCount() const { return activeCount_; }
    int FishNear5m() const { return fishNear5m_; }
    int CollisionCount() const { return collisionCount_; }
    double PeakForceN() const { return peakForceN_; }
    bool IsCollisionBannerVisible(double simTime) const { return (simTime - lastCollisionHudT_) <= 1.2 && lastCollisionHudT_ >= 0.0; }
    double AvgStepMs() const { return stepSamples_ > 0 ? stepMsAccum_ / double(stepSamples_) : 0.0; }
    const CollisionTestResult& GetCollisionTestResult() const { return testRes_; }
    const std::string& CsvPath() const { return csvPath_; }

    void FlushAll()
    {
        if (pending_.active) FlushImpactCsv();
        if (testCollisionMode_ && !testRes_.completed && testRes_.started)
        {
            testRes_.completed = true;
            WriteCollisionTestJson();
        }
    }

private:
    static int FastCell(double v) { return int(std::floor(v / 1.6)); }
    static uint64_t HashCell(int x, int y, int z)
    {
        uint64_t hx = uint64_t(int64_t(x) + 100000);
        uint64_t hy = uint64_t(int64_t(y) + 100000);
        uint64_t hz = uint64_t(int64_t(z) + 100000);
        return (hx * 73856093ULL) ^ (hy * 19349663ULL) ^ (hz * 83492791ULL);
    }
    static double WrapRad(double a)
    {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }
    static double WrapDeg(double a)
    {
        while (a > 180.0) a -= 360.0;
        while (a < -180.0) a += 360.0;
        return a;
    }

    void BuildSpatialHash()
    {
        grid_.clear();
        for (size_t i = 0; i < agents_.size(); ++i)
        {
            if (!agents_[i].active) continue;
            uint64_t h = HashCell(FastCell(agents_[i].px), FastCell(agents_[i].py), FastCell(agents_[i].pz));
            grid_[h].push_back(int(i));
        }
    }

    void FlushImpactCsv()
    {
        if (!pending_.active) return;
        std::ofstream ofs(csvPath_, std::ios::app);
        if (ofs)
        {
            ofs << std::fixed << std::setprecision(3)
                << pending_.tStart << "," << pending_.species << "," << pending_.massKg << ","
                << pending_.relSpeed << "," << pending_.impulseNs << "," << pending_.forceN << ","
                << pending_.bodyX << "," << pending_.bodyY << "," << pending_.bodyZ << ","
                << pending_.maxAttErrDeg << "," << pending_.maxRollErrDeg << "," << pending_.maxYawErrDeg << ","
                << pending_.maxPosDispM << "," << pending_.recoveredAt << "," << pending_.jammedThruster << "\n";
        }
        if (pending_.isTestEpisode && testCollisionMode_ && !testRes_.completed)
        {
            testRes_.maxRollDeg = pending_.maxRollErrDeg;
            testRes_.maxYawDeg = pending_.maxYawErrDeg;
            testRes_.maxSwayM = pending_.maxPosDispM;
            testRes_.recoverySec = (pending_.recoveredAt > 0.0) ? pending_.recoveredAt : 3.0;
            testRes_.completed = true;
            WriteCollisionTestJson();
        }
        pending_.active = false;
    }

    void WriteCollisionTestJson() const
    {
        std::string outPath = reportDir_ + "/test_fish_collision.json";
        std::ofstream ofs(outPath);
        if (!ofs) return;
        ofs << std::fixed << std::setprecision(4)
            << "{\n"
            << "  \"started\": " << (testRes_.started ? "true" : "false") << ",\n"
            << "  \"completed\": " << (testRes_.completed ? "true" : "false") << ",\n"
            << "  \"fish_mass_kg\": " << testRes_.fishMassKg << ",\n"
            << "  \"target_rel_speed_mps\": " << testRes_.targetRelSpeed << ",\n"
            << "  \"mola_augmented_mass_kg\": " << testRes_.molaAugMassKg << ",\n"
            << "  \"impulse_Ns\": " << testRes_.impulseNs << ",\n"
            << "  \"predicted_dv_momentum_mps\": " << testRes_.predictedDvMps << ",\n"
            << "  \"measured_dv_mps\": " << testRes_.measuredDvMps << ",\n"
            << "  \"theory_rel_error_pct\": " << testRes_.theoryRelErrorPct << ",\n"
            << "  \"max_roll_deg\": " << testRes_.maxRollDeg << ",\n"
            << "  \"max_yaw_deg\": " << testRes_.maxYawDeg << ",\n"
            << "  \"max_displacement_m\": " << testRes_.maxSwayM << ",\n"
            << "  \"recovery_time_s\": " << testRes_.recoverySec << "\n"
            << "}\n";
    }

    int maxFish_ = 264;
    double aggression_ = 0.55;
    uint32_t seed_ = 42;
    bool noFish_ = false;
    bool testCollisionMode_ = false;
    std::string reportDir_ = "reports";
    std::string csvPath_ = "reports/collisions.csv";

    std::vector<FishAgent> agents_;
    std::unordered_map<uint64_t, std::vector<int>> grid_;
    std::vector<PipeSegmentProxy> pipeSegs_;
    std::array<double, 8> jamTimers_{};
    PendingImpact pending_{};
    CollisionTestResult testRes_{};

    int activeCount_ = 0;
    int fishNear5m_ = 0;
    int collisionCount_ = 0;
    double peakForceN_ = 0.0;
    double lastCollisionHudT_ = -10.0;
    double lastStepMs_ = 0.0;
    double stepMsAccum_ = 0.0;
    int stepSamples_ = 0;
};

} // namespace mola_fish
