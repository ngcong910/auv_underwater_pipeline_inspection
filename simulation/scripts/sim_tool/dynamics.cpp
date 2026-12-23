// auv_sim_tool dynamics: open-loop run of one robot without graphics, fixed step, as fast as possible.
#include "common.h"

#include <core/ConsoleSimulationApp.h>
#include <core/Robot.h>
#include <core/SimulationManager.h>

#include <BulletCollision/CollisionShapes/btCompoundShape.h>
#include <actuators/Thruster.h>
#include <entities/SolidEntity.h>
#include <entities/forcefields/Jet.h>
#include <entities/forcefields/Ocean.h>
#include <entities/forcefields/Uniform.h>
#include <entities/solids/Compound.h>
#include <sensors/Sample.h>
#include <sensors/scalar/DVL.h>
#include <sensors/scalar/IMU.h>
#include <sensors/scalar/Pressure.h>

#include <chrono>
#include <cmath>

namespace simtool
{

namespace
{

struct DynamicsOptions
{
    std::string dataDir, scenario, out, schedule, info, robot;
    double duration = 20, dt = 0.01, logDt = 0.02;
    bool sendOnce = false;
    bool currents = false;
    unsigned int noiseSeed = 1;
};

/// Piecewise constant thruster setpoints, normalised to [-1, 1].
struct Schedule
{
    std::vector<double> start;
    std::vector<std::vector<double>> setpoints;
};

/// The random generator behind all sensor noise is a protected static member of sf::Sensor.
/// It is seeded from the operating system, which would make every run different.
struct SensorNoise : sf::Sensor
{
    static void Seed(unsigned int seed) { randomGenerator.seed(seed); }
};

class DynamicsManager : public sf::SimulationManager
{
public:
    DynamicsManager(double stepsPerSecond, const DynamicsOptions& options) : sf::SimulationManager(stepsPerSecond), options_(options) {}

    void BuildScenario() override
    {
        SensorNoise::Seed(options_.noiseSeed);
        ToolScenarioParser::Skip skip; // lights, cameras and sonars abort the library when there is no OpenGL
        skip.lights = true;
        skip.visionSensors = true;
        parser_ = std::make_unique<ToolScenarioParser>(this, skip);
        parser_->Load(options_.scenario);
        if(sf::Ocean* ocean = GetOcean())
        {
            if(options_.currents)
                ocean->EnableVelocityFields();
            else
                ocean->DisableVelocityFields();
        }
        FindRobot();
    }

    sf::Robot* robot = nullptr;
    std::vector<sf::Thruster*> thrusters; ///< in the order of the scenario file: T1..T8
    sf::IMU* imu = nullptr;
    sf::Pressure* pressure = nullptr;
    sf::DVL* dvl = nullptr;

    const ToolScenarioParser& Parser() const { return *parser_; }

private:
    void FindRobot()
    {
        robot = GetRobot(options_.robot);
        if(robot == nullptr)
        {
            std::string names;
            for(unsigned int i = 0; sf::Robot* r = GetRobot(i); ++i)
                names += (names.empty() ? "" : ", ") + r->GetName();
            throw ToolError("robot '" + options_.robot + "' is not in the scenario (found: " + (names.empty() ? "none" : names) + ")");
        }
        for(size_t i = 0; sf::Actuator* a = robot->GetActuator(i); ++i)
            if(auto* thruster = dynamic_cast<sf::Thruster*>(a))
                thrusters.push_back(thruster);
        for(size_t i = 0; sf::Sensor* s = robot->GetSensor(i); ++i)
        {
            if(imu == nullptr)
                imu = dynamic_cast<sf::IMU*>(s);
            if(pressure == nullptr)
                pressure = dynamic_cast<sf::Pressure*>(s);
            if(dvl == nullptr)
                dvl = dynamic_cast<sf::DVL*>(s);
        }
    }

    DynamicsOptions options_;
    std::unique_ptr<ToolScenarioParser> parser_;
};

/// Pose of the body origin in NED and velocities of the body origin in the body frame.
struct BodyState
{
    sf::Vector3 position, linear, angular;
    double roll = 0, pitch = 0, yaw = 0;

    explicit BodyState(sf::SolidEntity* link)
    {
        const sf::Transform origin = link->GetOTransform();
        const sf::Vector3 lever = origin.getOrigin() - link->GetCgTransform().getOrigin();
        const sf::Matrix3 toBody = origin.getBasis().transpose();
        position = origin.getOrigin();
        linear = toBody * link->GetLinearVelocityInLocalPoint(lever);
        angular = toBody * link->GetAngularVelocity();
        RollPitchYaw(origin.getBasis(), roll, pitch, yaw);
    }
};

/// Runs all steps on the main thread: no real-time clock, no second thread, the same result every time.
class DynamicsApp : public sf::ConsoleSimulationApp
{
public:
    DynamicsApp(const DynamicsOptions& options, const Schedule& schedule, long steps, long logEvery, std::unique_ptr<DynamicsManager> manager)
        : sf::ConsoleSimulationApp("auv_sim_tool dynamics", options.dataDir, std::move(manager)), options_(options), schedule_(schedule),
          steps_(steps), logEvery_(logEvery)
    {
        SetMaxPhysicsThreads(1);
    }

    double wallSeconds = 0;

protected:
    void LoopInternal() override
    {
        DynamicsManager& sim = *static_cast<DynamicsManager*>(GetSimulationManager());
        if(!options_.info.empty())
            WriteTextFile(options_.info, InfoJson(sim));
        CheckSchedule(sim);

        CsvWriter log(options_.out, LogHeader(sim.thrusters.size()));
        const auto begin = std::chrono::steady_clock::now();
        size_t row = 0;       // rows of the schedule that have started
        for(long step = 0;; ++step)
        {
            const double t = step * options_.dt;
            if(step % logEvery_ == 0 || step == steps_)
                LogRow(log, t, sim);
            if(step == steps_)
                break;
            bool started = false;
            while(row < schedule_.start.size() && schedule_.start[row] <= t + 1e-9)
            {
                ++row;
                started = true;
            }
            if(row > 0 && (started || !options_.sendOnce))
                for(size_t i = 0; i < sim.thrusters.size(); ++i)
                    sim.thrusters[i]->SetSetpoint(schedule_.setpoints[row - 1][i]);
            StepSimulation();
        }
        wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        log.Close();

        const double expected = steps_ * options_.dt;
        if(std::fabs(sim.GetSimulationTime() - expected) > 1e-6 * (1 + expected))
            throw ToolError(Format("the library simulated %.6f s instead of %.6f s", sim.GetSimulationTime(), expected));
        Quit();
    }

private:
    void CheckSchedule(const DynamicsManager& sim) const
    {
        if(schedule_.setpoints.empty())
            return;
        if(schedule_.setpoints.front().size() != sim.thrusters.size())
            throw ToolError(Format("the schedule has %zu setpoint columns but the robot has %zu thrusters",
                                   schedule_.setpoints.front().size(), sim.thrusters.size()));
    }

    static std::vector<std::string> LogHeader(size_t thrusters)
    {
        std::vector<std::string> header = {"t", "x", "y", "z", "roll", "pitch", "yaw", "u", "v", "w", "p", "q", "r"};
        for(const char* name : {"sp", "om", "th", "tq"})
            for(size_t i = 1; i <= thrusters; ++i)
                header.push_back(name + std::to_string(i));
        for(const char* name : {"imu_roll", "imu_pitch", "imu_yaw", "imu_p", "imu_q", "imu_r", "imu_ax", "imu_ay", "imu_az", "pressure",
                                "dvl_vx", "dvl_vy", "dvl_vz", "dvl_alt"})
            header.push_back(name);
        return header;
    }

    static void LogSensor(CsvWriter& log, const sf::ScalarSensor* sensor, size_t channels)
    {
        for(size_t i = 0; i < channels; ++i)
        {
            if(sensor != nullptr)
                log.Num(sensor->GetLastValue(i));
            else
                log.Empty();
        }
    }

    static void LogRow(CsvWriter& log, double t, DynamicsManager& sim)
    {
        const BodyState s(sim.robot->GetBaseLink());
        if(!std::isfinite(s.position.length2()) || !std::isfinite(s.linear.length2()))
            throw ToolError(Format("the simulation diverged at t = %.3f s", t));
        log.Num(t, 12);
        log.Num(s.position.x()).Num(s.position.y()).Num(s.position.z()).Num(s.roll).Num(s.pitch).Num(s.yaw);
        log.Num(s.linear.x()).Num(s.linear.y()).Num(s.linear.z()).Num(s.angular.x()).Num(s.angular.y()).Num(s.angular.z());
        for(const sf::Thruster* th : sim.thrusters)
            log.Num(th->GetSetpoint() / const_cast<sf::Thruster*>(th)->GetSetpointLimit());
        for(const sf::Thruster* th : sim.thrusters)
            log.Num(th->GetOmega());
        for(const sf::Thruster* th : sim.thrusters)
            log.Num(th->GetThrust());
        for(const sf::Thruster* th : sim.thrusters)
            log.Num(th->GetTorque());
        LogSensor(log, sim.imu, 9);
        LogSensor(log, sim.pressure, 1);
        LogSensor(log, sim.dvl, 4);
        log.EndRow();
    }

    // ----------------------------------------------------------------------------------------------------
    // --info
    // ----------------------------------------------------------------------------------------------------

    struct Part
    {
        sf::SolidEntity* solid;
        sf::Transform origin; ///< pose of the part origin in the body frame
        bool external;
    };

    static std::vector<Part> Parts(DynamicsManager& sim)
    {
        std::vector<Part> parts;
        sf::SolidEntity* link = sim.robot->GetBaseLink();
        if(auto* compound = dynamic_cast<sf::Compound*>(link))
            for(unsigned int i = 0; i < sim.Parser().PartCount(link->GetName()); ++i)
            {
                const sf::CompoundPart& p = compound->GetPart(i);
                parts.push_back({p.solid.get(), p.origin, p.isExternal});
            }
        else
            parts.push_back({link, sf::I4(), true});
        return parts;
    }

    static const char* PhysicsName(sf::PhysicsMode mode)
    {
        switch(mode)
        {
            case sf::PhysicsMode::DISABLED: return "disabled";
            case sf::PhysicsMode::SURFACE: return "surface";
            case sf::PhysicsMode::FLOATING: return "floating";
            case sf::PhysicsMode::SUBMERGED: return "submerged";
            case sf::PhysicsMode::AERODYNAMIC: return "aerodynamic";
        }
        return "unknown";
    }

    /// Damping force and torque about the CG, in the body frame, for a motion of the CG in still water.
    /// Uses the functions of the library itself, so it is exactly what the simulation applies when submerged.
    static std::pair<sf::Vector3, sf::Vector3> Drag(DynamicsManager& sim, const std::vector<Part>& parts, const sf::Vector3& v, const sf::Vector3& w)
    {
        sf::SolidEntity* link = sim.robot->GetBaseLink();
        const sf::Transform cg = link->GetCgTransform();
        const sf::Transform origin = link->GetOTransform();
        const sf::Matrix3 toBody = origin.getBasis().transpose();
        sf::Vector3 force(0, 0, 0), torque(0, 0, 0);
        for(const Part& p : parts)
        {
            const sf::PhysicsMode mode = p.solid->GetPhysicsMode();
            if(!p.external || (mode != sf::PhysicsMode::SUBMERGED && mode != sf::PhysicsMode::FLOATING))
                continue;
            sf::Vector3 fq(0, 0, 0), tq(0, 0, 0), ff(0, 0, 0), tf(0, 0, 0), cd, cf;
            sf::SolidEntity::ComputeHydrodynamicForcesSubmerged(p.solid->GetPhysicsMesh(), sim.GetOcean(), cg, origin * p.origin * p.solid->GetO2CTransform(),
                                                                origin.getBasis() * v, origin.getBasis() * w, fq, tq, ff, tf);
            p.solid->GetHydrodynamicCoefficients(cd, cf);
            sf::SolidEntity::CorrectHydrodynamicForces(sim.GetOcean(), fq, tq, ff, tf, cd, cf, origin * p.origin);
            force += fq + ff;
            torque += tq + tf;
        }
        return {toBody * force, toBody * torque};
    }

    static std::string DragTable(DynamicsManager& sim, const std::vector<Part>& parts, bool currents)
    {
        sf::Ocean* ocean = sim.GetOcean();
        if(ocean == nullptr)
            return "null";
        ocean->DisableVelocityFields();
        const std::vector<double> speeds = {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0};
        const char* linearNames[] = {"surge_N", "sway_N", "heave_N"};
        const char* angularNames[] = {"roll_Nm", "pitch_Nm", "yaw_Nm"};
        std::string text = "{\n      \"note\": \"resistance to a pure motion of the centre of gravity along or about one body axis, still water, fully submerged\",\n";
        text += "      \"speed_m_per_s_or_rad_per_s\": [";
        for(size_t i = 0; i < speeds.size(); ++i)
            text += (i ? ", " : "") + JsonNum(speeds[i]);
        text += "]";
        for(int kind = 0; kind < 2; ++kind)
            for(int axis = 0; axis < 3; ++axis)
            {
                text += std::string(",\n      \"") + (kind == 0 ? linearNames : angularNames)[axis] + "\": [";
                for(size_t i = 0; i < speeds.size(); ++i)
                {
                    sf::Vector3 motion(0, 0, 0);
                    motion[axis] = speeds[i];
                    const auto drag = kind == 0 ? Drag(sim, parts, motion, sf::V0()) : Drag(sim, parts, sf::V0(), motion);
                    text += (i ? ", " : "") + JsonNum(kind == 0 ? -drag.first[axis] : -drag.second[axis], 6);
                }
                text += "]";
            }
        if(currents)
            ocean->EnableVelocityFields();
        return text + "\n    }";
    }

    std::string InfoJson(DynamicsManager& sim) const
    {
        sf::SolidEntity* link = sim.robot->GetBaseLink();
        const sf::Transform cgInBody = link->GetCG2OTransform().inverse(); // pose of the CG frame (principal axes) in the body frame
        const sf::Matrix3& axes = cgInBody.getBasis();
        const sf::Vector3 principal = link->GetInertia();
        const sf::Matrix3 diagonal(principal.x(), 0, 0, 0, principal.y(), 0, 0, 0, principal.z());
        const double g = sim.GetGravity().z();
        const double density = sim.GetOcean() != nullptr ? sim.GetOcean()->GetLiquid().density : 0.0;
        const std::vector<Part> parts = Parts(sim);
        const BodyState state(link);

        std::string j = "{\n";
        j += "  \"scenario\": " + JsonStr(options_.scenario) + ",\n";
        j += "  \"robot\": " + JsonStr(sim.robot->GetName()) + ",\n";
        j += "  \"dt_s\": " + JsonNum(options_.dt) + ",\n";
        j += "  \"gravity_m_per_s2\": " + JsonNum(g) + ",\n";
        j += "  \"water_density_kg_per_m3\": " + (sim.GetOcean() != nullptr ? JsonNum(density) : std::string("null")) + ",\n";
        j += "  \"base_link\": {\n";
        j += "    \"name\": " + JsonStr(link->GetName()) + ",\n";
        j += "    \"physics\": " + JsonStr(PhysicsName(link->GetPhysicsMode())) + ",\n";
        j += "    \"mass_kg\": " + JsonNum(link->GetMass()) + ",\n";
        j += "    \"augmented_mass_kg\": " + JsonNum(link->GetAugmentedMass()) + ",\n";
        j += "    \"added_mass_kg\": " + JsonVec(link->GetAddedMass()) + ",\n";
        j += "    \"inertia_body_axes_about_cg_kg_m2\": " + JsonMat(axes * diagonal * axes.transpose()) + ",\n";
        j += "    \"inertia_principal_kg_m2\": " + JsonVec(principal) + ",\n";
        j += "    \"principal_axes_in_body\": " + JsonMat(axes) + ",\n";
        j += "    \"volume_m3\": " + JsonNum(link->GetVolume()) + ",\n";
        j += "    \"surface_m2\": " + JsonNum(link->GetSurface()) + ",\n";
        j += "    \"cg_in_body_m\": " + JsonVec(cgInBody.getOrigin()) + ",\n";
        j += "    \"cb_in_body_m\": " + JsonVec(cgInBody * link->GetCb()) + ",\n";
        j += "    \"weight_N\": " + JsonNum(link->GetMass() * g) + ",\n";
        j += "    \"buoyancy_submerged_N\": " + JsonNum(link->IsBuoyant() ? link->GetVolume() * density * g : 0.0) + ",\n";
        j += "    \"parts\": [";
        for(size_t i = 0; i < parts.size(); ++i)
        {
            sf::Vector3 cd, cf;
            parts[i].solid->GetHydrodynamicCoefficients(cd, cf);
            const bool wet = parts[i].external && (parts[i].solid->GetPhysicsMode() == sf::PhysicsMode::SUBMERGED ||
                                                   parts[i].solid->GetPhysicsMode() == sf::PhysicsMode::FLOATING);
            j += std::string(i ? "," : "") + "\n      {\"name\": " + JsonStr(parts[i].solid->GetName());
            j += std::string(", \"external\": ") + (parts[i].external ? "true" : "false");
            j += ", \"physics\": " + JsonStr(PhysicsName(parts[i].solid->GetPhysicsMode()));
            j += std::string(", \"buoyant\": ") + (parts[i].solid->IsBuoyant() ? "true" : "false");
            j += ", \"mass_kg\": " + JsonNum(parts[i].solid->GetMass());
            j += ", \"volume_m3\": " + JsonNum(parts[i].solid->GetVolume());
            // Only external submerged parts add mass; the compound uses the mean of the three axis values for every axis
            const sf::Vector3 added = parts[i].solid->GetAddedMass();
            const bool counts = parts[i].external && parts[i].solid->GetPhysicsMode() == sf::PhysicsMode::SUBMERGED;
            j += ", \"added_mass_contribution_kg\": " + JsonNum(counts ? (added.x() + added.y() + added.z()) / 3 : 0.0);
            j += ", \"quadratic_drag\": " + (wet ? JsonVec(cd) : std::string("null"));
            j += ", \"viscous_drag\": " + (wet ? JsonVec(cf) : std::string("null")) + "}";
        }
        j += "\n    ],\n";
        j += "    \"drag\": " + DragTable(sim, parts, options_.currents) + "\n";
        j += "  },\n";

        j += "  \"start_pose\": {\"position_ned_m\": " + JsonVec(state.position) + ", \"roll_pitch_yaw_rad\": " +
             JsonVec(sf::Vector3(state.roll, state.pitch, state.yaw)) + "},\n";
        j += "  \"thruster_count\": " + std::to_string(sim.thrusters.size()) + ",\n";
        j += "  \"thrusters\": [";
        for(size_t i = 0; i < sim.thrusters.size(); ++i)
        {
            sf::Thruster* th = sim.thrusters[i];
            const sf::Transform frame = link->GetOTransform().inverse() * th->GetActuatorFrame();
            j += std::string(i ? "," : "") + "\n    {\"index\": " + std::to_string(i + 1) + ", \"name\": " + JsonStr(th->GetName());
            j += ", \"position_m\": " + JsonVec(frame.getOrigin()) + ", \"direction\": " + JsonVec(frame.getBasis().getColumn(0));
            j += ", \"diameter_m\": " + JsonNum(th->GetPropellerDiameter());
            j += std::string(", \"right_handed\": ") + (th->IsPropellerRight() ? "true" : "false");
            j += ", \"max_setpoint\": " + JsonNum(th->GetSetpointLimit()) + "}";
        }
        j += "\n  ],\n";
        std::string sensors;
        for(size_t i = 0; sf::Sensor* s = sim.robot->GetSensor(i); ++i)
            sensors += (sensors.empty() ? "" : ", ") + JsonStr(s->GetName());
        j += "  \"sensors\": [" + sensors + "],\n";

        j += std::string("  \"currents_enabled\": ") + (options_.currents ? "true" : "false") + ",\n";
        j += "  \"currents\": [";
        if(sf::Ocean* ocean = sim.GetOcean())
            for(size_t i = 0; sf::VelocityField* field = ocean->GetVelocityField(i); ++i)
            {
                j += i ? ", " : "";
                if(auto* uniform = dynamic_cast<sf::Uniform*>(field))
                    j += "{\"type\": \"uniform\", \"velocity_ned_m_per_s\": " + JsonVec(uniform->GetVelocity()) + "}";
                else if(auto* jet = dynamic_cast<sf::Jet*>(field))
                    j += "{\"type\": \"jet\", \"outlet_velocity_m_per_s\": " + JsonNum(jet->GetOutletVelocity()) + "}";
                else
                    j += "{\"type\": \"other\"}";
            }
        j += "],\n";
        j += "  \"current_at_start_ned_m_per_s\": " +
             (sim.GetOcean() != nullptr ? JsonVec(sim.GetOcean()->GetFluidVelocity(state.position)) : std::string("null")) + "\n}\n";
        return j;
    }

    DynamicsOptions options_;
    Schedule schedule_;
    long steps_, logEvery_;
};

Schedule ReadSchedule(const std::string& path)
{
    const CsvTable table = CsvTable::Read(path);
    if(table.Header().front() != "t")
        throw ToolError(path + ": the first column must be t");
    std::vector<std::string> columns;
    for(size_t i = 1; i < table.Header().size(); ++i)
    {
        columns.push_back("u" + std::to_string(i));
        if(table.Header()[i] != columns.back())
            throw ToolError(path + ": the header must be t,u1,u2,... but column " + std::to_string(i + 1) + " is '" + table.Header()[i] + "'");
    }
    Schedule schedule;
    for(size_t row = 0; row < table.Rows(); ++row)
    {
        const double t = table.Number(row, "t");
        if(t < 0 || (!schedule.start.empty() && t <= schedule.start.back()))
            throw ToolError(table.Where(row) + ": times must not be negative and must increase");
        std::vector<double> u;
        for(const std::string& column : columns)
        {
            u.push_back(table.Number(row, column));
            if(std::fabs(u.back()) > 1)
                throw ToolError(table.Where(row) + ": setpoints are normalised and must be between -1 and 1");
        }
        schedule.start.push_back(t);
        schedule.setpoints.push_back(u);
    }
    if(schedule.start.empty())
        throw ToolError(path + " has no rows");
    return schedule;
}

} // namespace

void PrintDynamicsHelp()
{
    Out("auv_sim_tool dynamics --data DIR --scenario FILE --out FILE.csv\n"
        "    [--schedule FILE.csv]          header t,u1,...,u8: normalised setpoints from time t on (none = powered off)\n"
        "    [--duration 20] [--dt 0.01] [--log-dt 0.02]   seconds\n"
        "    [--robot auv]\n"
        "    [--send continuous|once]       once = only when a schedule row starts (tests the thruster watchdog)\n"
        "    [--currents 0|1]               1 = apply the <current> elements of the scenario\n"
        "    [--info FILE.json]             mass, inertia, volume, CG, CB, drag, thrusters and currents as the library sees them\n"
        "    [--noise-seed 1]               seed of the sensor noise, the same seed gives the same log\n");
}

int RunDynamics(int argc, char** argv)
{
    const Args args(argc, argv, 2,
                    {"data", "scenario", "out", "schedule", "duration", "dt", "log-dt", "robot", "send", "currents", "info", "noise-seed"}, {});
    DynamicsOptions o;
    o.dataDir = DataDirectory(args.Str("data"));
    o.scenario = ScenarioPath(args.Str("scenario"), o.dataDir);
    o.out = args.Str("out");
    o.schedule = args.Str("schedule", "");
    o.info = args.Str("info", "");
    o.robot = args.Str("robot", "auv");
    o.duration = args.Num("duration", o.duration, 0, 1e6);
    o.dt = args.Num("dt", o.dt, 1e-5, 0.1);
    o.logDt = args.Num("log-dt", o.logDt, 1e-5, 1e6);
    o.sendOnce = args.Choice("send", "continuous", {"continuous", "once"}) == "once";
    o.currents = args.Choice("currents", "0", {"0", "1"}) == "1";
    o.noiseSeed = static_cast<unsigned int>(args.Num("noise-seed", 1, 0, 4294967295.0));

    // The library stores the step in whole microseconds
    const long microseconds = std::lround(o.dt * 1e6);
    if(std::fabs(microseconds * 1e-6 - o.dt) > 1e-9)
        throw ToolError("option --dt must be a whole number of microseconds");
    o.dt = sf::Scalar(microseconds) / sf::Scalar(1000000.0);
    const long steps = std::lround(o.duration / o.dt);
    const long logEvery = std::max(1L, std::lround(o.logDt / o.dt));
    if(std::fabs(logEvery * o.dt - o.logDt) > 1e-9)
        Note("--log-dt is rounded to %g s, a multiple of the time step", logEvery * o.dt);
    const Schedule schedule = o.schedule.empty() ? Schedule() : ReadSchedule(o.schedule);

    // The tiny offset keeps the library from truncating the step to one microsecond less
    const double stepsPerSecond = 1e6 / (microseconds + 1e-3);
    DynamicsApp& app = *new DynamicsApp(o, schedule, steps, logEvery, std::make_unique<DynamicsManager>(stepsPerSecond, o)); // never deleted, see main()
    app.Run(true, false, o.dt);
    Out("dynamics: %.3f s simulated in %.2f s, %ld steps, log %s\n", steps * o.dt, app.wallSeconds, steps, o.out.c_str());
    return 0;
}

} // namespace simtool
