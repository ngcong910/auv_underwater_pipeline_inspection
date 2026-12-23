// auv_sim_tool bench and view: a complete scenario in real time, with the robot and all its sensors.
// No setpoint is ever sent: the vehicle behaves as if it were switched off.
#include "common.h"

#include <core/GraphicalSimulationApp.h>
#include <core/Robot.h>
#include <core/SimulationManager.h>

#include <entities/SolidEntity.h>
#include <entities/StaticEntity.h>
#include <entities/forcefields/Ocean.h>
#include <graphics/OpenGLOcean.h>
#include <graphics/OpenGLPipeline.h>
#include <graphics/OpenGLState.h>
#include <graphics/OpenGLTrackball.h>
#include <sensors/vision/ColorCamera.h>
#include <sensors/vision/DepthCamera.h>
#include <sensors/vision/EventBasedCamera.h>
#include <sensors/vision/FLS.h>
#include <sensors/vision/Lidar.h>
#include <sensors/vision/MSIS.h>
#include <sensors/vision/OpticalFlowCamera.h>
#include <sensors/vision/SSS.h>
#include <sensors/vision/SegmentationCamera.h>
#include <sensors/vision/ThermalCamera.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>

namespace simtool
{

namespace
{

using Clock = std::chrono::steady_clock;

struct LiveOptions
{
    std::string dataDir, scenario, quality;
    sf::RenderSettings render;
    bool currents = false;
    double jerlov = -1; ///< below 0: value of the scenario
    double renderRadius = 0;
    double duration = 0, warmup = 2;
    std::string follow, screenshot;
    bool hasEye = false;
    sf::Vector3 eye, target;
};

/// Same meaning of the quality names as in the ROS 2 simulator (stonefish_ros2, stonefish_simulator.cpp).
sf::RenderSettings LiveSettings(const std::string& quality, int width, int height)
{
    const sf::RenderQuality q = quality == "low" ? sf::RenderQuality::LOW : quality == "high" ? sf::RenderQuality::HIGH : sf::RenderQuality::MEDIUM;
    sf::RenderSettings s;
    s.windowW = width;
    s.windowH = height;
    s.shadows = s.atmosphere = s.ocean = s.aa = q;
    s.ao = s.ssr = quality == "low" ? sf::RenderQuality::DISABLED : q;
    s.verticalSync = false;
    return s;
}

class LiveManager : public sf::SimulationManager
{
public:
    explicit LiveManager(const LiveOptions& options) : sf::SimulationManager(sf::Scalar(100)), o_(options) {}

    void BuildScenario() override
    {
        ToolScenarioParser parser(this, ToolScenarioParser::Skip());
        parser.Load(o_.scenario);
        if(sf::Ocean* ocean = GetOcean())
        {
            if(o_.currents)
                ocean->EnableVelocityFields();
            if(o_.jerlov >= 0)
                ocean->SetWaterType(o_.jerlov);
        }
        for(unsigned int i = 0; sf::Sensor* sensor = GetSensor(i); ++i)
            if(sensor->GetType() == sf::SensorType::VISION)
                Watch(static_cast<sf::VisionSensor*>(sensor));
        bodies_.Collect(*this);
        HideFarBodies();
    }

    /// Runs in the physics thread, which also makes the drawing list.
    void SimulationStepCompleted(sf::Scalar) override
    {
        if(o_.renderRadius > 0 && ++steps_ % 20 == 0)
            HideFarBodies();
    }

    struct Feed
    {
        std::string name, type;
        double configuredRate = 0;
        unsigned int width = 0, height = 0;
        long frames = 0; ///< changed only in the main thread, where the library calls the handlers
    };
    std::deque<Feed> feeds; ///< a deque keeps the addresses used by the handlers

private:
    void HideFarBodies()
    {
        if(o_.renderRadius > 0 && GetRobot(0u) != nullptr)
            bodies_.ShowWithin(GetRobot(0u)->GetBaseLink()->GetOTransform().getOrigin(), o_.renderRadius);
    }

    template<class SensorType> bool WatchAs(sf::VisionSensor* sensor, const char* type)
    {
        auto* typed = dynamic_cast<SensorType*>(sensor);
        if(typed == nullptr)
            return false;
        Feed& feed = feeds.emplace_back();
        feed.name = sensor->GetName();
        feed.type = type;
        feed.configuredRate = sensor->GetUpdateFrequency();
        typed->GetResolution(feed.width, feed.height);
        typed->InstallNewDataHandler([&feed](SensorType*) { ++feed.frames; });
        return true;
    }

    void Watch(sf::VisionSensor* sensor)
    {
        if(WatchAs<sf::ColorCamera>(sensor, "camera") || WatchAs<sf::SegmentationCamera>(sensor, "segmentation") ||
           WatchAs<sf::DepthCamera>(sensor, "depth_camera") || WatchAs<sf::FLS>(sensor, "fls") || WatchAs<sf::SSS>(sensor, "sss") ||
           WatchAs<sf::MSIS>(sensor, "msis") || WatchAs<sf::ThermalCamera>(sensor, "thermal_camera") ||
           WatchAs<sf::EventBasedCamera>(sensor, "event_based_camera") || WatchAs<sf::OpticalFlowCamera>(sensor, "optical_flow") ||
           WatchAs<sf::Lidar>(sensor, "lidar"))
            return;
        Note("frames of the vision sensor %s are not counted", sensor->GetName().c_str());
    }

    const LiveOptions o_; ///< a copy: the physics thread may still run while an error unwinds the stack of the command
    StaticBodies bodies_;
    long steps_ = 0;
};

class LiveApp : public sf::GraphicalSimulationApp
{
public:
    LiveApp(const char* title, const LiveOptions& options, std::unique_ptr<LiveManager> manager)
        : sf::GraphicalSimulationApp(title, options.dataDir, options.render, sf::HelperSettings(), std::move(manager)), o_(options)
    {
    }

protected:
    LiveManager& Sim() { return *static_cast<LiveManager*>(GetSimulationManager()); }

    void Quit() override
    {
        if(GetState() == sf::SimulationState::RUNNING)
            StopSimulation(); // joins the physics thread
        sf::GraphicalSimulationApp::Quit();
    }

    /// Orbit view of the window: looks from eye to target and orbits around the target.
    void LookFrom(const sf::Vector3& eye, const sf::Vector3& target)
    {
        sf::OpenGLTrackball* view = GetTrackball();
        const sf::Vector3 line = target - eye;
        const double distance = std::max(0.05, double(line.length()));
        const sf::Vector3 forward = line / distance;
        sf::Vector3 up(0, 0, -1);
        if(std::fabs(forward.z()) > 0.999) // straight up or down: north is at the top of the picture
            up = sf::Vector3(1, 0, 0);
        const sf::Vector3 right = forward.cross(up).normalized();
        up = right.cross(forward);

        // The view keeps the inverse of the rotation with y = -forward and z = up, relative to its initial rotation
        const glm::vec3 y(-forward.x(), -forward.y(), -forward.z()), z(up.x(), up.y(), up.z());
        const glm::quat rotation = glm::inverse(glm::quat_cast(glm::mat3(glm::cross(y, z), y, z)));
        view->Rotate(glm::inverse(glm::rotation(glm::vec3(0.f, 0.f, -1.f), glm::vec3(0.f, 0.f, 1.f))) * rotation);

        // Neither centre nor radius can be read; the library creates the view around (0, 0, -1) with a radius of 5 m
        view->MoveCenter(glm::vec3(target.x(), target.y(), target.z()) - centre_);
        centre_ = glm::vec3(target.x(), target.y(), target.z());
        view->MouseScroll(static_cast<GLfloat>(15.0 * (distance / radius_ - 1.0)));
        radius_ = distance;
    }

    /// First view of the window: options --eye/--target, else a place from which the robot and the pipe are both visible.
    void FirstView()
    {
        CheckShaderFolder(GetShaderPath());
        sf::Robot* robot = Sim().GetRobot(o_.follow.empty() ? "auv" : o_.follow);
        if(robot == nullptr && !o_.follow.empty())
            throw ToolError("--follow: the scenario has no robot '" + o_.follow + "'");
        if(robot == nullptr)
            robot = Sim().GetRobot(0u);
        const sf::Vector3 body = robot != nullptr ? robot->GetBaseLink()->GetOTransform().getOrigin() : sf::V0();

        sf::Vector3 eye = o_.eye, target = o_.target;
        if(!o_.hasEye)
        {
            sf::Vector3 pipe;
            const bool hasPipe = NearestPipe(body, pipe);
            if(robot == nullptr && !hasPipe)
                return;
            const sf::Vector3 subject = robot != nullptr ? body : pipe;
            if(hasPipe)
                ExplainVisibility((pipe - subject).length());
            Compose(subject, robot != nullptr && hasPipe && o_.follow.empty() ? &pipe : nullptr, hasPipe ? pipe - subject : sf::VX(), eye, target);
        }
        if(!o_.follow.empty())
            target = body;
        LookFrom(eye, target);
        if(!o_.follow.empty())
            GetTrackball()->GlueToMoving(robot->GetBaseLink());
    }

    /// Eye 2.4 m from the subject, on the side away from the other object, looking half way between the two.
    static void Compose(const sf::Vector3& subject, const sf::Vector3* other, const sf::Vector3& direction, sf::Vector3& eye, sf::Vector3& target)
    {
        const double distance = 2.4;
        const double flat = std::hypot(direction.x(), direction.y());
        const double azimuth = (flat > 0.3 ? std::atan2(direction.y(), direction.x()) : 0.0) - 0.35; // a little from the side
        // 28 degrees from above, less when the eye would leave the water
        const double fall = std::min(0.49, std::asin(std::clamp((subject.z() - 0.4) / distance, 0.0, 1.0)));
        eye = subject - distance * sf::Vector3(std::cos(fall) * std::cos(azimuth), std::cos(fall) * std::sin(azimuth), std::sin(fall));
        const sf::Vector3 toSubject = (subject - eye).normalized();
        sf::Vector3 look = toSubject;
        if(other != nullptr && (*other - eye).length() > 0.1)
        {
            const sf::Vector3 toOther = (*other - eye).normalized();
            look = (toSubject + toOther).normalized();
            const double angle = std::acos(std::clamp(double(look.dot(toSubject)), -1.0, 1.0));
            const double limit = 0.38; // keeps the subject inside the picture when the other object is far below
            if(angle > limit)
                look = (toSubject * std::sin(angle - limit) + look * std::sin(limit)).normalized();
        }
        target = eye + look * distance;
    }

    /// In turbid water the pipe can be invisible from the start position. Say so instead of leaving people wondering.
    void ExplainVisibility(double distance)
    {
        sf::Ocean* ocean = Sim().GetOcean();
        if(ocean == nullptr)
            return;
        const double visibility = 3.912 / ocean->GetOpenGlOcean()->GetLightAttenuation().g; // 2 % contrast, green light
        if(distance > visibility)
            Note("the pipe is %.0f m away, but in this water (jerlov %.2f) one sees only about %.0f m: use --jerlov 0.05 for a clear view", distance,
                 double(ocean->GetWaterType()), visibility);
    }

    bool NearestPipe(const sf::Vector3& from, sf::Vector3& nearest)
    {
        double best = 1e30;
        for(unsigned int i = 0; sf::Entity* entity = Sim().GetEntity(i); ++i)
        {
            if(entity->GetType() != sf::EntityType::STATIC || entity->GetName().rfind("pipe_", 0) != 0)
                continue;
            sf::Vector3 low, high;
            entity->GetAabb(low, high);
            const sf::Vector3 p(btClamped(from.x(), low.x(), high.x()), btClamped(from.y(), low.y(), high.y()), (low.z() + high.z()) / 2);
            const double distance = (p - from).length();
            if(distance < best)
            {
                best = distance;
                nearest = p;
            }
        }
        return best < 1e30;
    }

    const LiveOptions o_;

private:
    glm::vec3 centre_ = glm::vec3(0.f, 0.f, -1.f);
    double radius_ = 5.0;
};

// ---------------------------------------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------------------------------------

class BenchApp : public LiveApp
{
public:
    using LiveApp::LiveApp;

    void KeyDown(SDL_Event*) override {} // the measurement must not depend on the keyboard

    void ProcessInputs() override // once per picture, before it is drawn
    {
        const Clock::time_point now = Clock::now();
        if(!viewSet_)
        {
            viewSet_ = true;
            FirstView();
            started_ = now;
            return;
        }
        if(!measuring_)
        {
            if(Seconds(started_, now) < o_.warmup)
                return;
            measuring_ = true;
            begin_ = last_ = now;
            simulatedBegin_ = Sim().GetSimulationTime();
            for(LiveManager::Feed& feed : Sim().feeds)
                feed.frames = 0;
            return;
        }
        times_.push_back(Seconds(last_, now));
        last_ = now;
        if(Seconds(begin_, now) >= o_.duration)
        {
            Report(now);
            finished = true;
            Quit();
        }
    }

    bool finished = false;

private:
    static double Seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

    void Report(Clock::time_point now)
    {
        const double wall = Seconds(begin_, now);
        const double simulated = Sim().GetSimulationTime() - simulatedBegin_;

        // Lowest rate over any full second of the run, and the slowest single picture
        double lowest = times_.size() / wall, window = 0;
        size_t first = 0;
        for(size_t i = 0; i < times_.size(); ++i)
        {
            window += times_[i];
            while(first < i && window - times_[first] >= 1.0)
                window -= times_[first++];
            if(window >= 1.0)
                lowest = std::min(lowest, (i - first + 1) / window);
        }
        std::vector<double> sorted = times_;
        std::sort(sorted.begin(), sorted.end());
        const auto gl = [](GLenum name) {
            const GLubyte* value = glGetString(name);
            return JsonStr(value != nullptr ? reinterpret_cast<const char*>(value) : "unknown");
        };

        std::string sensors;
        for(const LiveManager::Feed& feed : Sim().feeds)
            sensors += Format("%s{\"name\": %s, \"type\": %s, \"width\": %u, \"height\": %u, \"configured_rate_hz\": %s, \"frames\": %ld, \"rate_hz\": %s}",
                              sensors.empty() ? "" : ", ", JsonStr(feed.name).c_str(), JsonStr(feed.type).c_str(), feed.width, feed.height,
                              JsonNum(feed.configuredRate).c_str(), feed.frames, JsonNum(feed.frames / wall, 5).c_str());
        Out("{\"command\": \"bench\", \"scenario\": %s, \"quality\": %s, \"width\": %d, \"height\": %d, \"render_radius_m\": %s, "
            "\"duration_s\": %s, \"frames\": %zu, "
            "\"fps_mean\": %s, \"fps_min\": %s, \"frame_ms_median\": %s, \"frame_ms_max\": %s, \"real_time_factor\": %s, \"simulated_s\": %s, "
            "\"gl_renderer\": %s, \"gl_version\": %s, \"vision_sensors\": [%s]}\n",
            JsonStr(o_.scenario).c_str(), JsonStr(o_.quality).c_str(), GetWindowWidth(), GetWindowHeight(), JsonNum(o_.renderRadius).c_str(),
            JsonNum(wall, 6).c_str(), times_.size(),
            JsonNum(times_.size() / wall, 5).c_str(), JsonNum(lowest, 5).c_str(), JsonNum(1000 * sorted[sorted.size() / 2], 5).c_str(), JsonNum(1000 * sorted.back(), 5).c_str(),
            JsonNum(simulated / wall, 5).c_str(), JsonNum(simulated, 6).c_str(), gl(GL_RENDERER).c_str(), gl(GL_VERSION).c_str(), sensors.c_str());
    }

    bool viewSet_ = false, measuring_ = false;
    Clock::time_point started_, begin_, last_;
    double simulatedBegin_ = 0;
    std::vector<double> times_;
};

// ---------------------------------------------------------------------------------------------------------
// view
// ---------------------------------------------------------------------------------------------------------

class ViewApp : public LiveApp
{
public:
    using LiveApp::LiveApp;

    void ProcessInputs() override
    {
        if(!viewSet_)
        {
            viewSet_ = true;
            FirstView();
            started_ = Clock::now();
        }
        if(o_.duration > 0 && std::chrono::duration<double>(Clock::now() - started_).count() >= o_.duration)
        {
            if(!o_.screenshot.empty())
                SaveScreenshot();
            Quit();
        }
    }

private:
    /// Picture of the window without the panels.
    void SaveScreenshot()
    {
        const int width = GetWindowWidth(), height = GetWindowHeight();
        std::vector<uint8_t> bottomUp(size_t(width) * height * 3), picture(bottomUp.size());
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        sf::OpenGLState::BindTexture(TEX_BASE, GL_TEXTURE_2D, GetGlPipeline()->GetScreenTexture());
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_BYTE, bottomUp.data());
        sf::OpenGLState::UnbindTexture(TEX_BASE);
        const size_t row = size_t(width) * 3;
        for(int y = 0; y < height; ++y)
            std::copy_n(bottomUp.begin() + row * (height - 1 - y), row, picture.begin() + row * y);
        WritePngRgb(o_.screenshot, picture.data(), width, height);
        Out("view: picture saved to %s\n", o_.screenshot.c_str());
    }

    bool viewSet_ = false;
    Clock::time_point started_;
};

sf::Vector3 ParsePoint(const std::string& option, const std::string& text)
{
    double v[3];
    size_t begin = 0;
    for(int i = 0; i < 3; ++i)
    {
        const size_t comma = i < 2 ? text.find(',', begin) : text.size();
        if(comma == std::string::npos || !ParseNumber(text.substr(begin, comma - begin), v[i]))
            throw ToolError("option --" + option + ": write three numbers as x,y,z");
        begin = comma + 1;
    }
    return sf::Vector3(v[0], v[1], v[2]);
}

LiveOptions CommonOptions(const Args& args)
{
    LiveOptions o;
    o.dataDir = DataDirectory(args.Str("data"));
    o.scenario = ScenarioPath(args.Str("scenario"), o.dataDir);
    o.quality = args.Choice("quality", "medium", {"low", "medium", "high"});
    o.render = LiveSettings(o.quality, args.Int("width", 1280, 64, 16384), args.Int("height", 720, 64, 16384));
    o.renderRadius = args.Num("render-radius", 0, 0, 1e6);
    return o;
}

} // namespace

void PrintBenchHelp()
{
    Out("auv_sim_tool bench --data DIR --scenario FILE\n"
        "    [--duration 15] [--warmup 2]   seconds\n"
        "    [--quality low|medium|high] [--width 1280] [--height 720]\n"
        "    [--render-radius 0]            draw static bodies only within this distance from the robot, 0 = all, like the simulator\n"
        "    prints one JSON line: frame rate, real-time factor and frames of every camera and sonar\n");
}

int RunBench(int argc, char** argv)
{
    const Args args(argc, argv, 2, {"data", "scenario", "duration", "warmup", "quality", "width", "height", "render-radius"}, {});
    LiveOptions o = CommonOptions(args);
    o.duration = args.Num("duration", 15, 1, 86400);
    o.warmup = args.Num("warmup", 2, 0, 3600);
    SDL_SetMainReady();
    SDL_SetHint(SDL_HINT_WINDOW_NO_ACTIVATION_WHEN_SHOWN, "1");
    BenchApp& app = *new BenchApp("auv_sim_tool bench", o, std::make_unique<LiveManager>(o)); // never deleted, see main()
    app.Run();
    if(!app.finished)
        throw ToolError("the window was closed before the measurement was finished");
    return 0;
}

void PrintViewHelp()
{
    Out("auv_sim_tool view --data DIR --scenario FILE\n"
        "    [--width 1280] [--height 720] [--quality low|medium|high]\n"
        "    [--duration S] [--screenshot FILE.png]   ends after S seconds and saves the picture of the window\n"
        "    [--follow auv]                 the view stays on the robot\n"
        "    [--eye x,y,z --target x,y,z]   first view in NED metres (default: robot and pipe)\n"
        "    [--jerlov 0..1]                other water, for example 0.05 = clear, to see farther\n"
        "    [--render-radius 0]            draw static bodies only within this distance from the robot (faster on weak cards)\n"
        "    mouse: right button = turn, middle button = move, wheel = distance; keys: K = list, H = panel, Esc = end\n");
}

int RunView(int argc, char** argv)
{
    const Args args(argc, argv, 2, {"data", "scenario", "duration", "quality", "width", "height", "follow", "eye", "target", "jerlov", "screenshot", "render-radius"}, {});
    LiveOptions o = CommonOptions(args);
    o.duration = args.Num("duration", 0, 0, 1e9);
    o.follow = args.Str("follow", "");
    o.screenshot = args.Str("screenshot", "");
    if(!o.screenshot.empty() && o.duration <= 0)
        throw ToolError("--screenshot needs --duration");
    o.jerlov = args.Num("jerlov", -1, 0, 1);
    o.currents = true;
    if(args.Has("eye") != args.Has("target") && o.follow.empty())
        throw ToolError("--eye and --target are used together");
    if(args.Has("eye"))
    {
        o.hasEye = true;
        o.eye = ParsePoint("eye", args.Str("eye"));
        o.target = args.Has("target") ? ParsePoint("target", args.Str("target")) : o.eye;
    }
    SDL_SetMainReady();
    ViewApp& app = *new ViewApp("AUV simulator", o, std::make_unique<LiveManager>(o)); // never deleted, see main()
    app.Run();
    return 0;
}

} // namespace simtool
