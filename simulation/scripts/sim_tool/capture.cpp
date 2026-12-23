// auv_sim_tool capture: colour, segmentation and depth pictures of a static scene from a list of poses.
//
// How it works
// - The cameras and lamps are attached to the world. No physics thread exists and the simulation time stays 0,
//   so nothing in the scene can move between two conditions of the same pose. Only the main thread draws.
// - Every step is a plain function call: set the state, draw one frame, read the picture back.
// - Exposure: the library moves the automatic exposure only 10 % per frame towards its target. With a stored
//   exposure of 0 the next frame therefore stores exactly 0.1 * target. One frame gives the converged value,
//   and the picture is then made from the same HDR frame with the wanted exposure.
#include "common.h"

#include <core/GraphicalSimulationApp.h>
#include <core/SimulationManager.h>

#include <actuators/Light.h>
#include <entities/forcefields/Atmosphere.h>
#include <entities/forcefields/Ocean.h>
#include <graphics/OpenGLCamera.h>
#include <graphics/OpenGLContent.h>
#include <graphics/OpenGLLight.h>
#include <graphics/OpenGLOcean.h>
#include <graphics/OpenGLOceanParticles.h>
#include <graphics/OpenGLPipeline.h>
#include <graphics/OpenGLState.h>
#include <graphics/OpenGLTrackball.h>
#include <sensors/vision/ColorCamera.h>
#include <sensors/vision/DepthCamera.h>
#include <sensors/vision/SegmentationCamera.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace simtool
{

namespace
{

/// tonemap.frag clamps the stored exposure to this value before the exposure compensation is applied.
constexpr double LIBRARY_EXPOSURE_LIMIT = 0.0004;
/// Adaptation per frame in OpenGLCamera::DrawLDR.
constexpr double LIBRARY_ADAPTATION = 0.1;
/// Two pictures closer than this (mean absolute difference in grey levels) count as equal.
constexpr double STABLE_DIFFERENCE = 0.15;
/// Frames between the two pictures compared while waiting.
constexpr int COMPARED_FRAMES = 5;
/// Largest relative change of the stored exposure over the same frames that still counts as settled.
constexpr double STABLE_EXPOSURE = 0.01;
/// Value of ocean particles in the segmentation image; larger ids cannot be used.
constexpr int PARTICLE_ID = 65534;

struct CameraSpec
{
    int width = 0, height = 0;
    double hfovDeg = 0, nearPlane = 0, farPlane = 0;
    sf::Transform mount;
};

struct LampSpec
{
    std::string name;
    sf::Transform mount;
    double radius = 0, coneDeg = 0, lumens = 0, kelvin = 0;
};

enum class ExposureMode { AUTO, FIXED, CAPPED };

struct Condition
{
    std::string name;
    double jerlov = 0;    ///< below 0: rendered without water
    double particles = 0; ///< share of --particle-count
    double sunAzimuth = 0, sunElevation = 0;
    ExposureMode mode = ExposureMode::AUTO;
    double exposureValue = 0, exposureEv = 0;
    int settleFrames = 0;
};

struct Job
{
    std::string id;
    double x = 0, y = 0, z = 0, roll = 0, pitch = 0, yaw = 0;
    std::vector<size_t> conditions;
    uint64_t particleSeed = 0;
};

struct CaptureOptions
{
    std::string dataDir, scenario, outDir;
    CameraSpec camera;
    std::vector<LampSpec> lamps;
    std::vector<Condition> conditions;
    std::vector<Job> jobs;
    int rgbScale = 1, labelScale = 3;
    bool rgb = true, labels = true;
    bool waitForExposure = false; ///< --exposure-method frames
    bool verify = true;
    bool append = false;
    int minFrames = 60, maxFrames = 160;
    int particleCount = 5000;
    double particleRadius = 3, particleSizeMin = 0.002, particleSizeMax = 0.007;
    double renderRadius = 25, depthMax = 20;
    int writers = 4;
    sf::RenderSettings render;
    std::string quality, antiAliasing;
};

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------------------------------------------------
// Access to members the library does not expose
// ---------------------------------------------------------------------------------------------------------

/// The stored exposure and the switch of the automatic exposure are protected members without setters.
/// This class is never instantiated, it only names them. All functions need the main thread.
struct ExposureAccess : sf::OpenGLCamera
{
    static void SetAutomatic(sf::OpenGLCamera* camera, bool on) { camera->*(&ExposureAccess::autoExposure_) = on; }

    static void Write(sf::OpenGLCamera* camera, float exposure)
    {
        sf::OpenGLState::BindTexture(TEX_BASE, GL_TEXTURE_2D, camera->*(&ExposureAccess::exposureTex_));
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RED, GL_FLOAT, &exposure);
        sf::OpenGLState::UnbindTexture(TEX_BASE);
    }

    static float Read(sf::OpenGLCamera* camera)
    {
        float exposure = -1.f;
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT); // the value was written by a compute shader
        sf::OpenGLState::BindTexture(TEX_BASE, GL_TEXTURE_2D, camera->*(&ExposureAccess::exposureTex_));
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, &exposure);
        sf::OpenGLState::UnbindTexture(TEX_BASE);
        return exposure;
    }
};

/// Small generator with the same sequence on every platform (splitmix64).
class Random
{
public:
    explicit Random(uint64_t seed) : state_(seed) {}
    double Next() // [0, 1)
    {
        state_ += 0x9E3779B97F4A7C15ull;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    uint64_t state_;
};

/// Suspended particles whose positions depend only on a seed and on the eye position.
/// The library places them once and then moves them with a noise texture seeded from the clock. With frozen time it
/// leaves every particle inside the sphere where it is, so positions written before a frame stay valid.
class SeededParticles : public sf::OpenGLOceanParticles
{
public:
    SeededParticles(size_t capacity, float radius, double sizeMin, double sizeMax)
        : sf::OpenGLOceanParticles(capacity, radius), capacity_(capacity), radius_(radius), sizeMin_(sizeMin), sizeMax_(sizeMax)
    {
    }

    /// Uniform density in the sphere, like the library. A smaller count uses the first particles of the same set.
    void Place(const sf::Vector3& eye, uint64_t seed, size_t count)
    {
        nParticles_ = static_cast<GLuint>(std::min(count, capacity_));
        if(nParticles_ == 0)
            return;
        std::vector<glm::vec4> data(nParticles_);
        Random random(seed);
        for(glm::vec4& p : data)
        {
            const double r = 0.999 * radius_ * std::cbrt(random.Next());
            const double cosine = 2 * random.Next() - 1;
            const double angle = 2 * SIMD_PI * random.Next();
            const double sine = std::sqrt(std::max(0.0, 1 - cosine * cosine));
            p = glm::vec4(static_cast<float>(eye.x() + r * sine * std::cos(angle)), static_cast<float>(eye.y() + r * sine * std::sin(angle)),
                          static_cast<float>(eye.z() + r * cosine), static_cast<float>(sizeMin_ + (sizeMax_ - sizeMin_) * random.Next()));
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, particlePosSSBO_);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(glm::vec4) * data.size()), data.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

private:
    size_t capacity_;
    double radius_, sizeMin_, sizeMax_;
};

// ---------------------------------------------------------------------------------------------------------
// Writing files in parallel
// ---------------------------------------------------------------------------------------------------------

struct Written
{
    std::string error; ///< empty = file written
    double difference = std::nan("");
    double luminance = std::nan("");
};

class WriterPool
{
public:
    explicit WriterPool(int threads)
    {
        for(int i = 0; i < threads; ++i)
            threads_.emplace_back([this]() { Work(); });
    }

    ~WriterPool()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for(std::thread& t : threads_)
            t.join();
    }

    /// Waits while too many pictures are pending, so that memory stays bounded.
    std::future<Written> Add(std::function<Written()> work)
    {
        std::packaged_task<Written()> task([work = std::move(work)]() {
            try
            {
                return work();
            }
            catch(const std::exception& e)
            {
                Written result;
                result.error = e.what();
                return result;
            }
        });
        std::future<Written> result = task.get_future();
        std::unique_lock<std::mutex> lock(mutex_);
        room_.wait(lock, [this]() { return tasks_.size() < 2 * threads_.size(); });
        tasks_.push_back(std::move(task));
        lock.unlock();
        wake_.notify_one();
        return result;
    }

private:
    void Work()
    {
        while(true)
        {
            std::packaged_task<Written()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
                if(tasks_.empty())
                    return;
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            room_.notify_one();
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_, room_;
    std::deque<std::packaged_task<Written()>> tasks_;
    std::vector<std::thread> threads_;
    bool stop_ = false;
};

double MeanAbsoluteDifference(const Bytes& a, const Bytes& b)
{
    if(a.size() != b.size() || a.empty())
        return std::nan("");
    uint64_t sum = 0;
    for(size_t i = 0; i < a.size(); ++i)
        sum += static_cast<uint32_t>(std::abs(int(a[i]) - int(b[i])));
    return static_cast<double>(sum) / static_cast<double>(a.size());
}

double MeanLuminance(const Bytes& rgb)
{
    uint64_t r = 0, g = 0, b = 0;
    for(size_t i = 0; i + 2 < rgb.size(); i += 3)
    {
        r += rgb[i];
        g += rgb[i + 1];
        b += rgb[i + 2];
    }
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / (rgb.size() / 3.0);
}

// ---------------------------------------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------------------------------------

class CaptureManager : public sf::SimulationManager
{
public:
    explicit CaptureManager(const CaptureOptions& options) : sf::SimulationManager(sf::Scalar(100)), o_(options) {}

    void BuildScenario() override
    {
        ToolScenarioParser::Skip skip; // only the static scene is wanted: nothing may move, and no other camera may draw
        skip.allSensors = true;
        skip.bodies = true;
        ToolScenarioParser parser(this, skip);
        parser.Load(o_.scenario);
        if(GetOcean() == nullptr)
        {
            Note("the scenario has no <ocean>: a flat ocean is added");
            EnableOcean();
        }
        if(GetOcean()->HasWaves())
            Note("the scenario has waves: they are frozen, but their mesh may differ slightly between frames; use height 0");

        for(const LampSpec& spec : o_.lamps)
        {
            auto lamp = std::make_unique<sf::Light>(spec.name, spec.radius, spec.coneDeg, sf::Color::BlackBody(static_cast<GLfloat>(spec.kelvin)), spec.lumens);
            lamp->AttachToWorld(sf::I4());
            lamps.push_back(lamp.get());
            AddActuator(std::move(lamp));
        }
        OrderLamps();

        if(o_.rgb)
            CheckSize("colour", o_.camera.width * o_.rgbScale, o_.camera.height * o_.rgbScale);
        if(o_.labels)
            CheckSize("segmentation", o_.camera.width * o_.labelScale, o_.camera.height * o_.labelScale);
        CheckMemory();
        while(glGetError() != GL_NO_ERROR) {}
        const CameraSpec& c = o_.camera;
        const sf::Scalar everyRequest(-1); // continuous views: all cameras are drawn in the same frame
        if(o_.rgb)
        {
            auto camera = std::make_unique<sf::ColorCamera>("capture_rgb", c.width * o_.rgbScale, c.height * o_.rgbScale, c.hfovDeg, everyRequest, c.nearPlane, c.farPlane);
            rgb = camera.get();
            rgb->AttachToWorld(sf::I4());
            particles = std::make_shared<SeededParticles>(static_cast<size_t>(o_.particleCount), static_cast<float>(o_.particleRadius), o_.particleSizeMin, o_.particleSizeMax);
            GetOcean()->GetOpenGlOcean()->AssignParticles(rgb->GetOpenGlView(), particles);
            AddSensor(std::move(camera));
        }
        if(o_.labels)
        {
            auto segCamera = std::make_unique<sf::SegmentationCamera>("capture_segmentation", c.width * o_.labelScale, c.height * o_.labelScale, c.hfovDeg, everyRequest, c.nearPlane, c.farPlane);
            segmentation = segCamera.get();
            segmentation->AttachToWorld(sf::I4());
            AddSensor(std::move(segCamera));
            auto depthCamera = std::make_unique<sf::DepthCamera>("capture_depth", c.width, c.height, c.hfovDeg, c.nearPlane, o_.depthMax, everyRequest);
            depth = depthCamera.get();
            depth->AttachToWorld(sf::I4());
            AddSensor(std::move(depthCamera));
        }
        for(GLenum e = glGetError(); e != GL_NO_ERROR; e = glGetError())
            if(e == GL_OUT_OF_MEMORY)
                throw ToolError("the GPU has not enough memory for the camera buffers: use a smaller --rgb-scale or --label-scale");
        BuildObjectTable();
        bodies.Collect(*this);
    }

    sf::ColorCamera* rgb = nullptr;
    sf::SegmentationCamera* segmentation = nullptr;
    sf::DepthCamera* depth = nullptr;
    std::vector<sf::Light*> lamps;
    std::shared_ptr<SeededParticles> particles;
    StaticBodies bodies;
    std::map<int, std::string> objects; ///< value in the segmentation picture -> entity name

private:
    /// The library sorts its lights by memory address, which changes from run to run, and adds their contributions in
    /// that order. The rounding of the sum then changes a few pixels by one grey level. Lamps with the same data can be
    /// exchanged, so give them their places in the order of the lamp file: every run gives the same files.
    void OrderLamps()
    {
        sf::OpenGLContent* content = static_cast<sf::GraphicalSimulationApp*>(sf::SimulationApp::GetApp())->GetGlPipeline()->GetContent();
        std::vector<size_t> place(lamps.size(), 0);
        for(size_t k = 0; k < lamps.size(); ++k) // a different position for every lamp tells which light it owns
        {
            lamps[k]->SetRelativeActuatorFrame(sf::Transform(sf::IQ(), sf::Vector3(1e6 * (k + 1), 0, 0)));
            lamps[k]->UpdateTransform();
        }
        for(size_t i = 0; i < content->GetLightsCount(); ++i)
        {
            content->GetLight(i)->UpdateTransform();
            const long k = std::lround(content->GetLight(i)->GetPosition().x / 1e6) - 1;
            if(k >= 0 && k < static_cast<long>(lamps.size()))
                place[k] = i;
        }
        const auto same = [this](size_t a, size_t b) {
            const LampSpec &p = o_.lamps[a], &q = o_.lamps[b];
            return p.radius == q.radius && p.coneDeg == q.coneDeg && p.lumens == q.lumens && p.kelvin == q.kelvin;
        };
        for(size_t a = 0; a < lamps.size(); ++a)
            for(size_t b = a + 1; b < lamps.size(); ++b)
                if(same(a, b) && place[a] > place[b])
                {
                    std::swap(lamps[a], lamps[b]);
                    std::swap(place[a], place[b]);
                }
    }

    static void CheckSize(const char* what, int width, int height)
    {
        GLint texture = 0, viewport[2] = {0, 0};
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &texture);
        glGetIntegerv(GL_MAX_VIEWPORT_DIMS, viewport);
        if(width > std::min(texture, viewport[0]) || height > std::min(texture, viewport[1]))
            throw ToolError(Format("the %s picture would be %d x %d pixels, but this GPU allows at most %d x %d", what, width, height,
                                   std::min(texture, viewport[0]), std::min(texture, viewport[1])));
    }

    /// The driver moves textures to the main memory instead of reporting an error, which makes a run extremely slow.
    void CheckMemory() const
    {
        const double pixels = double(o_.camera.width) * o_.camera.height, mib = 1048576.0;
        double needed = 16.0 * o_.lamps.size();                                            // shadow map of every lamp
        needed += o_.quality == "high" ? 256 : o_.quality == "medium" ? 64 : 16;           // shadow maps of the sun
        needed += o_.rgb ? 91.0 * pixels * o_.rgbScale * o_.rgbScale / mib : 0;            // bytes per pixel from the texture formats
        needed += o_.labels ? (17.0 * o_.labelScale * o_.labelScale + 12.0) * pixels / mib : 0;
        while(glGetError() != GL_NO_ERROR) {}
        GLint available = 0; // KiB, only known by NVIDIA drivers (GL_NVX_gpu_memory_info)
        glGetIntegerv(0x9049, &available);
        if(glGetError() != GL_NO_ERROR || available <= 0)
        {
            Note("cameras and shadow maps need about %.0f MiB of GPU memory", needed);
            return;
        }
        Note("cameras and shadow maps need about %.0f MiB of GPU memory, %.0f MiB are free", needed, available / 1024.0);
        if(needed > available / 1024.0)
            throw ToolError("not enough free GPU memory: use a smaller --rgb-scale or --label-scale, or a lower --quality");
    }

    void BuildObjectTable()
    {
        for(unsigned int i = 0; sf::Entity* entity = GetEntity(i); ++i)
            for(const sf::Renderable& item : entity->Render())
                if(item.type == sf::RenderableType::SOLID && item.objectId >= 0)
                {
                    if(item.objectId + 1 >= PARTICLE_ID)
                        throw ToolError("the scenario has too many objects for a 16-bit segmentation picture");
                    objects.emplace(item.objectId + 1, entity->GetName());
                }
    }

    const CaptureOptions& o_;
};

// ---------------------------------------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------------------------------------

class CaptureApp : public sf::GraphicalSimulationApp
{
public:
    CaptureApp(const CaptureOptions& options, std::unique_ptr<CaptureManager> manager)
        : sf::GraphicalSimulationApp("auv_sim_tool capture", options.dataDir, options.render, sf::HelperSettings(), std::move(manager)), o_(options)
    {
    }

    // The stock HUD writes sun and water values back every frame. Keys and mouse must not change anything either.
    void DoHUD() override {}
    void KeyDown(SDL_Event*) override {}
    void KeyUp(SDL_Event*) override {}
    void MouseDown(SDL_Event*) override {}

    int failedJobs = 0;

protected:
    /// Called once by the library: does all the work with plain function calls, then ends the program loop.
    void LoopInternal() override
    {
        CaptureAll();
        Quit();
    }

private:
    CaptureManager& Sim() { return *static_cast<CaptureManager*>(GetSimulationManager()); }
    sf::OpenGLCamera* View() { return static_cast<sf::OpenGLCamera*>(Sim().rgb->GetOpenGlView()); }

    struct Closed : ToolError
    {
        Closed() : ToolError("the window was closed before the work was finished") {}
    };

    /// Draws one frame with the current state. Only cameras asked with InternalUpdate(0) are drawn.
    void Frame()
    {
        // The library binds the textures of a look only when the look changes, but other passes unbind them.
        // Selecting another look first makes sure that the first object of the frame gets its textures.
        sf::OpenGLContent* content = GetGlPipeline()->GetContent();
        content->SetDrawingMode(sf::DrawingMode::FULL);
        content->UseLook(content->GetLook(content->GetLookId("__Default__")), false, glm::mat4(1.f));
        sf::OpenGLState::UseProgram(0);

        sf::GraphicalSimulationApp::LoopInternal();
        if(GetState() == sf::SimulationState::FINISHED)
            throw Closed();
    }

    /// Calls the new-data handler of a camera for the picture drawn last.
    template<class Camera> static void Deliver(Camera* camera) { camera->GetOpenGlView()->UpdateTransform(); }

    Bytes FetchRgb()
    {
        pictureRgb_.clear();
        Deliver(Sim().rgb);
        if(pictureRgb_.empty())
            throw ToolError("the library delivered no colour picture");
        return std::move(pictureRgb_);
    }

    void CaptureAll()
    {
        CaptureManager& sim = Sim();
        CheckShaderFolder(GetShaderPath());
        HideHUD();
        GetTrackball()->SetEnabled(false);       // the free camera of the window would cost one more scene pass
        glPixelStorei(GL_PACK_ALIGNMENT, 1);     // rows are read back without padding for any width
        InstallHandlers();
        if(sim.rgb != nullptr)                   // small live view in the window
            sim.rgb->SetDisplayOnScreen(true, 0, 0, static_cast<float>(GetWindowWidth()) / (o_.camera.width * o_.rgbScale));

        WriteObjects();
        WriteInfo();
        OpenLog();
        sim.GetOcean()->SetParticles(true); // the library places all particles itself the first time it draws them
        for(int i = 0; i < 2; ++i)          // also lets the driver finish what it compiles at first use
        {
            RequestAll();
            Frame();
        }

        WriterPool writers(o_.writers);
        const auto begin = std::chrono::steady_clock::now();
        const auto seconds = [&begin]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
        for(size_t i = 0; i < o_.jobs.size(); ++i)
        {
            try
            {
                Capture(o_.jobs[i], writers);
            }
            catch(const Closed&)
            {
                Finish(true);
                throw;
            }
            catch(const ToolError& e)
            {
                Fail(o_.jobs[i].id, e.what());
            }
            Finish(false);
            if((i + 1) % 10 == 0)
                Out("capture: %zu/%zu jobs, %d files, %.1f s\n", i + 1, o_.jobs.size(), files_, seconds());
        }
        Finish(true);
        log_->Close();
        failedJobs = static_cast<int>(failed_.size());
        Out("capture: %zu jobs, %d files in %.1f s, %d jobs failed, %d pictures not converged\n", o_.jobs.size(), files_, seconds(), failedJobs, unstable_);
    }

    void InstallHandlers()
    {
        CaptureManager& sim = Sim();
        if(sim.rgb != nullptr)
            sim.rgb->InstallNewDataHandler([this](sf::ColorCamera* camera) {
                unsigned int w, h;
                camera->GetResolution(w, h);
                const auto* data = static_cast<const uint8_t*>(camera->GetImageDataPointer());
                pictureRgb_.assign(data, data + size_t(w) * h * 3);
            });
        if(sim.segmentation != nullptr)
        {
            sim.segmentation->InstallNewDataHandler([this](sf::SegmentationCamera* camera) {
                unsigned int w, h;
                camera->GetResolution(w, h);
                const auto* data = static_cast<const uint16_t*>(camera->GetImageDataPointer());
                pictureIds_.assign(data, data + size_t(w) * h);
            });
            sim.depth->InstallNewDataHandler([this](sf::DepthCamera* camera) {
                unsigned int w, h;
                camera->GetResolution(w, h);
                const auto* data = static_cast<const float*>(camera->GetImageDataPointer());
                pictureDepth_.assign(data, data + size_t(w) * h);
            });
        }
    }

    void RequestAll()
    {
        CaptureManager& sim = Sim();
        if(sim.rgb != nullptr)
            sim.rgb->InternalUpdate(0);
        if(sim.segmentation != nullptr)
        {
            sim.segmentation->InternalUpdate(0);
            sim.depth->InternalUpdate(0);
        }
    }

    // ----------------------------------------------------------------------------------------------------
    // One job
    // ----------------------------------------------------------------------------------------------------

    void Capture(const Job& job, WriterPool& writers)
    {
        CaptureManager& sim = Sim();
        const sf::Transform body = MakePose(job.x, job.y, job.z, job.roll, job.pitch, job.yaw);
        const sf::Transform eye = body * o_.camera.mount;
        for(sf::VisionSensor* camera : {static_cast<sf::VisionSensor*>(sim.rgb), static_cast<sf::VisionSensor*>(sim.segmentation), static_cast<sf::VisionSensor*>(sim.depth)})
            if(camera != nullptr)
                camera->SetRelativeSensorFrame(eye);
        for(size_t i = 0; i < sim.lamps.size(); ++i)
            sim.lamps[i]->SetRelativeActuatorFrame(LampPose(body * o_.lamps[i].mount));
        sim.bodies.ShowWithin(eye.getOrigin(), o_.renderRadius);

        // First frame of the pose: labels. It also renders the new shadow maps of the lamps. The library uses the
        // shadow matrix of the previous frame, so colour pictures are right from the second frame on.
        sim.GetOcean()->SetParticles(false);
        if(o_.labels)
        {
            sim.segmentation->InternalUpdate(0);
            sim.depth->InternalUpdate(0);
        }
        Frame();
        if(o_.labels)
        {
            CheckPose(sim.segmentation->GetOpenGlView(), eye);
            CheckPose(sim.depth->GetOpenGlView(), eye);
            WriteLabels(job, writers);
        }
        if(o_.rgb)
            for(size_t c : job.conditions)
                CaptureColour(job, o_.conditions[c], eye, writers);
    }

    /// A lamp that points exactly up or down has no valid shadow matrix in the library: tilt it a little.
    sf::Transform LampPose(sf::Transform pose)
    {
        const sf::Vector3 axis = pose.getBasis().getColumn(2);
        if(std::fabs(axis.z()) > 0.999995)
            pose.setBasis(pose.getBasis() * sf::Matrix3(sf::Quaternion(0, 0, 0.005)));
        return pose;
    }

    /// The pose used by the last frame, read back from the OpenGL view, must be the requested one.
    static void CheckPose(const sf::OpenGLView* view, const sf::Transform& wanted)
    {
        const glm::vec3 eye = view->GetEyePosition(), direction = view->GetLookingDirection(), up = view->GetUpDirection();
        const sf::Vector3 z = wanted.getBasis().getColumn(2), y = wanted.getBasis().getColumn(1);
        const double offset = (sf::Vector3(eye.x, eye.y, eye.z) - wanted.getOrigin()).length();
        const double turn = std::max((sf::Vector3(direction.x, direction.y, direction.z) - z).length(), (sf::Vector3(up.x, up.y, up.z) + y).length());
        if(offset > 1e-3 || turn > 1e-5)
            throw ToolError(Format("the camera was drawn %.4f m and %.1e rad away from the requested pose", offset, turn));
    }

    void WriteLabels(const Job& job, WriterPool& writers)
    {
        pictureIds_.clear();
        pictureDepth_.clear();
        Deliver(Sim().segmentation);
        Deliver(Sim().depth);
        if(pictureIds_.empty() || pictureDepth_.empty())
            throw ToolError("the library delivered no segmentation or depth picture");

        const std::string labelFile = o_.outDir + "/labels/" + job.id + ".png";
        const std::string depthFile = o_.outDir + "/depth/" + job.id + ".png";
        const int labelWidth = o_.camera.width * o_.labelScale, labelHeight = o_.camera.height * o_.labelScale;
        const int depthWidth = o_.camera.width, depthHeight = o_.camera.height;
        const std::map<int, std::string>* names = &Sim().objects;
        auto ids = std::make_shared<std::vector<uint16_t>>(std::move(pictureIds_));
        auto depth = std::make_shared<std::vector<float>>(std::move(pictureDepth_));

        Queue(job, writers.Add([=]() {
            std::vector<bool> seen(65536, false);
            Bytes rgb(ids->size() * 3);
            for(size_t i = 0; i < ids->size(); ++i)
            {
                const uint16_t id = (*ids)[i];
                seen[id] = true;
                rgb[3 * i] = static_cast<uint8_t>(id >> 8);
                rgb[3 * i + 1] = static_cast<uint8_t>(id & 255);
                rgb[3 * i + 2] = 0;
            }
            for(int id = 1; id < 65536; ++id)
                if(seen[id] && names->count(id) == 0)
                    throw ToolError(Format("the segmentation picture contains the unknown id %d", id));
            WritePngRgb(labelFile, rgb.data(), labelWidth, labelHeight);
            return Written();
        }));
        Queue(job, writers.Add([=]() {
            Bytes rgb(depth->size() * 3);
            for(size_t i = 0; i < depth->size(); ++i)
            {
                const float z = (*depth)[i];
                const uint32_t units = z > 0 ? static_cast<uint32_t>(std::min(16777215.0, std::floor(double(z) * 10000.0 + 0.5))) : 0;
                rgb[3 * i] = static_cast<uint8_t>(units >> 16);
                rgb[3 * i + 1] = static_cast<uint8_t>((units >> 8) & 255);
                rgb[3 * i + 2] = static_cast<uint8_t>(units & 255);
            }
            WritePngRgb(depthFile, rgb.data(), depthWidth, depthHeight);
            return Written();
        }));
    }

    // ----------------------------------------------------------------------------------------------------
    // One colour picture
    // ----------------------------------------------------------------------------------------------------

    struct Exposure
    {
        double converged = 0; ///< target of the automatic exposure, before the limit of the library
        double used = 0;      ///< factor applied to the scene radiance, with limit, cap and EV
    };

    /// Stores an exposure so that the shader multiplies the radiance by value * 2^ev, also above the library limit.
    double StoreExposure(double value, double ev)
    {
        const float stored = static_cast<float>(std::min(value, LIBRARY_EXPOSURE_LIMIT));
        const double extra = value > LIBRARY_EXPOSURE_LIMIT ? std::log2(value / LIBRARY_EXPOSURE_LIMIT) : 0.0;
        ExposureAccess::SetAutomatic(View(), false);
        ExposureAccess::Write(View(), stored);
        View()->SetExposureCompensation(static_cast<GLfloat>(ev + extra));
        return stored * std::exp2(ev + extra);
    }

    /// auto = what the camera of a running simulation reaches, with the gain limit built into the library.
    /// capped = the same with another gain limit, which may be lower or higher than the one of the library.
    static double WantedExposure(const Condition& c, double converged)
    {
        switch(c.mode)
        {
            case ExposureMode::FIXED: return c.exposureValue;
            case ExposureMode::CAPPED: return std::min(converged, c.exposureValue);
            default: return std::min(converged, LIBRARY_EXPOSURE_LIMIT);
        }
    }

    /// Makes the 8-bit picture again from the radiance of the last frame, without drawing the scene.
    void ToneMapAgain()
    {
        sf::OpenGLState::EnableDepthTest();
        sf::OpenGLState::EnableCullFace();
        sf::OpenGLState::DisableBlend();
        View()->DrawLDR(0, true);
    }

    void DrawColour()
    {
        Sim().rgb->InternalUpdate(0);
        Frame();
    }

    void ApplyCondition(const Job& job, const Condition& c, const sf::Transform& eye)
    {
        CaptureManager& sim = Sim();
        sf::Ocean* ocean = sim.GetOcean();
        ocean->SetRenderable(c.jerlov >= 0);
        if(c.jerlov >= 0)
            ocean->SetWaterType(c.jerlov);
        sim.GetAtmosphere()->SetSunPosition(c.sunAzimuth, c.sunElevation);
        const size_t count = static_cast<size_t>(std::lround(c.particles * o_.particleCount));
        ocean->SetParticles(count > 0);
        sim.particles->Place(eye.getOrigin(), job.particleSeed, count);
    }

    void CaptureColour(const Job& job, const Condition& c, const sf::Transform& eye, WriterPool& writers)
    {
        ApplyCondition(job, c, eye);
        Exposure exposure;
        int frames = 0;
        bool settled = true;
        double waitDifference = std::nan("");
        Bytes picture;
        if(c.settleFrames == 0 && !o_.waitForExposure)
        {
            // One frame with a stored exposure of 0 tells the converged value: stored = 0 + 0.1 * (target - 0)
            ExposureAccess::Write(View(), 0.f);
            ExposureAccess::SetAutomatic(View(), true);
            DrawColour();
            frames = 1;
            exposure.converged = ExposureAccess::Read(View()) / LIBRARY_ADAPTATION;
        }
        else
            Wait(c, frames, settled, waitDifference, exposure.converged);
        if(c.mode != ExposureMode::FIXED && !(exposure.converged > 0 && std::isfinite(exposure.converged)))
            throw ToolError(Format("condition %s: the automatic exposure is %g", c.name.c_str(), exposure.converged));
        exposure.used = StoreExposure(WantedExposure(c, exposure.converged), c.exposureEv);
        ToneMapAgain();
        CheckPose(View(), eye);
        picture = FetchRgb();

        // The same state drawn once more must give the same picture; anything left over from before would show here
        Bytes check;
        if(o_.verify && c.settleFrames == 0 && !o_.waitForExposure)
        {
            check = std::move(picture);
            DrawColour();
            ++frames;
            picture = FetchRgb();
        }
        SavePicture(job, c, eye, exposure, frames, settled, waitDifference, std::move(picture), std::move(check), writers);
    }

    /// Lets the library adapt the exposure frame by frame, as in a running simulation.
    /// Equal pictures alone prove nothing: while the stored exposure is above the limit of the shader the picture
    /// does not change although the exposure is still far from its target. So the exposure is compared as well.
    void Wait(const Condition& c, int& frames, bool& settled, double& difference, double& converged)
    {
        if(c.mode == ExposureMode::FIXED)
            StoreExposure(c.exposureValue, c.exposureEv);
        else
        {
            View()->SetExposureCompensation(static_cast<GLfloat>(c.exposureEv));
            ExposureAccess::SetAutomatic(View(), true);
        }
        std::deque<std::pair<Bytes, double>> last; // picture and stored exposure of the last frames
        settled = false;
        const int first = c.settleFrames > 0 ? c.settleFrames : o_.minFrames;
        const int final = c.settleFrames > 0 ? c.settleFrames : o_.maxFrames;
        while(!settled && frames < final)
        {
            DrawColour();
            ++frames;
            const double stored = ExposureAccess::Read(View());
            last.emplace_back(FetchRgb(), stored);
            if(last.size() > COMPARED_FRAMES + 1)
                last.pop_front();
            if(frames < first || last.size() < COMPARED_FRAMES + 1)
                continue;
            difference = MeanAbsoluteDifference(last.front().first, last.back().first);
            settled = difference < STABLE_DIFFERENCE && std::fabs(last.front().second / last.back().second - 1) < STABLE_EXPOSURE;
        }
        converged = c.mode == ExposureMode::FIXED ? std::nan("") : ExposureAccess::Read(View());
    }

    void SavePicture(const Job& job, const Condition& c, const sf::Transform& eye, const Exposure& exposure, int frames, bool settled, double waitDifference,
                     Bytes picture, Bytes check, WriterPool& writers)
    {
        CaptureManager& sim = Sim();
        const std::string file = c.name + "/" + job.id + ".png";
        const std::string path = o_.outDir + "/" + file;
        const int width = o_.camera.width * o_.rgbScale, height = o_.camera.height * o_.rgbScale;
        sf::Scalar azimuth = 0, elevation = 0;
        sim.GetAtmosphere()->GetSunPosition(azimuth, elevation);
        const sf::Transform sensor = sim.rgb->GetSensorFrame();

        LogRow row;
        row.settled = settled;
        row.before = {job.id, c.name, file, std::to_string(width), std::to_string(height), std::to_string(frames)};
        const char* modes[] = {"auto", "fixed", "capped"};
        row.after.push_back(modes[static_cast<int>(c.mode)]);
        row.after.push_back(std::isnan(exposure.converged) ? "" : Format("%.9g", exposure.converged));
        row.after.push_back(Format("%.9g", exposure.used));
        for(double v : {c.exposureEv, c.jerlov >= 0 ? double(sim.GetOcean()->GetWaterType()) : -1.0, double(azimuth), double(elevation),
                        std::round(c.particles * o_.particleCount), job.x, job.y, job.z, job.roll, job.pitch, job.yaw,
                        double(sensor.getOrigin().x()), double(sensor.getOrigin().y()), double(sensor.getOrigin().z())})
            row.after.push_back(Format("%.10g", v == 0 ? 0.0 : v));
        for(int r = 0; r < 3; ++r)
            for(int k = 0; k < 3; ++k)
                row.after.push_back(Format("%.10g", std::fabs(sensor.getBasis()[r][k]) < 1e-15 ? 0.0 : double(sensor.getBasis()[r][k])));

        auto pixels = std::make_shared<Bytes>(std::move(picture));
        auto before = std::make_shared<Bytes>(std::move(check));
        Pending pending;
        pending.job = job.id;
        pending.isPicture = true;
        pending.row = std::move(row);
        pending.result = writers.Add([=]() {
            Written result;
            result.difference = before->empty() ? waitDifference : MeanAbsoluteDifference(*pixels, *before);
            result.luminance = MeanLuminance(*pixels);
            WritePngRgb(path, pixels->data(), width, height);
            return result;
        });
        pending_.push_back(std::move(pending));
    }

    // ----------------------------------------------------------------------------------------------------
    // Files
    // ----------------------------------------------------------------------------------------------------

    struct LogRow
    {
        std::vector<std::string> before, after; ///< cells left and right of the values computed by the writer
        bool settled = true;
    };

    struct Pending
    {
        std::string job;
        std::future<Written> result;
        bool isPicture = false;
        LogRow row;
    };

    void Queue(const Job& job, std::future<Written> result)
    {
        Pending pending;
        pending.job = job.id;
        pending.result = std::move(result);
        pending_.push_back(std::move(pending));
    }

    void Fail(const std::string& job, const std::string& reason)
    {
        failed_.insert(job);
        Note("job %s failed: %s", job.c_str(), reason.c_str());
    }

    /// Collects finished files in order and writes their log rows; with wait = true until nothing is pending.
    void Finish(bool wait)
    {
        while(!pending_.empty())
        {
            Pending& p = pending_.front();
            if(!wait && p.result.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                break;
            const Written w = p.result.get();
            if(!w.error.empty())
                Fail(p.job, w.error);
            else
            {
                ++files_;
                if(p.isPicture)
                {
                    const bool converged = p.row.settled && (std::isnan(w.difference) || w.difference < STABLE_DIFFERENCE);
                    unstable_ += converged ? 0 : 1;
                    for(const std::string& cell : p.row.before)
                        log_->Text(cell);
                    log_->Text(converged ? "1" : "0");
                    if(std::isnan(w.difference))
                        log_->Empty();
                    else
                        log_->Num(w.difference, 6);
                    log_->Num(w.luminance, 6);
                    for(const std::string& cell : p.row.after)
                        log_->Text(cell);
                    log_->EndRow();
                }
            }
            pending_.pop_front();
        }
        log_->Flush();
    }

    void WriteObjects()
    {
        CsvWriter objects(o_.outDir + "/objects.csv", {"object_id", "entity_name"});
        for(const auto& [id, name] : Sim().objects)
        {
            objects.Text(std::to_string(id)).Text(name);
            objects.EndRow();
        }
        objects.Close();
    }

    void OpenLog()
    {
        log_ = std::make_unique<CsvWriter>(o_.outDir + "/capture_log.csv",
                                           std::vector<std::string>{"sample_id", "condition", "file", "width", "height", "frames", "converged", "frame_difference", "mean_luminance",
                                                                    "exposure_mode", "exposure_auto", "exposure_used", "exposure_ev", "jerlov", "sun_azimuth_deg", "sun_elevation_deg", "particles",
                                                                    "x", "y", "z", "roll", "pitch", "yaw", "cam_x", "cam_y", "cam_z",
                                                                    "cam_r00", "cam_r01", "cam_r02", "cam_r10", "cam_r11", "cam_r12", "cam_r20", "cam_r21", "cam_r22"},
                                           o_.append);
    }

    void WriteInfo()
    {
        const auto text = [](GLenum name) {
            const GLubyte* value = glGetString(name);
            return JsonStr(value != nullptr ? reinterpret_cast<const char*>(value) : "unknown");
        };
        const CameraSpec& c = o_.camera;
        const double focal = c.width / 2.0 / std::tan(c.hfovDeg * SIMD_PI / 360.0);
        std::string j = "{\n";
        j += "  \"scenario\": " + JsonStr(o_.scenario) + ",\n";
        j += Format("  \"camera\": {\"width\": %d, \"height\": %d, \"hfov_deg\": %s, \"fx\": %s, \"fy\": %s, \"cx\": %s, \"cy\": %s},\n", c.width, c.height,
                    JsonNum(c.hfovDeg).c_str(), JsonNum(focal, 12).c_str(), JsonNum(focal, 12).c_str(), JsonNum(c.width / 2.0).c_str(), JsonNum(c.height / 2.0).c_str());
        j += Format("  \"rgb_scale\": %d,\n  \"label_scale\": %d,\n", o_.rgbScale, o_.labelScale);
        j += "  \"label_encoding\": \"object_id = 256 * R + G, 0 = background\",\n";
        j += "  \"depth_encoding\": \"metres along the optical axis = (65536 * R + 256 * G + B) / 10000, 0 = no return\",\n";
        j += "  \"depth_max_m\": " + JsonNum(o_.depthMax) + ",\n";
        j += "  \"quality\": " + JsonStr(o_.quality) + ",\n  \"anti_aliasing\": " + JsonStr(o_.antiAliasing) + ",\n";
        j += "  \"exposure_method\": " + JsonStr(o_.waitForExposure ? "frames" : "direct") + ",\n";
        j += "  \"library_exposure_limit\": " + JsonNum(LIBRARY_EXPOSURE_LIMIT) + ",\n";
        j += "  \"render_radius_m\": " + JsonNum(o_.renderRadius) + ",\n";
        j += Format("  \"particle_count\": %d,\n", o_.particleCount) + "  \"particle_radius_m\": " + JsonNum(o_.particleRadius) + ",\n";
        j += "  \"particle_half_size_m\": [" + JsonNum(o_.particleSizeMin) + ", " + JsonNum(o_.particleSizeMax) + "],\n";
        j += "  \"shader_folder\": " + JsonStr(GetShaderPath()) + ",\n";
        j += "  \"gl_renderer\": " + text(GL_RENDERER) + ",\n  \"gl_version\": " + text(GL_VERSION) + "\n}\n";
        WriteTextFile(o_.outDir + "/capture_info.json", j);
    }

    const CaptureOptions& o_;
    Bytes pictureRgb_;
    std::vector<uint16_t> pictureIds_;
    std::vector<float> pictureDepth_;
    std::unique_ptr<CsvWriter> log_;
    std::deque<Pending> pending_;
    std::set<std::string> failed_;
    int files_ = 0, unstable_ = 0;
};

// ---------------------------------------------------------------------------------------------------------
// Input files
// ---------------------------------------------------------------------------------------------------------

/// Names become file and folder names.
void CheckName(const std::string& name, const std::string& where)
{
    if(name.empty() || name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-.") != std::string::npos || name[0] == '.')
        throw ToolError(where + ": '" + name + "' is not a valid name (use letters, digits, _ - .)");
}

double InRange(const CsvTable& table, size_t row, const std::string& column, double low, double high)
{
    const double value = table.Number(row, column);
    if(value < low || value > high)
        throw ToolError(Format("%s: %s must be between %g and %g", table.Where(row).c_str(), column.c_str(), low, high));
    return value;
}

sf::Transform ReadPose(const CsvTable& t, size_t row)
{
    return MakePose(t.Number(row, "x"), t.Number(row, "y"), t.Number(row, "z"), t.Number(row, "roll"), t.Number(row, "pitch"), t.Number(row, "yaw"));
}

CameraSpec ReadCamera(const std::string& path)
{
    const CsvTable t = CsvTable::Read(path);
    if(t.Rows() != 1)
        throw ToolError(path + " must have exactly one row");
    CameraSpec c;
    const double width = InRange(t, 0, "width", 16, 16384), height = InRange(t, 0, "height", 16, 16384);
    c.width = static_cast<int>(width);
    c.height = static_cast<int>(height);
    if(c.width != width || c.height != height || c.width % 2 != 0 || c.height % 2 != 0)
        throw ToolError(path + ": width and height must be even whole numbers (the library rounds odd sizes up)");
    c.hfovDeg = InRange(t, 0, "hfov_deg", 1, 170);
    c.nearPlane = InRange(t, 0, "near", 0.01, 10);
    c.farPlane = InRange(t, 0, "far", c.nearPlane * 2, 1e6);
    c.mount = ReadPose(t, 0);
    return c;
}

std::vector<LampSpec> ReadLamps(const std::string& path)
{
    const CsvTable t = CsvTable::Read(path);
    if(t.Rows() > 32)
        throw ToolError(path + ": the library supports at most 32 spot lights");
    std::vector<LampSpec> lamps;
    for(size_t row = 0; row < t.Rows(); ++row)
    {
        LampSpec lamp;
        lamp.name = t.Text(row, "name");
        CheckName(lamp.name, t.Where(row));
        lamp.mount = ReadPose(t, row);
        lamp.radius = InRange(t, row, "radius_m", 0.01, 10);
        lamp.coneDeg = InRange(t, row, "cone_deg", 1, 88); // the shadow projection of the library uses twice this angle
        if(lamp.coneDeg > 80)
            Note("lamp %s: shadows are coarse with a cone above 80 degrees", lamp.name.c_str());
        lamp.lumens = InRange(t, row, "lumens", 0.001, 1e9);
        lamp.kelvin = InRange(t, row, "color_temperature_k", 1000, 20000);
        lamps.push_back(lamp);
    }
    return lamps;
}

std::vector<Condition> ReadConditions(const std::string& path)
{
    const CsvTable t = CsvTable::Read(path);
    std::vector<Condition> conditions;
    for(size_t row = 0; row < t.Rows(); ++row)
    {
        Condition c;
        c.name = t.Text(row, "name");
        CheckName(c.name, t.Where(row));
        if(c.name == "labels" || c.name == "depth")
            throw ToolError(t.Where(row) + ": '" + c.name + "' is the name of an output folder, choose another one");
        for(const Condition& other : conditions)
            if(other.name == c.name)
                throw ToolError(t.Where(row) + ": condition '" + c.name + "' is defined twice");
        c.jerlov = InRange(t, row, "jerlov", -1, 1);
        c.particles = InRange(t, row, "particles", 0, 1);
        c.sunAzimuth = InRange(t, row, "sun_azimuth_deg", -360, 360);
        c.sunAzimuth -= 360 * std::round(c.sunAzimuth / 360); // the library clamps to [-180, 180]
        c.sunElevation = InRange(t, row, "sun_elevation_deg", -90, 90);
        c.exposureEv = InRange(t, row, "exposure_ev", -20, 20);
        const double settle = InRange(t, row, "settle_frames", 0, 100000);
        c.settleFrames = static_cast<int>(settle);
        const std::string mode = t.Text(row, "exposure_mode", "auto");
        if(mode == "auto")
            c.mode = ExposureMode::AUTO;
        else if(mode == "fixed" || mode == "capped")
        {
            c.mode = mode == "fixed" ? ExposureMode::FIXED : ExposureMode::CAPPED;
            c.exposureValue = InRange(t, row, "exposure_value", 1e-12, 1e6);
        }
        else
            throw ToolError(t.Where(row) + ": exposure_mode '" + mode + "' is not auto, fixed or capped");
        conditions.push_back(c);
    }
    return conditions;
}

std::vector<Job> ReadJobs(const std::string& path, const std::vector<Condition>& conditions, size_t first, size_t count)
{
    const CsvTable t = CsvTable::Read(path);
    t.Require({"sample_id", "x", "y", "z", "roll", "pitch", "yaw", "conditions"});
    std::vector<Job> jobs;
    std::set<std::string> ids;
    for(size_t row = 0; row < t.Rows(); ++row)
    {
        Job job;
        job.id = t.Text(row, "sample_id");
        CheckName(job.id, t.Where(row));
        if(!ids.insert(job.id).second)
            throw ToolError(t.Where(row) + ": sample_id '" + job.id + "' appears twice, its files would be overwritten");
        job.x = t.Number(row, "x");
        job.y = t.Number(row, "y");
        job.z = t.Number(row, "z");
        job.roll = t.Number(row, "roll");
        job.pitch = t.Number(row, "pitch");
        job.yaw = t.Number(row, "yaw");
        std::string list = t.Text(row, "conditions");
        while(!list.empty())
        {
            const size_t bar = list.find('|');
            const std::string name = list.substr(0, bar);
            list = bar == std::string::npos ? "" : list.substr(bar + 1);
            size_t index = 0;
            while(index < conditions.size() && conditions[index].name != name)
                ++index;
            if(index == conditions.size())
                throw ToolError(t.Where(row) + ": condition '" + name + "' is not defined");
            if(std::find(job.conditions.begin(), job.conditions.end(), index) != job.conditions.end())
                throw ToolError(t.Where(row) + ": condition '" + name + "' is listed twice");
            job.conditions.push_back(index);
        }
        // Seed from the pose (FNV-1a over its text): the same pose always gets the same particles, another pose other ones
        const std::string text = Format("%.6f %.6f %.6f %.6f %.6f %.6f", job.x, job.y, job.z, job.roll, job.pitch, job.yaw);
        job.particleSeed = 1469598103934665603ull;
        for(char ch : text)
            job.particleSeed = (job.particleSeed ^ static_cast<unsigned char>(ch)) * 1099511628211ull;
        if(row >= first && row - first < count)
            jobs.push_back(job);
    }
    return jobs;
}

sf::RenderQuality Quality(const std::string& name)
{
    return name == "high" ? sf::RenderQuality::HIGH : name == "medium" ? sf::RenderQuality::MEDIUM : name == "low" ? sf::RenderQuality::LOW : sf::RenderQuality::DISABLED;
}

/// Texture options of the library that do not change the picture. A value set by the user wins.
void SetDefaultEnvironment(const char* name, const char* value)
{
    if(std::getenv(name) != nullptr)
        return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

} // namespace

void PrintCaptureHelp()
{
    Out("auv_sim_tool capture --data DIR --scenario FILE --jobs jobs.csv --conditions conditions.csv --camera camera.csv --out DIR\n"
        "    [--lamps lamps.csv]            lamps on the vehicle (none = no lamps)\n"
        "    [--rgb-scale 1] [--label-scale 3]   size of the colour and segmentation pictures relative to camera.csv\n"
        "    [--quality low|medium|high]    shadow maps and anti-aliasing (default high)\n"
        "    [--aa auto|off|low|medium|high] FXAA; auto = as --quality, but off when --rgb-scale is 2 or more\n"
        "    [--no-rgb] [--no-labels] [--depth-max 20]\n"
        "    [--render-radius 25]           metres around the camera in which static bodies are drawn, 0 = everything\n"
        "    [--particle-count 5000] [--particle-radius 3] [--particle-size-min 0.002] [--particle-size-max 0.007]   metres\n"
        "    [--exposure-method direct|frames]   direct = converged value from one frame, frames = wait like a running camera\n"
        "    [--min-frames 60] [--max-frames 160]   only for --exposure-method frames\n"
        "    [--no-verify]                  skip the second frame that proves that the picture is stable\n"
        "    [--start-index N] [--limit N]  part of jobs.csv, first row = 0; with N > 0 the log is continued\n"
        "    [--writers 4]                  threads that compress PNG files\n");
}

int RunCapture(int argc, char** argv)
{
    const Args args(argc, argv, 2,
                    {"data", "scenario", "jobs", "conditions", "camera", "lamps", "out", "rgb-scale", "label-scale", "quality", "aa", "min-frames", "max-frames",
                     "particle-count", "particle-radius", "particle-size-min", "particle-size-max", "render-radius", "depth-max", "start-index", "limit", "exposure-method", "writers"},
                    {"no-rgb", "no-labels", "no-verify"});
    CaptureOptions o;
    o.dataDir = DataDirectory(args.Str("data"));
    o.scenario = ScenarioPath(args.Str("scenario"), o.dataDir);
    o.outDir = args.Str("out");
    o.rgb = !args.Flag("no-rgb");
    o.labels = !args.Flag("no-labels");
    if(!o.rgb && !o.labels)
        throw ToolError("--no-rgb together with --no-labels leaves nothing to do");
    o.rgbScale = args.Int("rgb-scale", 1, 1, 8);
    o.labelScale = args.Int("label-scale", 3, 1, 8);
    o.verify = !args.Flag("no-verify");
    o.waitForExposure = args.Choice("exposure-method", "direct", {"direct", "frames"}) == "frames";
    o.minFrames = args.Int("min-frames", 60, COMPARED_FRAMES + 1, 100000);
    o.maxFrames = args.Int("max-frames", 160, o.minFrames, 100000);
    o.particleCount = args.Int("particle-count", 5000, 1, 1000000);
    o.particleRadius = args.Num("particle-radius", 3, 0.1, 100);
    o.particleSizeMin = args.Num("particle-size-min", 0.002, 0, 1);
    o.particleSizeMax = args.Num("particle-size-max", 0.007, o.particleSizeMin, 1);
    o.renderRadius = args.Num("render-radius", 25, 0, 1e6);
    o.writers = args.Int("writers", 4, 1, 32);
    o.quality = args.Choice("quality", "high", {"low", "medium", "high"});
    o.antiAliasing = args.Choice("aa", "auto", {"auto", "off", "low", "medium", "high"});
    if(o.antiAliasing == "auto")
        o.antiAliasing = o.rgbScale >= 2 ? "off" : o.quality;

    // Read and check every file before a window opens
    o.camera = ReadCamera(args.Str("camera"));
    o.depthMax = args.Num("depth-max", 20, o.camera.nearPlane * 2, 1600);
    if(args.Has("lamps"))
        o.lamps = ReadLamps(args.Str("lamps"));
    o.conditions = ReadConditions(args.Str("conditions"));
    const int first = args.Int("start-index", 0, 0, 1000000000);
    const int limit = args.Int("limit", 1000000000, 0, 1000000000);
    o.append = first > 0;
    o.jobs = ReadJobs(args.Str("jobs"), o.conditions, static_cast<size_t>(first), static_cast<size_t>(limit));
    MakeDirectory(o.outDir);
    if(o.rgb)
        for(const Condition& c : o.conditions)
            for(const Job& job : o.jobs)
                if(std::find(job.conditions.begin(), job.conditions.end(), size_t(&c - o.conditions.data())) != job.conditions.end())
                {
                    MakeDirectory(o.outDir + "/" + c.name);
                    break;
                }
    if(o.labels)
    {
        MakeDirectory(o.outDir + "/labels");
        MakeDirectory(o.outDir + "/depth");
    }
    if(o.jobs.empty())
    {
        Out("capture: no jobs in the selected range\n");
        return 0;
    }

    o.render.windowW = 320;
    o.render.windowH = 240;
    o.render.shadows = Quality(o.quality);
    o.render.aa = Quality(o.antiAliasing);
    o.render.ocean = sf::RenderQuality::HIGH;
    o.render.ao = sf::RenderQuality::DISABLED;  // never drawn under water, but its buffers would be allocated
    o.render.ssr = sf::RenderQuality::DISABLED; // only for looks with reflectivity
    o.render.verticalSync = false;

    SetDefaultEnvironment("STONEFISH_TEX_DEDUP", "1");
    SetDefaultEnvironment("STONEFISH_TEX_LAZY", "1");
    if(std::getenv("STONEFISH_ABSORPTION_SCALE") != nullptr)
        Note("STONEFISH_ABSORPTION_SCALE is set: the water colour is not physical");
    SDL_SetMainReady();
    SDL_SetHint(SDL_HINT_WINDOW_NO_ACTIVATION_WHEN_SHOWN, "1"); // do not take the keyboard away from other programs

    CaptureApp& app = *new CaptureApp(o, std::make_unique<CaptureManager>(o)); // never deleted, see main()
    app.Run(false); // no physics thread, simulation time stays 0
    return app.failedJobs == 0 ? 0 : 1;
}

} // namespace simtool
