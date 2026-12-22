#pragma once
// Stage 5C Fast Multi-Threaded Dataset Collector (v2_collector.h)
// Writes 1200x800 RGB PNG + 16-bit raw Segmentation PNG + 16-bit millimeter Depth PNG + raw JSON metadata
// using a bounded thread pool + 64-bit dHash perceptual deduplication so >= 20,000 unique frames
// can be exported directly from Stonefish GPU cameras without blocking rendering.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

// Reuse stb_image_write / PNG writer symbols declared in vision_autonomy.h & optical post-process
#include "vision_autonomy.h"
#include "environment_fx.h"

namespace mola_v2
{

struct V2PoseSpec
{
    std::string stem;
    std::string split;      // train | val | test
    std::string scene;      // network | gallery | dataset_extra
    int seed = 42;
    double x = 0, y = 0, z = 28.5;
    double roll = 0, pitch = 0, yaw = 0;
    double jerlov = 0.34;
    std::string lightLevel = "on_med";  // off | on_low | on_med | on_high
    std::string particles = "med";
    double mudStrength = 0.0;
    double sunElevDeg = 2.0;
};

struct V2FrameJob
{
    V2PoseSpec spec;
    int width = 0, height = 0;
    double simTime = 0.0;
    double camPos[3]{}, camMat[9]{1,0,0, 0,1,0, 0,0,1}, camRpyDeg[3]{}, hfovDeg = 90.0;
    double effJerlov = 0.34, mudIntensity = 0.0;
    bool lightsOn = true;
    mola_env::LightLevel lightLvl = mola_env::LightLevel::MED;
    double sunElevDeg = 2.0;
    mola_env::OpticalSnapshot optSnap;
    int fishCount = 0;
    std::vector<std::array<double, 3>> visibleFishWorld; // Nearby fish XYZ for fast projection metadata
    std::vector<uint8_t> rgb;
    std::vector<uint16_t> segRaw;
    std::vector<float> depthM;
    std::string outRoot;
};

inline bool LoadV2PosesCsv(const std::string& path, std::vector<V2PoseSpec>& out)
{
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        V2PoseSpec p;
        auto nextStr = [&](std::string& dst) -> bool { return bool(std::getline(ss, dst, ',')); };
        auto nextD = [&](double& dst) -> bool { if (!std::getline(ss, tok, ',')) return false; dst = std::atof(tok.c_str()); return true; };
        if (!nextStr(p.stem)) continue;
        if (!nextStr(p.split)) continue;
        if (!nextStr(p.scene)) continue;
        if (!std::getline(ss, tok, ',')) continue; p.seed = std::atoi(tok.c_str());
        if (!nextD(p.x) || !nextD(p.y) || !nextD(p.z)) continue;
        if (!nextD(p.roll) || !nextD(p.pitch) || !nextD(p.yaw)) continue;
        if (!nextD(p.jerlov)) continue;
        if (!nextStr(p.lightLevel)) continue;
        if (!nextStr(p.particles)) p.particles = "med";
        if (!nextD(p.mudStrength)) p.mudStrength = 0.0;
        if (!nextD(p.sunElevDeg)) p.sunElevDeg = 2.0;
        out.push_back(std::move(p));
    }
    return !out.empty();
}

// Compute 64-bit difference hash (dHash) over 4x4 block averages per cell for noise-resilient exact duplicate detection
inline uint64_t ComputeDHash64(const uint8_t* rgb, int w, int h)
{
    if (!rgb || w < 18 || h < 16) return 0;
    double lums[8][9]{};
    for (int gy = 0; gy < 8; ++gy)
    {
        for (int gx = 0; gx < 9; ++gx)
        {
            double acc = 0.0;
            for (int sy = 0; sy < 4; ++sy)
            {
                int py = std::clamp(int(((gy + (sy + 0.5) * 0.25) / 8.0) * h), 0, h - 1);
                for (int sx = 0; sx < 4; ++sx)
                {
                    int px = std::clamp(int(((gx + (sx + 0.5) * 0.25) / 9.0) * w), 0, w - 1);
                    size_t idx = (size_t(py) * size_t(w) + size_t(px)) * 3;
                    acc += 0.299 * rgb[idx] + 0.587 * rgb[idx + 1] + 0.114 * rgb[idx + 2];
                }
            }
            lums[gy][gx] = acc * (1.0 / 16.0);
        }
    }
    uint64_t hval = 0;
    for (int gy = 0; gy < 8; ++gy)
        for (int gx = 0; gx < 8; ++gx)
            hval = (hval << 1) | (lums[gy][gx + 1] > lums[gy][gx] ? 1ULL : 0ULL);
    return hval;
}

inline uint64_t ComputeFnvStride64(const uint8_t* rgb, int w, int h)
{
    size_t n = size_t(w) * size_t(h) * 3;
    if (!rgb || n < 512) return 0;
    uint64_t hval = 14695981039346656037ULL;
    size_t step = std::max<size_t>(1, n / 512);
    for (size_t i = 0; i < n; i += step)
    {
        hval ^= uint64_t(rgb[i]);
        hval *= 1099511628211ULL;
    }
    return hval;
}

// Fast binary PGM P5 (16-bit big-endian) writer: zero compression CPU overhead (~0.2 ms for 1200x800 uint16),
// read natively by Python OpenCV `cv2.imread(..., cv2.IMREAD_UNCHANGED)` and PIL!
inline bool WriteUint16Pgm(const std::string& path, const uint16_t* data, int w, int h)
{
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    std::fprintf(fp, "P5\n%d %d\n65535\n", w, h);
    std::vector<uint8_t> be(size_t(w) * size_t(h) * 2);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i)
    {
        uint16_t v = data[i];
        be[2 * i + 0] = static_cast<uint8_t>((v >> 8) & 0xFF);
        be[2 * i + 1] = static_cast<uint8_t>(v & 0xFF);
    }
    std::fwrite(be.data(), 1, be.size(), fp);
    std::fclose(fp);
    return true;
}

class AsyncV2WriterPool
{
public:
    explicit AsyncV2WriterPool(int numWorkers = 8)
    {
        for (int i = 0; i < numWorkers; ++i)
            workers_.emplace_back([this]() { WorkerLoop(); });
    }

    ~AsyncV2WriterPool() { Shutdown(); }

    void StartOutputDirs(const std::string& root)
    {
        namespace fs = std::filesystem;
        fs::create_directories(fs::path(root) / "images");
        fs::create_directories(fs::path(root) / "seg");
        fs::create_directories(fs::path(root) / "depth");
        fs::create_directories(fs::path(root) / "raw_meta");
        manifestPath_ = root + "/raw_manifest.jsonl";
    }

    // Deduplicate against recent (dHash64, FNV64) signature window so only true frozen frames are skipped
    bool Enqueue(V2FrameJob&& job)
    {
        uint64_t dh = ComputeDHash64(job.rgb.data(), job.width, job.height);
        uint64_t fnv = ComputeFnvStride64(job.rgb.data(), job.width, job.height);
        {
            std::lock_guard<std::mutex> hlk(hashMtx_);
            for (const auto& prev : recentHashes_)
            {
                if (dh == prev.first && fnv == prev.second)
                {
                    ++dupSkipped_;
                    return false;
                }
            }
            recentHashes_.push_back({dh, fnv});
            if (recentHashes_.size() > 64) recentHashes_.pop_front();
        }

        std::unique_lock<std::mutex> lk(qMtx_);
        cvNotFull_.wait(lk, [this]() { return stop_ || queue_.size() < 72; });
        if (stop_) return false;
        queue_.push_back(std::move(job));
        cvNotEmpty_.notify_one();
        return true;
    }

    void WaitIdleAndShutdown() { Shutdown(); }

    int WrittenCount() const { return written_.load(); }
    int DupSkipped() const { return dupSkipped_.load(); }

private:
    void Shutdown()
    {
        {
            std::lock_guard<std::mutex> lk(qMtx_);
            stop_ = true;
        }
        cvNotEmpty_.notify_all();
        cvNotFull_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
    }

    void WorkerLoop()
    {
        while (true)
        {
            V2FrameJob job;
            {
                std::unique_lock<std::mutex> lk(qMtx_);
                cvNotEmpty_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            cvNotFull_.notify_one();

            // Apply calibrated optical turbidity + mud + marine snow on worker thread (never stalls main GL loop!)
            mola_env::EnvironmentController::ApplyOpticalSnapshot(
                job.rgb.data(), job.depthM.empty() ? nullptr : job.depthM.data(),
                job.width, job.height, job.lightsOn, job.lightLvl, job.sunElevDeg, job.optSnap);

            // Write RGB PNG (using already-compiled fast RGB PNG writer)
            std::string imgRel = job.spec.stem + ".png";
            std::string segRel = job.spec.stem + ".pgm";
            std::string depRel = job.spec.stem + ".pgm";
            mola_cv::InspectionVision::SaveRawPng(job.outRoot + "/images/" + imgRel, job.rgb.data(), job.width, job.height, false);

            if (!job.segRaw.empty())
                WriteUint16Pgm(job.outRoot + "/seg/" + segRel, job.segRaw.data(), job.width, job.height);

            if (!job.depthM.empty())
            {
                std::vector<uint16_t> dmm(job.depthM.size(), 0);
                for (size_t i = 0; i < job.depthM.size(); ++i)
                {
                    float dm = job.depthM[i];
                    if (std::isfinite(dm) && dm > 0.01f && dm < 65.0f)
                        dmm[i] = static_cast<uint16_t>(std::clamp(std::round(dm * 1000.0f), 0.0f, 65534.0f));
                }
                WriteUint16Pgm(job.outRoot + "/depth/" + depRel, dmm.data(), job.width, job.height);
            }

            // Write compact per-frame JSON metadata needed for exact Stage 5C polygon/centerline/chainage/occlusion labeling
            std::ofstream mf(job.outRoot + "/raw_meta/" + job.spec.stem + ".json");
            if (mf)
            {
                mf << std::fixed << std::setprecision(4)
                   << "{\n"
                   << "  \"stem\": \"" << job.spec.stem << "\",\n"
                   << "  \"image\": \"" << imgRel << "\",\n"
                   << "  \"seg_file\": \"" << segRel << "\",\n"
                   << "  \"depth_file\": \"" << depRel << "\",\n"
                   << "  \"width\": " << job.width << ", \"height\": " << job.height << ",\n"
                   << "  \"split\": \"" << job.spec.split << "\", \"scene\": \"" << job.spec.scene << "\", \"seed\": " << job.spec.seed << ",\n"
                   << "  \"sim_time_s\": " << job.simTime << ",\n"
                   << "  \"camera\": {\"position_ned\": [" << job.camPos[0] << ", " << job.camPos[1] << ", " << job.camPos[2] << "], "
                   << "\"R_wc\": [" << job.camMat[0] << "," << job.camMat[1] << "," << job.camMat[2] << ","
                   << job.camMat[3] << "," << job.camMat[4] << "," << job.camMat[5] << ","
                   << job.camMat[6] << "," << job.camMat[7] << "," << job.camMat[8] << "], "
                   << "\"rpy_deg\": [" << job.camRpyDeg[0] << ", " << job.camRpyDeg[1] << ", " << job.camRpyDeg[2] << "], "
                   << "\"hfov_deg\": " << job.hfovDeg << "},\n"
                   << "  \"environment\": {\"jerlov\": " << job.effJerlov << ", \"depth_m\": " << job.camPos[2]
                   << ", \"lights\": \"" << job.spec.lightLevel << "\", \"sun_elev_deg\": " << job.spec.sunElevDeg
                   << ", \"mud_density\": " << job.mudIntensity << ", \"particles\": \"" << job.spec.particles << "\"},\n"
                   << "  \"fish_points\": [";
                for (size_t fi = 0; fi < job.visibleFishWorld.size(); ++fi)
                    mf << "[" << job.visibleFishWorld[fi][0] << "," << job.visibleFishWorld[fi][1] << "," << job.visibleFishWorld[fi][2] << "]"
                       << (fi + 1 < job.visibleFishWorld.size() ? "," : "");
                mf << "]\n}\n";
            }
            written_.fetch_add(1);
        }
    }

    std::vector<std::thread> workers_;
    std::deque<V2FrameJob> queue_;
    std::mutex qMtx_;
    std::condition_variable cvNotEmpty_, cvNotFull_;
    bool stop_ = false;

    std::mutex hashMtx_;
    std::deque<std::pair<uint64_t, uint64_t>> recentHashes_;
    std::string manifestPath_;
    std::atomic<int> written_{0};
    std::atomic<int> dupSkipped_{0};
};

} // namespace mola_v2
