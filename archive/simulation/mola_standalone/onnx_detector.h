#pragma once
// Stage 5.1 & 5C.5: Asynchronous C++ ONNX Runtime Inference Engine
// Runs pipe_seg.onnx ([1,3,256,384] -> [1,1,256,384]) and defect_detector*.onnx ([1,3,H,W] read from the model -> [1,N,13])
// on a dedicated worker thread so Stonefish physics (100 Hz) and OpenGL rendering never stall.

#if defined(_WIN32) && !defined(MOLA_DISABLE_ONNX) && !defined(MOLA_USE_ONNX)
#define MOLA_USE_ONNX 1
#endif
#ifdef MOLA_USE_ONNX
#if __has_include(<onnxruntime/onnxruntime_cxx_api.h>)
#include <onnxruntime/onnxruntime_cxx_api.h>
#else
#include <onnxruntime_cxx_api.h>
#endif
#endif
#include "vision_autonomy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mola_ai
{

enum class DetectorMode { CLASSIC = 0, AI = 1, BOTH = 2 };
enum class TrackerMode  { CLASSIC = 0, AI = 1 };

inline DetectorMode ParseDetectorMode(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "ai") return DetectorMode::AI;
    if (s == "both") return DetectorMode::BOTH;
    return DetectorMode::CLASSIC;
}

inline TrackerMode ParseTrackerMode(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "ai") return TrackerMode::AI;
    return TrackerMode::CLASSIC;
}

inline const char* DefectClassName(int id)
{
    static const char* NAMES[8] = {
        "crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"
    };
    return (id >= 0 && id < 8) ? NAMES[id] : "crack";
}

struct AiOutputs
{
    mola_cv::PipeTrackResult pipeTrack;
    std::vector<mola_cv::RawDetection> dets;
    double lastDetMs = 0.0;
    double lastSegMs = 0.0;
    bool hasValidSeg = false;
    bool hasValidDet = false;
};

#ifdef MOLA_USE_ONNX
class OnnxEngine
{
public:
    OnnxEngine() = default;
    ~OnnxEngine() { Shutdown(); }

    bool Init(const std::string& detModelPath, const std::string& segModelPath, float confThresh = 0.28f)
    {
        namespace fs = std::filesystem;
        confThresh_ = confThresh;
        try
        {
            env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "mola_onnx");
            Ort::SessionOptions sop;
            sop.SetIntraOpNumThreads(4);
            sop.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            if (!detModelPath.empty() && fs::exists(detModelPath))
            {
#ifdef _WIN32
                std::wstring wpath = fs::path(detModelPath).wstring();
                detSess_ = std::make_unique<Ort::Session>(*env_, wpath.c_str(), sop);
#else
                detSess_ = std::make_unique<Ort::Session>(*env_, detModelPath.c_str(), sop);
#endif
                Ort::AllocatorWithDefaultOptions alloc;
                auto inN = detSess_->GetInputNameAllocated(0, alloc);
                auto outN = detSess_->GetOutputNameAllocated(0, alloc);
                detInName_ = inN.get();
                detOutName_ = outN.get();
                // Input size comes from the model (v1/v2: 480x320, v3: 960x640); dynamic dims keep the default.
                auto inShape = detSess_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
                if (inShape.size() == 4 && inShape[2] > 0 && inShape[3] > 0)
                {
                    detH_ = int(inShape[2]);
                    detW_ = int(inShape[3]);
                }
                std::printf("[ONNX] Loaded defect detector: %s (input %dx%d)\n", detModelPath.c_str(), detW_, detH_);
            }
            if (!segModelPath.empty() && fs::exists(segModelPath))
            {
#ifdef _WIN32
                std::wstring wpath = fs::path(segModelPath).wstring();
                segSess_ = std::make_unique<Ort::Session>(*env_, wpath.c_str(), sop);
#else
                segSess_ = std::make_unique<Ort::Session>(*env_, segModelPath.c_str(), sop);
#endif
                Ort::AllocatorWithDefaultOptions alloc;
                auto inN = segSess_->GetInputNameAllocated(0, alloc);
                auto outN = segSess_->GetOutputNameAllocated(0, alloc);
                segInName_ = inN.get();
                segOutName_ = outN.get();
                std::printf("[ONNX] Loaded pipe segmentation: %s\n", segModelPath.c_str());
            }
        }
        catch (const Ort::Exception& ex)
        {
            std::printf("[ONNX-WARN] Init failed (%s) -> AI fallback disabled\n", ex.what());
            detSess_.reset();
            segSess_.reset();
            return false;
        }

        if (detSess_ || segSess_)
        {
            stop_ = false;
            worker_ = std::thread([this]() { WorkerLoop(); });
            return true;
        }
        return false;
    }

    void Shutdown()
    {
        {
            std::lock_guard<std::mutex> lk(inMtx_);
            stop_ = true;
        }
        inCv_.notify_all();
        if (worker_.joinable()) worker_.join();
        detSess_.reset();
        segSess_.reset();
        env_.reset();
    }

    bool IsDetReady() const { return detSess_ != nullptr; }
    bool IsSegReady() const { return segSess_ != nullptr; }

    // Non-blocking submit from camera callback (overwrites pending frame if worker is busy)
    void SubmitAsync(const uint8_t* rgb, int w, int h)
    {
        if ((!detSess_ && !segSess_) || !rgb || w <= 0 || h <= 0) return;
        std::lock_guard<std::mutex> lk(inMtx_);
        pendRgb_.assign(rgb, rgb + size_t(w) * size_t(h) * 3);
        pendW_ = w;
        pendH_ = h;
        hasPending_ = true;
        inCv_.notify_one();
    }

    // Synchronous run (for deterministic offline image replay / verification)
    AiOutputs RunSync(const uint8_t* rgb, int w, int h)
    {
        AiOutputs res;
        if (!rgb || w <= 0 || h <= 0) return res;
        if (segSess_)
        {
            auto t0 = std::chrono::steady_clock::now();
            res.pipeTrack = InferPipeSeg(rgb, w, h);
            res.lastSegMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            res.hasValidSeg = true;
        }
        if (detSess_)
        {
            auto t0 = std::chrono::steady_clock::now();
            res.dets = InferDefects(rgb, w, h);
            res.lastDetMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            res.hasValidDet = true;
        }
        return res;
    }

    AiOutputs LatestOutputs() const
    {
        std::lock_guard<std::mutex> lk(outMtx_);
        return latest_;
    }

    double AvgDetMs() const { return detCalls_.load() > 0 ? detMsAccum_ / detCalls_.load() : 0.0; }
    double AvgSegMs() const { return segCalls_.load() > 0 ? segMsAccum_ / segCalls_.load() : 0.0; }

private:
    static void ResizeBilinearCHW(const uint8_t* rgb, int srcW, int srcH, int dstW, int dstH, std::vector<float>& outCHW)
    {
        outCHW.resize(size_t(3) * dstW * dstH);
        const float sx = float(srcW) / float(dstW);
        const float sy = float(srcH) / float(dstH);
        const size_t plane = size_t(dstW) * dstH;
        for (int dy = 0; dy < dstH; ++dy)
        {
            int fy = std::clamp(int((dy + 0.5f) * sy), 0, srcH - 1);
            for (int dx = 0; dx < dstW; ++dx)
            {
                int fx = std::clamp(int((dx + 0.5f) * sx), 0, srcW - 1);
                size_t si = (size_t(fy) * srcW + fx) * 3;
                size_t di = size_t(dy) * dstW + dx;
                outCHW[di + 0 * plane] = rgb[si + 0] * (1.0f / 255.0f);
                outCHW[di + 1 * plane] = rgb[si + 1] * (1.0f / 255.0f);
                outCHW[di + 2 * plane] = rgb[si + 2] * (1.0f / 255.0f);
            }
        }
    }

    mola_cv::PipeTrackResult InferPipeSeg(const uint8_t* rgb, int srcW, int srcH)
    {
        mola_cv::PipeTrackResult res{};
        if (!segSess_) return res;
        constexpr int W = 384, H = 256;
        std::vector<float> inp;
        ResizeBilinearCHW(rgb, srcW, srcH, W, H, inp);

        std::array<int64_t, 4> shape{1, 3, H, W};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inT = Ort::Value::CreateTensor<float>(mem, inp.data(), inp.size(), shape.data(), shape.size());
        const char* inNames[] = {segInName_.c_str()};
        const char* outNames[] = {segOutName_.c_str()};
        auto outs = segSess_->Run(Ort::RunOptions{nullptr}, inNames, &inT, 1, outNames, 1);
        const float* prob = outs[0].GetTensorData<float>();

        // Extract pipe centroid & orientation from bottom 75% of predicted pipe mask
        double sumW = 0.0, sumX = 0.0, sumY = 0.0;
        double sumTopX = 0.0, sumTopW = 0.0, sumBotX = 0.0, sumBotW = 0.0;
        int fgCount = 0;
        for (int y = H / 5; y < H - 4; ++y)
        {
            for (int x = 0; x < W; ++x)
            {
                float p = prob[y * W + x];
                if (p < 0.45f) continue;
                ++fgCount;
                double w = double(p);
                sumW += w;
                sumX += w * x;
                sumY += w * y;
                if (y < H / 2) { sumTopX += w * x; sumTopW += w; }
                else           { sumBotX += w * x; sumBotW += w; }
            }
        }
        double cov = double(fgCount) / double(W * H);
        if (sumW > 45.0 && cov >= 0.015)
        {
            double cx = sumX / sumW;
            res.valid = true;
            res.confidence = std::clamp(cov / 0.14, 0.25, 0.99);
            res.centerNorm = std::clamp((cx / double(W) - 0.5) * 2.0, -1.0, 1.0);
            res.imgW = srcW;
            res.imgH = srcH;
            res.dw = W;
            res.dh = H;
            res.rowLeft.assign(H, 0);
            res.rowRight.assign(H, 0);
            res.rowValid.assign(H, 0);
            for (int y = H / 5; y < H - 4; ++y)
            {
                int l = W, r = -1;
                for (int x = 0; x < W; ++x)
                {
                    if (prob[y * W + x] >= 0.45f)
                    {
                        if (x < l) l = x;
                        if (x > r) r = x;
                    }
                }
                if (r > l + 4)
                {
                    res.rowLeft[y] = l;
                    res.rowRight[y] = r;
                    res.rowValid[y] = 1;
                }
            }
            if (sumTopW > 12.0 && sumBotW > 12.0)
            {
                double xTop = sumTopX / sumTopW;
                double xBot = sumBotX / sumBotW;
                res.angleRad = std::clamp(std::atan2(xTop - xBot, double(H) * 0.42), -0.9, 0.9);
            }
        }
        return res;
    }

    std::vector<mola_cv::RawDetection> InferDefects(const uint8_t* rgb, int srcW, int srcH)
    {
        std::vector<mola_cv::RawDetection> kept;
        if (!detSess_) return kept;
        const int W = detW_, H = detH_;
        std::vector<float> inp;
        ResizeBilinearCHW(rgb, srcW, srcH, W, H, inp);

        std::array<int64_t, 4> shape{1, 3, H, W};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inT = Ort::Value::CreateTensor<float>(mem, inp.data(), inp.size(), shape.data(), shape.size());
        const char* inNames[] = {detInName_.c_str()};
        const char* outNames[] = {detOutName_.c_str()};
        auto outs = detSess_->Run(Ort::RunOptions{nullptr}, inNames, &inT, 1, outNames, 1);

        auto tinfo = outs[0].GetTensorTypeAndShapeInfo();
        auto dims = tinfo.GetShape(); // [1, N, 13]
        if (dims.size() != 3 || dims[2] < 6) return kept;
        int N = int(dims[1]);
        int C = int(dims[2]);
        const float* ptr = outs[0].GetTensorData<float>();

        struct Cand { float x1, y1, x2, y2, sc; int cls; };
        std::vector<Cand> cands;
        const float sx = float(srcW) / float(W);
        const float sy = float(srcH) / float(H);
        for (int i = 0; i < N; ++i)
        {
            const float* row = ptr + i * C;
            float obj = row[4];
            if (obj < confThresh_ * 0.65f) continue;
            int bestC = 0;
            float bestP = row[5];
            for (int c = 1; c < std::min(8, C - 5); ++c)
                if (row[5 + c] > bestP) { bestP = row[5 + c]; bestC = c; }
            float sc = obj * bestP;
            if (sc < confThresh_) continue;
            float cx = row[0] * sx, cy = row[1] * sy, bw = row[2] * sx, bh = row[3] * sy;
            cands.push_back({std::max(0.0f, cx - 0.5f * bw), std::max(0.0f, cy - 0.5f * bh),
                             std::min(float(srcW), cx + 0.5f * bw), std::min(float(srcH), cy + 0.5f * bh), sc, bestC});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });

        std::vector<bool> sup(cands.size(), false);
        for (size_t i = 0; i < cands.size(); ++i)
        {
            if (sup[i]) continue;
            const auto& a = cands[i];
            mola_cv::RawDetection d{};
            d.type = DefectClassName(a.cls);
            d.conf = double(a.sc);
            d.x0 = int(a.x1);
            d.y0 = int(a.y1);
            d.x1 = std::max(d.x0 + 2, int(a.x2));
            d.y1 = std::max(d.y0 + 2, int(a.y2));
            kept.push_back(d);
            if (kept.size() >= 20) break;

            for (size_t j = i + 1; j < cands.size(); ++j)
            {
                if (sup[j]) continue;
                const auto& b = cands[j];
                float ix0 = std::max(a.x1, b.x1), iy0 = std::max(a.y1, b.y1);
                float ix1 = std::min(a.x2, b.x2), iy1 = std::min(a.y2, b.y2);
                float inter = std::max(0.0f, ix1 - ix0) * std::max(0.0f, iy1 - iy0);
                float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
                if (inter / std::max(1e-4f, ua) > 0.45f) sup[j] = true;
            }
        }
        return kept;
    }

    void WorkerLoop()
    {
        while (true)
        {
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            {
                std::unique_lock<std::mutex> lk(inMtx_);
                inCv_.wait(lk, [this]() { return stop_ || hasPending_; });
                if (stop_) break;
                rgb = std::move(pendRgb_);
                w = pendW_; h = pendH_;
                hasPending_ = false;
            }
            AiOutputs res = RunSync(rgb.data(), w, h);
            if (res.hasValidDet) { detMsAccum_ += res.lastDetMs; detCalls_.fetch_add(1); }
            if (res.hasValidSeg) { segMsAccum_ += res.lastSegMs; segCalls_.fetch_add(1); }
            std::lock_guard<std::mutex> olk(outMtx_);
            latest_ = std::move(res);
        }
    }

    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> detSess_;
    int detW_ = 480, detH_ = 320;
    std::unique_ptr<Ort::Session> segSess_;
    std::string detInName_, detOutName_, segInName_, segOutName_;
    float confThresh_ = 0.28f;

    std::thread worker_;
    std::mutex inMtx_;
    std::condition_variable inCv_;
    std::vector<uint8_t> pendRgb_;
    int pendW_ = 0, pendH_ = 0;
    bool hasPending_ = false;
    bool stop_ = false;

    mutable std::mutex outMtx_;
    AiOutputs latest_;
    std::atomic<int> detCalls_{0}, segCalls_{0};
    double detMsAccum_ = 0.0, segMsAccum_ = 0.0;
};
#else
class OnnxEngine
{
public:
    bool Init(const std::string&, const std::string&, float = 0.28f)
    {
        std::printf("[ONNX] Built without ONNX Runtime C++ SDK -> using Classic CV fallback.\n");
        return false;
    }
    void Shutdown() {}
    bool IsDetReady() const { return false; }
    bool IsSegReady() const { return false; }
    void SubmitAsync(const uint8_t*, int, int) {}
    AiOutputs RunSync(const uint8_t*, int, int) { return AiOutputs{}; }
    AiOutputs LatestOutputs() const { return AiOutputs{}; }
    double AvgDetMs() const { return 0.0; }
    double AvgSegMs() const { return 0.0; }
};
#endif

} // namespace mola_ai
