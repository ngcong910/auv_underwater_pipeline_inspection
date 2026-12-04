#pragma once
// Paired S1-S4 Dataset Collector & Stonefish SegmentationCamera Semantic Ground-Truth Extractor.
// Maps Stonefish SegmentationCamera raw 16-bit (objectId + 1) buffers to clean semantic masks
// (0=background, 1=pipe, 2=crack, 3=corrosion), colorized QA visualizations, YOLO bbox labels,
// and JSON metadata with particle occlusion statistics.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mola_ds
{

struct CapturePose
{
    std::string poseId;
    std::string split;       // train | val | test | test_hard
    std::string targetId;
    std::string targetType;  // crack | corrosion | clean
    std::string viewTag;
    double x = 0, y = 0, z = 0;
    double roll = 0, pitch = 0, yaw = 0;
};

struct MaskBBox
{
    int clsId = 0;       // 2=crack, 3=corrosion
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int pixels = 0;
};

struct SegStats
{
    int totalPixels = 0;
    int bgPixels = 0;
    int pipePixels = 0;
    int crackPixels = 0;
    int corrPixels = 0;
    int hwPixels = 0;
    int particlePixels = 0;
    std::vector<MaskBBox> bboxes;
};

inline bool LoadCapturePoses(const std::string& csvPath, std::vector<CapturePose>& out)
{
    out.clear();
    if (csvPath.empty() || !std::filesystem::exists(csvPath)) return false;
    std::ifstream f(csvPath);
    std::string line;
    if (!std::getline(f, line)) return false; // header
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        CapturePose p;
        if (!std::getline(ss, p.poseId, ',')) continue;
        if (!std::getline(ss, p.split, ',')) continue;
        if (!std::getline(ss, p.targetId, ',')) continue;
        if (!std::getline(ss, p.targetType, ',')) continue;
        if (!std::getline(ss, p.viewTag, ',')) continue;
        if (!std::getline(ss, tok, ',')) continue; p.x = std::atof(tok.c_str());
        if (!std::getline(ss, tok, ',')) continue; p.y = std::atof(tok.c_str());
        if (!std::getline(ss, tok, ',')) continue; p.z = std::atof(tok.c_str());
        if (!std::getline(ss, tok, ',')) continue; p.roll = std::atof(tok.c_str());
        if (!std::getline(ss, tok, ',')) continue; p.pitch = std::atof(tok.c_str());
        if (!std::getline(ss, tok, ',')) continue; p.yaw = std::atof(tok.c_str());
        out.push_back(p);
    }
    return !out.empty();
}

inline uint8_t ClassifyEntityName(const std::string& name)
{
    auto has = [&](const char* sub) { return name.find(sub) != std::string::npos; };
    if (has("Defect_") || has("defect_") || has("NetDef_"))
    {
        if (has("crack")) return 2;
        if (has("corrosion") || has("rust") || has("pitting") || has("mic")) return 3;
        if (has("wear") || has("scratch") || has("dent") || has("oval") || has("buckle") || has("gouge")) return 4;
        if (has("coating") || has("peel") || has("blister") || has("spall")) return 7;
        if (has("joint") || has("bolt") || has("flange_gap") || has("gasket") || has("clamp") || has("saddle") || has("anode_dep")) return 5;
        if (has("leak") || has("plume") || has("oil") || has("bubble")) return 8;
        if (has("bio") || has("barnacle") || has("kelp") || has("net") || has("mud") || has("rope")) return 9;
        if (has("combined") || has("combo")) return 10;
    }
    if (name.rfind("PipeSeg_", 0) == 0 || has("PipeSeg") || name.rfind("NetPipe_", 0) == 0 || has("NetPipe_") ||
        has("NetJunction_") || has("GalleryPipe_"))
        return 1;
    if (name.rfind("Flange_", 0) == 0 || name.rfind("Anode_", 0) == 0 ||
        name.rfind("Mattress_", 0) == 0 || name.rfind("NetFlange_", 0) == 0 ||
        name.rfind("NetAnode_", 0) == 0 || name.rfind("NetWeld_", 0) == 0 ||
        name.rfind("NetSaddle_", 0) == 0 || name.rfind("NetClamp_", 0) == 0 ||
        name.rfind("NetMattress_", 0) == 0 || name.rfind("NetValve_", 0) == 0 ||
        has("PLET") || has("ValveSkid") || has("Jumper") || has("Manifold"))
        return 5;
    if (name.rfind("Fish", 0) == 0 || name.rfind("NetFish_", 0) == 0 || has("Manta") || has("Shark") || has("Jelly") || has("Bubble"))
        return 6;
    return 0;
}

inline const char* ClassName(uint8_t cls)
{
    switch (cls)
    {
        case 1: return "pipe";
        case 2: return "crack";
        case 3: return "corrosion";
        case 4: return "wear";
        case 5: return "hardware";
        case 6: return "marine_life";
        default: return "background";
    }
}

// Convert raw Stonefish SegmentationCamera uint16 buffer into:
//  - mask4: uint8 semantic training mask (0=background, 1=pipe, 2=crack, 3=corrosion)
//           with sparse ocean particle IDs (65534) cleanly inpainted from local neighborhood
//  - vizRgb: RGB8 visual mask for rapid QA inspection
//  - stats: exact pixel counts + tight connected-component bounding boxes for crack(2) & corrosion(3)
inline SegStats DecodeSegmentationMask(
    const uint16_t* rawSeg, int w, int h,
    const std::unordered_map<uint16_t, uint8_t>& idToClass,
    std::vector<uint8_t>& mask4,
    std::vector<uint8_t>& vizRgb)
{
    SegStats st;
    st.totalPixels = w * h;
    std::vector<uint8_t> rawCls(size_t(w) * h, 0);
    constexpr uint16_t kParticleId = 65534; // UINT16_MAX - 1 in OpenGLSegmentationCamera.cpp

    for (int i = 0; i < w * h; ++i)
    {
        uint16_t sid = rawSeg[i];
        if (sid == kParticleId)
        {
            rawCls[i] = 255;
            st.particlePixels++;
            continue;
        }
        auto it = idToClass.find(sid);
        uint8_t c = (it != idToClass.end()) ? it->second : 0;
        rawCls[i] = c;
    }

    // Inpaint sparse marine-snow particle specks (255) from 5x5 neighborhood so GT masks have zero pinholes
    std::vector<uint8_t> cleanCls = rawCls;
    for (int y = 0; y < h; ++y)
    {
        for (int x = 0; x < w; ++x)
        {
            if (rawCls[y * w + x] != 255) continue;
            int counts[7]{};
            for (int dy = -2; dy <= 2; ++dy)
            {
                int yy = std::clamp(y + dy, 0, h - 1);
                for (int dx = -2; dx <= 2; ++dx)
                {
                    int xx = std::clamp(x + dx, 0, w - 1);
                    uint8_t v = rawCls[yy * w + xx];
                    if (v < 7) counts[v]++;
                }
            }
            int bestC = 0, bestN = -1;
            for (int c = 0; c < 7; ++c)
                if (counts[c] > bestN) { bestN = counts[c]; bestC = c; }
            cleanCls[y * w + x] = uint8_t(bestC);
        }
    }

    mask4.resize(size_t(w) * h);
    vizRgb.resize(size_t(w) * h * 3);

    for (int i = 0; i < w * h; ++i)
    {
        uint8_t c = cleanCls[i];
        uint8_t m4 = (c == 1 || c == 2 || c == 3) ? c : 0;
        mask4[i] = m4;

        if (c == 1) st.pipePixels++;
        else if (c == 2) st.crackPixels++;
        else if (c == 3) st.corrPixels++;
        else if (c == 5) st.hwPixels++;
        else st.bgPixels++;

        // Distinct vivid palette for visual verification
        uint8_t r = 12, g = 18, b = 28;
        if (c == 1)      { r = 38;  g = 140; b = 215; } // Pipe: steel blue
        else if (c == 2) { r = 255; g = 36;  b = 44;  } // Crack: vivid crimson red
        else if (c == 3) { r = 255; g = 152; b = 20;  } // Corrosion: vivid orange
        else if (c == 4) { r = 32;  g = 230; b = 230; } // Wear: cyan
        else if (c == 5) { r = 92;  g = 104; b = 114; } // Hardware (flange/anode/mattress): grey
        else if (c == 6) { r = 64;  g = 200; b = 96;  } // Marine life: green
        vizRgb[i * 3 + 0] = r;
        vizRgb[i * 3 + 1] = g;
        vizRgb[i * 3 + 2] = b;
    }

    // Extract connected-component tight bounding boxes for crack (2) and corrosion (3)
    std::vector<uint8_t> vis(size_t(w) * h, 0);
    std::queue<int> q;
    for (int y = 0; y < h; ++y)
    {
        for (int x = 0; x < w; ++x)
        {
            int idx = y * w + x;
            uint8_t c = mask4[idx];
            if ((c != 2 && c != 3) || vis[idx]) continue;
            vis[idx] = 1;
            q.push(idx);
            MaskBBox bb;
            bb.clsId = c;
            bb.x0 = bb.x1 = x;
            bb.y0 = bb.y1 = y;
            bb.pixels = 0;
            while (!q.empty())
            {
                int cur = q.front();
                q.pop();
                int cx = cur % w, cy = cur / w;
                bb.pixels++;
                bb.x0 = std::min(bb.x0, cx); bb.x1 = std::max(bb.x1, cx);
                bb.y0 = std::min(bb.y0, cy); bb.y1 = std::max(bb.y1, cy);
                const int dxs[4] = {-1, 1, 0, 0};
                const int dys[4] = {0, 0, -1, 1};
                for (int k = 0; k < 4; ++k)
                {
                    int nx = cx + dxs[k], ny = cy + dys[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int ni = ny * w + nx;
                    if (!vis[ni] && mask4[ni] == c)
                    {
                        vis[ni] = 1;
                        q.push(ni);
                    }
                }
            }
            if (bb.pixels >= 25) st.bboxes.push_back(bb);
        }
    }
    return st;
}

inline void WriteYoloLabels(const std::string& path, const SegStats& st, int w, int h)
{
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream f(path);
    for (const auto& b : st.bboxes)
    {
        int yoloCls = (b.clsId == 2) ? 0 : 1; // 0 = crack, 1 = corrosion
        double cx = 0.5 * (b.x0 + b.x1) / double(w);
        double cy = 0.5 * (b.y0 + b.y1) / double(h);
        double bw = double(b.x1 - b.x0 + 1) / double(w);
        double bh = double(b.y1 - b.y0 + 1) / double(h);
        f << yoloCls << " " << cx << " " << cy << " " << bw << " " << bh << "\n";
    }
}

inline void WriteObjectIdMapJson(
    const std::string& path,
    const std::unordered_map<uint16_t, std::string>& idToName,
    const std::unordered_map<uint16_t, uint8_t>& idToClass)
{
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream f(path);
    f << "{\n  \"semantic_classes\": {\"0\": \"background\", \"1\": \"pipe\", \"2\": \"crack\", \"3\": \"corrosion\", \"4\": \"wear\", \"5\": \"hardware\", \"6\": \"marine_life\"},\n";
    f << "  \"stonefish_particle_id\": 65534,\n  \"objects\": [\n";
    std::vector<uint16_t> keys;
    keys.reserve(idToName.size());
    for (const auto& kv : idToName) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < keys.size(); ++i)
    {
        uint16_t k = keys[i];
        uint8_t c = idToClass.count(k) ? idToClass.at(k) : 0;
        f << "    {\"seg_id\": " << k << ", \"entity\": \"" << idToName.at(k)
          << "\", \"class_id\": " << int(c) << ", \"class_name\": \"" << ClassName(c) << "\"}"
          << (i + 1 < keys.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

} // namespace mola_ds
