#pragma once
// Real-time C++17 underwater computer vision (pipeline tracker + defect detector),
// FLS sonar ridge tracker, 3D NED projection, multi-frame track merger, and debug PNG / JSON / CSV exporter.

#include <LinearMath/btTransform.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

#ifndef STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#endif
#include <stb_image_write.h>

namespace mola_cv
{

struct PipeTrackResult
{
    bool valid = false;
    double confidence = 0.0;
    double centerNorm = 0.0;      // [-1, +1] horizontal offset from image center (+ = pipe is to the right)
    double angleRad = 0.0;        // pipe tilt in image (+ = pipe leans right going upward -> need yaw right)
    int imgW = 0, imgH = 0;
    // Per-row pipe span in downsampled (dw x dh) coordinates
    int dw = 0, dh = 0;
    std::vector<int> rowLeft;
    std::vector<int> rowRight;
    std::vector<uint8_t> rowValid;
    double fitX0 = 0.0;           // x_center(y) = fitX0 + fitSlope * (y - dh*0.7)
    double fitSlope = 0.0;
};

struct FlsTrackResult
{
    bool valid = false;
    double confidence = 0.0;
    double bearingRad = 0.0;      // + = target to starboard (right)
    double rangeM = 0.0;
    double minObsM = 99.0;        // closest strong FLS return in [0.25 .. 1.8] m for VFH obstacle avoidance
};

struct RawDetection
{
    std::string type;             // "crack", "corrosion", "wear"
    double conf = 0.0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // in full camera coordinates
    double wx = 0, wy = 0, wz = 0;        // projected 3D NED position
};

struct MergedDefect
{
    int id = 0;
    std::string type;
    double wx = 0, wy = 0, wz = 0;
    double bestConf = 0.0;
    int hits = 0;
    double firstTime = 0.0;
    double lastTime = 0.0;
    bool savedSnap = false;
    std::string snapFile;
};

// ---------------------------------------------------------------- Simple RGB drawing helpers for debug PNGs
inline void DrawRect(std::vector<uint8_t>& img, int w, int h, int x0, int y0, int x1, int y1,
                     uint8_t r, uint8_t g, uint8_t b, int thick = 3)
{
    x0 = std::clamp(x0, 0, w - 1); x1 = std::clamp(x1, 0, w - 1);
    y0 = std::clamp(y0, 0, h - 1); y1 = std::clamp(y1, 0, h - 1);
    auto put = [&](int x, int y) {
        if (x < 0 || x >= w || y < 0 || y >= h) return;
        size_t idx = (size_t(y) * w + x) * 3;
        img[idx] = r; img[idx + 1] = g; img[idx + 2] = b;
    };
    for (int t = 0; t < thick; ++t)
    {
        for (int x = x0; x <= x1; ++x) { put(x, y0 + t); put(x, y1 - t); }
        for (int y = y0; y <= y1; ++y) { put(x0 + t, y); put(x1 - t, y); }
    }
}

inline void DrawLine(std::vector<uint8_t>& img, int w, int h, int x0, int y0, int x1, int y1,
                     uint8_t r, uint8_t g, uint8_t b, int thick = 2)
{
    int steps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
    if (steps <= 0) return;
    for (int i = 0; i <= steps; ++i)
    {
        int x = x0 + (x1 - x0) * i / steps;
        int y = y0 + (y1 - y0) * i / steps;
        for (int dy = -thick / 2; dy <= thick / 2; ++dy)
            for (int dx = -thick / 2; dx <= thick / 2; ++dx)
            {
                int px = x + dx, py = y + dy;
                if (px >= 0 && px < w && py >= 0 && py < h)
                {
                    size_t idx = (size_t(py) * w + px) * 3;
                    img[idx] = r; img[idx + 1] = g; img[idx + 2] = b;
                }
            }
    }
}

inline void DrawFillBox(std::vector<uint8_t>& img, int w, int h, int x0, int y0, int bw, int bh,
                        uint8_t r, uint8_t g, uint8_t b)
{
    for (int y = std::max(0, y0); y < std::min(h, y0 + bh); ++y)
        for (int x = std::max(0, x0); x < std::min(w, x0 + bw); ++x)
        {
            size_t idx = (size_t(y) * w + x) * 3;
            img[idx] = r; img[idx + 1] = g; img[idx + 2] = b;
        }
}

// Tiny 3x5 uppercase/digit bitmap font for crisp debug labels on saved camera images
inline void DrawText(std::vector<uint8_t>& img, int w, int h, int x, int y, const std::string& text,
                     uint8_t r, uint8_t g, uint8_t b, int scale = 2)
{
    auto glyph = [](char c) -> uint16_t {
        switch (c) {
            case 'A': return 0b010101111101101; case 'B': return 0b110101110101110;
            case 'C': return 0b011100100100011; case 'D': return 0b110101101101110;
            case 'E': return 0b111100110100111; case 'F': return 0b111100110100100;
            case 'G': return 0b011100101101011; case 'H': return 0b101101111101101;
            case 'I': return 0b111010010010111; case 'K': return 0b101101110101101;
            case 'L': return 0b100100100100111; case 'M': return 0b101111111101101;
            case 'N': return 0b101111111111101; case 'O': return 0b010101101101010;
            case 'P': return 0b110101110100100; case 'R': return 0b110101110101101;
            case 'S': return 0b011100010001110; case 'T': return 0b111010010010010;
            case 'U': return 0b101101101101111; case 'V': return 0b101101101101010;
            case 'W': return 0b101101111111101; case 'X': return 0b101101010101101;
            case 'Y': return 0b101101010010010; case 'Z': return 0b111001010100111;
            case '0': return 0b111101101101111; case '1': return 0b010110010010111;
            case '2': return 0b111001111100111; case '3': return 0b111001111001111;
            case '4': return 0b101101111001001; case '5': return 0b111100111001111;
            case '6': return 0b111100111101111; case '7': return 0b111001001010010;
            case '8': return 0b111101111101111; case '9': return 0b111101111001111;
            case '.': return 0b000000000000010; case '-': return 0b000000111000000;
            case ':': return 0b000010000010000; case '%': return 0b101001010100101;
            default:  return 0;
        }
    };
    int cx = x;
    for (char ch : text)
    {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        uint16_t bits = glyph(ch);
        for (int row = 0; row < 5; ++row)
            for (int col = 0; col < 3; ++col)
                if ((bits >> (14 - (row * 3 + col))) & 1)
                    DrawFillBox(img, w, h, cx + col * scale, y + row * scale, scale, scale, r, g, b);
        cx += 4 * scale;
    }
}

// ---------------------------------------------------------------- Vision Pipeline Tracker + Defect Detector
class InspectionVision
{
public:
    // Analyze a live RGB camera frame (w x h, top-down 3 bytes/px) for:
    //  1) Pipeline centerline/edges (for autonomous visual servoing)
    //  2) Surface defects (crack, corrosion, wear) strictly inside the detected pipe band
    // Returns PipeTrackResult and fills rawDets (with 3D NED positions via calibrated pinhole + camera pose).
    PipeTrackResult ProcessCameraFrame(
        const uint8_t* rgb, int w, int h,
        const btTransform& camWorldFrame, double hfovDeg,
        double pipeZApprox, double robotZ, double dvlAlt,
        std::vector<RawDetection>& rawDets)
    {
        rawDets.clear();
        PipeTrackResult res;
        res.imgW = w; res.imgH = h;
        if (!rgb || w < 64 || h < 64) return res;

        // Downsample 4x -> 300x200 for fast real-time vision (<2ms)
        const int ds = 4;
        const int dw = w / ds, dh = h / ds;
        res.dw = dw; res.dh = dh;
        res.rowLeft.assign(dh, 0);
        res.rowRight.assign(dh, 0);
        res.rowValid.assign(dh, 0);

        std::vector<float> R(dw * dh), G(dw * dh), B(dw * dh), L(dw * dh), pipeScore(dw * dh);
        for (int y = 0; y < dh; ++y)
        {
            for (int x = 0; x < dw; ++x)
            {
                int sr = 0, sg = 0, sb = 0;
                for (int ky = 0; ky < ds; ++ky)
                {
                    const uint8_t* p = rgb + (size_t(y * ds + ky) * w + x * ds) * 3;
                    for (int kx = 0; kx < ds; ++kx)
                    {
                        sr += p[kx * 3 + 0];
                        sg += p[kx * 3 + 1];
                        sb += p[kx * 3 + 2];
                    }
                }
                const float inv = 1.0f / float(ds * ds);
                float r = sr * inv, g = sg * inv, b = sb * inv;
                int idx = y * dw + x;
                R[idx] = r; G[idx] = g; B[idx] = b;
                float lum = 0.299f * r + 0.587f * g + 0.114f * b;
                L[idx] = lum;
                // Coated pipeline under spotlights reflects higher luminance & warmer yellow-green-red than turbid background
                pipeScore[idx] = lum + 0.55f * (r + g - 1.25f * b);
            }
        }

        // Compute horizontal Sobel gradient of pipeScore & row-wise pipe candidate detection
        const int yStart = int(dh * 0.34);
        const int yEnd = int(dh * 0.96);

        struct RowCand { int y; float cx; float halfW; float score; };
        std::vector<RowCand> cands;
        cands.reserve(yEnd - yStart);

        for (int y = yStart; y < yEnd; ++y)
        {
            // Expected pipe apparent width grows linearly toward bottom of frame (perspective)
            float frac = float(y - yStart) / float(std::max(1, yEnd - yStart));
            int minW = std::max(8, int(dw * (0.045f + 0.075f * frac)));
            int maxW = std::max(minW + 8, int(dw * (0.14f + 0.26f * frac)));

            // Row baseline median-ish (mean of outer quartiles)
            float rowBg = 0.0f;
            int bgCnt = 0;
            for (int x = 4; x < dw - 4; x += 2) { rowBg += pipeScore[y * dw + x]; ++bgCnt; }
            rowBg /= std::max(1, bgCnt);

            // Integral array of (pipeScore - rowBg) along this row -> O(1) window mean!
            std::vector<float> pref(dw + 1, 0.0f);
            for (int x = 0; x < dw; ++x)
                pref[x + 1] = pref[x] + (pipeScore[y * dw + x] - rowBg);

            // Horizontal edge strength
            std::vector<float> gx(dw, 0.0f);
            for (int x = 2; x < dw - 2; ++x)
                gx[x] = (pipeScore[y * dw + x + 1] + pipeScore[y * dw + x + 2])
                      - (pipeScore[y * dw + x - 1] + pipeScore[y * dw + x - 2]);

            // Find best bright coated band [xL, xR] bounded by +Gx on left and -Gx on right
            float bestVal = 14.0f;
            int bestL = -1, bestR = -1;
            const int xMargin = int(dw * 0.06f);
            for (int xL = xMargin; xL < dw - xMargin - minW; xL += 2)
            {
                if (gx[xL] < 4.0f) continue;
                int rMax = std::min(dw - xMargin, xL + maxW);
                for (int xR = xL + minW; xR < rMax; xR += 2)
                {
                    if (gx[xR] > -4.0f) continue;
                    float interior = (pref[xR] - pref[xL]) / float(xR - xL);
                    if (interior < 6.0f) continue;
                    float edge = std::min(gx[xL], -gx[xR]);
                    float val = interior * 1.4f + edge * 0.45f;
                    if (val > bestVal)
                    {
                        bestVal = val;
                        bestL = xL;
                        bestR = xR;
                    }
                }
            }
            if (bestL >= 0)
                cands.push_back({y, 0.5f * (bestL + bestR), 0.5f * (bestR - bestL), bestVal});
        }

        // RANSAC line fit: cx(y) = x0 + slope * (y - yRef)
        const float yRef = dh * 0.72f;
        int bestInliers = 0;
        double bestScoreSum = 0.0;
        double bestX0 = dw * 0.5, bestSlope = 0.0;
        if (cands.size() >= 10)
        {
            int n = int(cands.size());
            int step = std::max(1, n / 28);
            for (int i = 0; i < n; i += step)
            {
                for (int j = i + std::max(3, n / 8); j < n; j += step)
                {
                    float dy = float(cands[j].y - cands[i].y);
                    if (dy < 12.0f) continue;
                    double sl = double(cands[j].cx - cands[i].cx) / dy;
                    if (std::fabs(sl) > 0.78) continue;  // reject perpendicular mattress/structure edges!
                    double x0 = cands[i].cx + sl * (yRef - cands[i].y);
                    int inl = 0;
                    double ssum = 0.0;
                    for (const auto& c : cands)
                    {
                        double pred = x0 + sl * (c.y - yRef);
                        if (std::fabs(c.cx - pred) < std::max(5.0f, c.halfW * 0.35f))
                        {
                            ++inl;
                            ssum += c.score;
                        }
                    }
                    if (inl > bestInliers || (inl == bestInliers && ssum > bestScoreSum))
                    {
                        bestInliers = inl;
                        bestScoreSum = ssum;
                        bestX0 = x0;
                        bestSlope = sl;
                    }
                }
            }
        }

        // Refine line with weighted least squares on inliers + estimate half-width profile
        if (bestInliers >= 10)
        {
            double sw = 0, sy = 0, sx = 0, syy = 0, sxy = 0;
            double swW = 0, syW = 0, shW = 0, syyW = 0, syhW = 0;
            for (const auto& c : cands)
            {
                double pred = bestX0 + bestSlope * (c.y - yRef);
                if (std::fabs(c.cx - pred) < std::max(6.0f, c.halfW * 0.40f))
                {
                    double dy = c.y - yRef;
                    double wt = std::min(80.0, double(c.score));
                    sw += wt; sy += wt * dy; sx += wt * c.cx; syy += wt * dy * dy; sxy += wt * dy * c.cx;
                    swW += 1.0; syW += dy; shW += c.halfW; syyW += dy * dy; syhW += dy * c.halfW;
                }
            }
            double det = sw * syy - sy * sy;
            if (std::fabs(det) > 1e-6)
            {
                bestX0 = (syy * sx - sy * sxy) / det;
                bestSlope = (sw * sxy - sy * sx) / det;
            }
            double hw0 = 20.0, hwSlope = 0.15;
            double detW = swW * syyW - syW * syW;
            if (std::fabs(detW) > 1e-6)
            {
                hw0 = (syyW * shW - syW * syhW) / detW;
                hwSlope = (swW * syhW - syW * shW) / detW;
            }

            res.valid = true;
            res.confidence = std::clamp(double(bestInliers) / double(std::max(1, (yEnd - yStart) * 55 / 100)), 0.0, 1.0);
            res.fitX0 = bestX0;
            res.fitSlope = bestSlope;
            res.centerNorm = std::clamp((bestX0 - dw * 0.5) / (dw * 0.5), -1.0, 1.0);
            // Going upward (dy < 0): x changes by -bestSlope per pixel upward -> angle = atan(-bestSlope)
            res.angleRad = std::atan(-bestSlope);

            for (int y = yStart; y < yEnd; ++y)
            {
                double dy = y - yRef;
                double cx = bestX0 + bestSlope * dy;
                double hw = std::clamp(hw0 + hwSlope * dy, 6.0, dw * 0.35);
                int xl = std::clamp(int(std::round(cx - hw)), 0, dw - 1);
                int xr = std::clamp(int(std::round(cx + hw)), 0, dw - 1);
                if (xr - xl >= 10)
                {
                    res.rowLeft[y] = xl;
                    res.rowRight[y] = xr;
                    res.rowValid[y] = 1;
                }
            }
        }

        // ---------------- Stage 2: Defect Detection strictly inside the illuminated pipe band ----------------
        if (!res.valid || res.confidence < 0.40 || std::fabs(res.angleRad) > 0.45) return res;

        const int dY0 = int(dh * 0.42);
        const int dY1 = int(dh * 0.94);

        // Compute global clean-pipe color ratios (R/G, B/G, B/R) and smooth linear illumination profile L(y)
        // across ALL pipe interior rows so even a large defect occupying 80% of one row cannot corrupt its own baseline!
        std::vector<float> allRG, allBG, allBR;
        std::vector<std::pair<float, float>> rowLumSamples;
        allRG.reserve(4000); allBG.reserve(4000); allBR.reserve(4000);
        for (int y = dY0; y < dY1; ++y)
        {
            if (!res.rowValid[y]) continue;
            int xl = res.rowLeft[y], xr = res.rowRight[y];
            int margin = std::max(3, (xr - xl) / 7);
            int a = xl + margin, b = xr - margin;
            if (b - a < 6) continue;
            std::vector<float> rowL;
            rowL.reserve(b - a + 1);
            for (int x = a; x <= b; ++x)
            {
                int idx = y * dw + x;
                if (L[idx] > 18.0f && G[idx] > 14.0f)
                {
                    allRG.push_back(R[idx] / G[idx]);
                    allBG.push_back(B[idx] / G[idx]);
                    allBR.push_back(B[idx] / std::max(8.0f, R[idx]));
                }
                rowL.push_back(L[idx]);
            }
            if (!rowL.empty())
            {
                std::nth_element(rowL.begin(), rowL.begin() + rowL.size() / 2, rowL.end());
                if (rowL[rowL.size() / 2] > 18.0f)
                    rowLumSamples.push_back({float(y), rowL[rowL.size() / 2]});
            }
        }
        if (allRG.size() < 80 || rowLumSamples.size() < 12) return res;

        auto medVal = [](std::vector<float>& v) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        const float cleanRG = medVal(allRG);
        const float cleanBG = medVal(allBG);
        const float cleanBR = medVal(allBR);

        // Robust linear fit of expected clean pipe luminance vs row y (using middle 60% samples)
        double sy = 0, sl = 0, syy = 0, syl = 0, sn = 0;
        for (const auto& p : rowLumSamples)
        {
            sy += p.first; sl += p.second; syy += p.first * p.first; syl += p.first * p.second; sn += 1.0;
        }
        double detL = sn * syy - sy * sy;
        double lumA = (sl / sn), lumB = 0.0;
        if (std::fabs(detL) > 1e-6)
        {
            lumA = (syy * sl - sy * syl) / detL;
            lumB = (sn * syl - sy * sl) / detL;
        }

        // Also compute min-luminance per 4x4 block from full-res RGB so thin dark cracks are NEVER blurred out!
        std::vector<float> minL4(dw * dh, 255.0f);
        std::vector<float> maxL4(dw * dh, 0.0f);
        for (int y = dY0; y < dY1; ++y)
        {
            if (!res.rowValid[y]) continue;
            int xl = res.rowLeft[y], xr = res.rowRight[y];
            for (int x = xl; x <= xr; ++x)
            {
                float lo = 255.0f, hi = 0.0f;
                for (int ky = 0; ky < ds; ++ky)
                {
                    const uint8_t* p = rgb + (size_t(y * ds + ky) * w + x * ds) * 3;
                    for (int kx = 0; kx < ds; ++kx)
                    {
                        float lv = 0.299f * p[kx * 3 + 0] + 0.587f * p[kx * 3 + 1] + 0.114f * p[kx * 3 + 2];
                        if (lv < lo) lo = lv;
                        if (lv > hi) hi = lv;
                    }
                }
                minL4[y * dw + x] = lo;
                maxL4[y * dw + x] = hi;
            }
        }

        // Pre-scan rows to mask out circumferential hardware (flanges, anodes, concrete mattresses) + 5-row vertical guard
        std::vector<uint8_t> rowHardware(dh, 0);
        for (int y = dY0; y < dY1; ++y)
        {
            if (!res.rowValid[y]) continue;
            int xl = res.rowLeft[y], xr = res.rowRight[y];
            int margin = std::max(4, (xr - xl) / 6);
            float expL = std::max(18.0f, float(lumA + lumB * y));
            int darkAcross = 0, brightAcross = 0, coolAcross = 0, spanCnt = std::max(1, (xr - margin) - (xl + margin) + 1);
            for (int x = xl + margin; x <= xr - margin; ++x)
            {
                int idx = y * dw + x;
                float lv = L[idx], rg = R[idx] / std::max(6.0f, G[idx]);
                if (lv < 0.68f * expL) ++darkAcross;
                if (lv > 1.28f * expL) ++brightAcross;
                if (rg < cleanRG * 0.86f) ++coolAcross;  // grey concrete mattress / dark steel flange
            }
            if (darkAcross > int(spanCnt * 0.62) || brightAcross > int(spanCnt * 0.72) || coolAcross > int(spanCnt * 0.65))
            {
                for (int ky = std::max(dY0, y - 5); ky <= std::min(dY1 - 1, y + 5); ++ky)
                    rowHardware[ky] = 1;
            }
        }

        // Classify per-pixel anomaly masks inside eroded pipe band: 1=corrosion, 2=crack, 3=wear
        std::vector<uint8_t> clsMask(dw * dh, 0);
        std::vector<float> clsScore(dw * dh, 0.0f);
        for (int y = dY0; y < dY1; ++y)
        {
            if (!res.rowValid[y] || rowHardware[y]) continue;
            int xl = res.rowLeft[y], xr = res.rowRight[y];
            int margin = std::max(4, (xr - xl) / 6);
            float expL = std::max(18.0f, float(lumA + lumB * y));
            if (expL < 22.0f) continue;

            for (int x = xl + margin; x <= xr - margin; ++x)
            {
                int idx = y * dw + x;
                float r = R[idx], g = std::max(6.0f, G[idx]), b = B[idx], lv = L[idx];
                float rg = r / g;
                float br = b / std::max(6.0f, r);
                float bg = b / g;

                // 1) CORROSION (rust): strong reddish-brown shift vs clean pipe
                if (rg > cleanRG * 1.24f && (rg - cleanRG) > 0.16f && bg < cleanBG * 1.06f && lv > 14.0f)
                {
                    clsMask[idx] = 1;
                    clsScore[idx] = std::clamp((rg - cleanRG * 1.18f) * 2.4f, 0.35f, 1.0f);
                }
                // 2) CRACK: sharp localized dark fissure (high micro-contrast minL4 vs expL & neighbors)
                else if (minL4[idx] < expL * 0.62f && (expL - minL4[idx]) > 13.0f
                         && (maxL4[idx] - minL4[idx] > 11.0f || lv < expL * 0.65f)
                         && rg < cleanRG * 1.16f)
                {
                    clsMask[idx] = 2;
                    clsScore[idx] = std::clamp((expL * 0.70f - minL4[idx]) / std::max(14.0f, expL * 0.48f), 0.38f, 1.0f);
                }
                // 3) METAL WEAR / GOUGE: bright cool bare-steel exposed patch
                else if (lv > expL * 1.26f && (lv - expL) > 13.0f
                         && br > cleanBR * 1.06f && rg < cleanRG * 1.06f)
                {
                    clsMask[idx] = 3;
                    clsScore[idx] = std::clamp((lv / expL - 1.20f) * 2.4f + (br / cleanBR - 1.03f) * 1.8f, 0.38f, 1.0f);
                }
            }
        }

        // Connected components per defect class + 3D NED projection
        std::vector<uint8_t> vis(dw * dh, 0);
        const double fx = (w * 0.5) / std::tan(hfovDeg * M_PI / 360.0);
        const double fy = fx;
        const double cxImg = w * 0.5, cyImg = h * 0.5;
        const btVector3 camPos = camWorldFrame.getOrigin();
        const btMatrix3x3 camRot = camWorldFrame.getBasis();

        // Target horizontal plane Z for ray intersection (pipe top surface)
        double targetZ = (pipeZApprox > 0.5) ? pipeZApprox : (robotZ + std::clamp(dvlAlt, 0.5, 2.5));

        static const char* kNames[4] = {"", "corrosion", "crack", "wear"};
        for (int y = dY0; y < dY1; ++y)
        {
            for (int x = 0; x < dw; ++x)
            {
                int startIdx = y * dw + x;
                uint8_t c = clsMask[startIdx];
                if (c == 0 || vis[startIdx]) continue;

                std::queue<int> q;
                q.push(startIdx);
                vis[startIdx] = 1;
                int minX = x, maxX = x, minY = y, maxY = y;
                int count = 0;
                double sumX = 0, sumY = 0, sumS = 0;

                while (!q.empty())
                {
                    int cur = q.front(); q.pop();
                    int cy_ = cur / dw, cx_ = cur % dw;
                    ++count;
                    sumX += cx_; sumY += cy_; sumS += clsScore[cur];
                    minX = std::min(minX, cx_); maxX = std::max(maxX, cx_);
                    minY = std::min(minY, cy_); maxY = std::max(maxY, cy_);
                    for (int ny = std::max(dY0, cy_ - 1); ny <= std::min(dY1 - 1, cy_ + 1); ++ny)
                        for (int nx = std::max(0, cx_ - 1); nx <= std::min(dw - 1, cx_ + 1); ++nx)
                        {
                            int nidx = ny * dw + nx;
                            if (!vis[nidx] && clsMask[nidx] == c)
                            {
                                vis[nidx] = 1;
                                q.push(nidx);
                            }
                        }
                }

                // Filter noise speckles & giant false regions (e.g., flanges/mattresses crossing entire width)
                int bw = maxX - minX + 1, bh = maxY - minY + 1;
                int minPx = (c == 2) ? 5 : 10;
                if (count < minPx || count > 1800) continue;
                int rowPipeW = std::max(12, res.rowRight[(minY + maxY) / 2] - res.rowLeft[(minY + maxY) / 2]);
                // Reject full-width horizontal ring bands (flange/mattress edges) for crack class
                if (c == 2 && bw > int(rowPipeW * 0.68) && bw > bh * 3) continue;

                double uFull = (sumX / count + 0.5) * ds;
                double vFull = (sumY / count + 0.5) * ds;

                // Project pixel ray through calibrated pinhole camera onto pipe surface plane Z = targetZ
                btVector3 rayCam((uFull - cxImg) / fx, (vFull - cyImg) / fy, 1.0);
                rayCam.normalize();
                btVector3 rayW = camRot * rayCam;
                if (rayW.getZ() <= 0.08) continue;  // ray pointing above horizon -> cannot hit pipe below
                double distRay = (targetZ - camPos.getZ()) / rayW.getZ();
                if (distRay < 0.6 || distRay > 4.2) continue;  // restrict to high-accuracy close range!

                btVector3 hit = camPos + rayW * distRay;
                double conf = std::clamp((sumS / count) * std::min(1.0, count / 45.0), 0.25, 0.99);
                if (conf < 0.35) continue;

                RawDetection det;
                det.type = kNames[c];
                det.conf = conf;
                det.x0 = std::max(0, minX * ds - 6);
                det.y0 = std::max(0, minY * ds - 6);
                det.x1 = std::min(w - 1, (maxX + 1) * ds + 6);
                det.y1 = std::min(h - 1, (maxY + 1) * ds + 6);
                det.wx = hit.getX(); det.wy = hit.getY(); det.wz = hit.getZ();
                rawDets.push_back(det);
            }
        }
        return res;
    }

    // Analyze live FLS sonar buffer (beams x bins, uint8_t) to estimate pipe bearing when camera loses sight.
    FlsTrackResult ProcessFlsFrame(const uint8_t* data, int beams, int bins, double hfovDeg, double rMin, double rMax)
    {
        FlsTrackResult out;
        if (!data || beams < 16 || bins < 32) return out;
        // Look at mid-range 1.5 m .. 8.0 m where pipeline reflection stands out ahead
        int b0 = std::clamp(int((1.5 - rMin) / std::max(0.1, rMax - rMin) * bins), 2, bins - 2);
        int b1 = std::clamp(int((8.0 - rMin) / std::max(0.1, rMax - rMin) * bins), b0 + 4, bins - 1);

        // Integrate energy along each beam column (central +/-45 deg sector)
        int col0 = int(beams * 0.15), col1 = int(beams * 0.85);
        std::vector<double> colEnergy(beams, 0.0);
        double meanE = 0.0;
        for (int c = col0; c < col1; ++c)
        {
            double s = 0.0;
            for (int r = b0; r < b1; ++r)
            {
                uint8_t v = data[r * beams + c];
                if (v > 35) s += double(v);
            }
            colEnergy[c] = s / double(b1 - b0);
            meanE += colEnergy[c];
        }
        meanE /= std::max(1, col1 - col0);

        double bestE = 0.0;
        int bestCol = beams / 2;
        for (int c = col0 + 4; c < col1 - 4; ++c)
        {
            double smoothed = 0.0;
            for (int k = -4; k <= 4; ++k) smoothed += colEnergy[c + k];
            smoothed /= 9.0;
            if (smoothed > bestE) { bestE = smoothed; bestCol = c; }
        }
        if (bestE > std::max(12.0, meanE * 1.45))
        {
            out.valid = true;
            out.confidence = std::clamp((bestE / std::max(1.0, meanE) - 1.2) * 0.45, 0.0, 1.0);
            double frac = (double(bestCol) / double(beams - 1)) - 0.5;
            out.bearingRad = frac * (hfovDeg * M_PI / 180.0);
            out.rangeM = 4.0;
        }
        // Scan close-range bins [0.25..1.8] m for VFH obstacle / fish school avoidance impulse
        int ob0 = std::clamp(int((0.25 - rMin) / std::max(0.1, rMax - rMin) * bins), 0, bins - 2);
        int ob1 = std::clamp(int((1.80 - rMin) / std::max(0.1, rMax - rMin) * bins), ob0 + 1, bins - 1);
        for (int r = ob0; r <= ob1; ++r)
        {
            int hits = 0;
            double sumBear = 0.0;
            for (int c = col0; c < col1; ++c)
            {
                if (data[r * beams + c] > 145)
                {
                    ++hits;
                    sumBear += ((double(c) / double(beams - 1)) - 0.5) * (hfovDeg * M_PI / 180.0);
                }
            }
            if (hits >= 3)
            {
                out.minObsM = rMin + (double(r) / double(bins)) * std::max(0.1, rMax - rMin);
                if (!out.valid) out.bearingRad = sumBear / hits;
                break;
            }
        }
        return out;
    }

    // Merge new raw detections into persistent 3D defect map and optionally save annotated debug PNGs
    void UpdateDefectMap(const std::vector<RawDetection>& rawDets, double simTime,
                         const uint8_t* rgb, int w, int h, const PipeTrackResult& track,
                         const std::string& reportDir)
    {
        for (const auto& d : rawDets)
        {
            int bestIdx = -1;
            double bestDist = 0.90;  // merge radius 0.90 m
            for (size_t i = 0; i < merged_.size(); ++i)
            {
                double dist = std::hypot(merged_[i].wx - d.wx, merged_[i].wy - d.wy);
                if (merged_[i].type == d.type && dist < bestDist)
                {
                    bestDist = dist;
                    bestIdx = int(i);
                }
                else if (dist < 0.48 && dist < bestDist)
                {
                    bestDist = dist;
                    bestIdx = int(i);
                }
            }
            if (bestIdx >= 0)
            {
                auto& m = merged_[bestIdx];
                double wt = double(m.hits);
                m.wx = (m.wx * wt + d.wx) / (wt + 1.0);
                m.wy = (m.wy * wt + d.wy) / (wt + 1.0);
                m.wz = (m.wz * wt + d.wz) / (wt + 1.0);
                m.hits += 1;
                m.lastTime = simTime;
                if (d.conf > m.bestConf)
                {
                    m.bestConf = d.conf;
                    m.type = d.type;
                }
                if (!m.savedSnap && m.hits >= 2 && !reportDir.empty() && rgb)
                {
                    m.savedSnap = true;
                    char fn[128];
                    std::snprintf(fn, sizeof fn, "debug_DET%02d_%s.png", m.id, m.type.c_str());
                    m.snapFile = fn;
                    SaveAnnotatedFrame(reportDir + "/" + fn, rgb, w, h, track, rawDets);
                }
            }
            else
            {
                MergedDefect m;
                m.id = int(merged_.size()) + 1;
                m.type = d.type;
                m.wx = d.wx; m.wy = d.wy; m.wz = d.wz;
                m.bestConf = d.conf;
                m.hits = 1;
                m.firstTime = m.lastTime = simTime;
                merged_.push_back(m);
            }
        }
    }

    static bool SaveRawPng(const std::string& path, const uint8_t* rgb, int w, int h, bool flipY = false)
    {
        if (!rgb || w <= 0 || h <= 0) return false;
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        if (!flipY)
            return stbi_write_png(path.c_str(), w, h, 3, rgb, w * 3) != 0;
        std::vector<uint8_t> flipped(size_t(w) * h * 3);
        for (int y = 0; y < h; ++y)
            std::copy_n(rgb + size_t(h - 1 - y) * w * 3, size_t(w) * 3, flipped.data() + size_t(y) * w * 3);
        return stbi_write_png(path.c_str(), w, h, 3, flipped.data(), w * 3) != 0;
    }

    static bool SaveGrayPng(const std::string& path, const uint8_t* gray, int w, int h, bool flipY = false)
    {
        if (!gray || w <= 0 || h <= 0) return false;
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        if (!flipY)
            return stbi_write_png(path.c_str(), w, h, 1, gray, w) != 0;
        std::vector<uint8_t> flipped(size_t(w) * h);
        for (int y = 0; y < h; ++y)
            std::copy_n(gray + size_t(h - 1 - y) * w, size_t(w), flipped.data() + size_t(y) * w);
        return stbi_write_png(path.c_str(), w, h, 1, flipped.data(), w) != 0;
    }

    static bool SaveAnnotatedFrame(const std::string& path, const uint8_t* rgb, int w, int h,
                                   const PipeTrackResult& track, const std::vector<RawDetection>& dets)
    {
        if (!rgb || w <= 0 || h <= 0) return false;
        std::vector<uint8_t> img(rgb, rgb + size_t(w) * h * 3);
        const double sx = (track.dw > 0) ? (double(w) / double(track.dw)) : 4.0;
        const double sy = (track.dh > 0) ? (double(h) / double(track.dh)) : 4.0;
        if (track.valid && !track.rowValid.empty() && int(track.rowLeft.size()) >= track.dh && int(track.rowRight.size()) >= track.dh)
        {
            int prevY = -1, prevL = 0, prevR = 0, prevC = 0;
            for (int y = 0; y < track.dh && y < int(track.rowValid.size()); y += 3)
            {
                if (!track.rowValid[y]) continue;
                int fy = int(std::round(y * sy)), fl = int(std::round(track.rowLeft[y] * sx)),
                    fr = int(std::round(track.rowRight[y] * sx)), fc = (fl + fr) / 2;
                if (prevY >= 0)
                {
                    DrawLine(img, w, h, prevL, prevY, fl, fy, 40, 235, 90, 2);
                    DrawLine(img, w, h, prevR, prevY, fr, fy, 40, 235, 90, 2);
                    DrawLine(img, w, h, prevC, prevY, fc, fy, 255, 230, 40, 2);
                }
                prevY = fy; prevL = fl; prevR = fr; prevC = fc;
            }
        }
        if (track.valid)
        {
            char hdr[96];
            std::snprintf(hdr, sizeof hdr, "PIPE LOCK %.0f%%  OFF %.2f  ANG %.0f",
                          track.confidence * 100.0, track.centerNorm, track.angleRad * 180.0 / M_PI);
            DrawFillBox(img, w, h, 10, 10, 420, 26, 15, 25, 35);
            DrawText(img, w, h, 18, 17, hdr, 80, 255, 130, 2);
        }
        for (const auto& d : dets)
        {
            uint8_t r = 255, g = 180, b = 40;
            if (d.type == "crack")            { r = 255; g = 55;  b = 55;  }
            else if (d.type == "corrosion")   { r = 255; g = 145; b = 30;  }
            else if (d.type == "wear" || d.type == "mechanical") { r = 60; g = 225; b = 255; }
            else if (d.type == "coating")     { r = 255; g = 215; b = 50;  }
            else if (d.type == "joint_anode") { r = 180; g = 120; b = 255; }
            else if (d.type == "leak")        { r = 255; g = 60;  b = 210; }
            else if (d.type == "biofouling")  { r = 80;  g = 245; b = 120; }
            else if (d.type == "combined")    { r = 255; g = 90;  b = 140; }
            DrawRect(img, w, h, d.x0, d.y0, d.x1, d.y1, r, g, b, 3);
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "%s %.0f%%", d.type.c_str(), d.conf * 100.0);
            int ty = std::max(4, d.y0 - 20);
            DrawFillBox(img, w, h, d.x0, ty, int(std::string(lbl).size()) * 8 + 8, 18, 15, 15, 15);
            DrawText(img, w, h, d.x0 + 4, ty + 4, lbl, r, g, b, 2);
        }
        return SaveRawPng(path, img.data(), w, h, false);
    }

    int ConfirmedCount() const
    {
        int n = 0;
        for (const auto& m : merged_) if (m.hits >= 2) ++n;
        return n;
    }

    const std::vector<MergedDefect>& Defects() const { return merged_; }

    void ExportReports(const std::string& reportDir, double simTime, double pipeProgressM, double totalPipeM) const
    {
        if (reportDir.empty()) return;
        std::filesystem::create_directories(reportDir);

        std::ofstream csv(reportDir + "/inspection_report.csv");
        csv << "id,type,x_ned,y_ned,z_ned,confidence,hits,first_t,last_t,snapshot\n";
        for (const auto& m : merged_)
        {
            if (m.hits < 2) continue;
            csv << "DET" << m.id << "," << m.type << ","
                << m.wx << "," << m.wy << "," << m.wz << ","
                << m.bestConf << "," << m.hits << ","
                << m.firstTime << "," << m.lastTime << "," << m.snapFile << "\n";
        }

        std::ofstream js(reportDir + "/inspection_report.json");
        js << "{\n"
           << "  \"duration_s\": " << simTime << ",\n"
           << "  \"pipe_inspected_m\": " << pipeProgressM << ",\n"
           << "  \"pipe_total_m\": " << totalPipeM << ",\n"
           << "  \"detections\": [\n";
        bool first = true;
        for (const auto& m : merged_)
        {
            if (m.hits < 2) continue;
            if (!first) js << ",\n";
            first = false;
            js << "    {\"id\": \"DET" << m.id << "\", \"type\": \"" << m.type
               << "\", \"position_ned\": [" << m.wx << ", " << m.wy << ", " << m.wz
               << "], \"confidence\": " << m.bestConf << ", \"hits\": " << m.hits
               << ", \"first_t\": " << m.firstTime << ", \"last_t\": " << m.lastTime
               << ", \"snapshot\": \"" << m.snapFile << "\"}";
        }
        js << "\n  ]\n}\n";
    }

private:
    std::vector<MergedDefect> merged_;
};

} // namespace mola_cv
