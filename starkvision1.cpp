#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <deque>
#include <string>
#include <chrono>
#include <algorithm>
#include <random>

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ─── Config ───────────────────────────────────────────────────────────────────
const int    PROC_W        = 320;     // processing width (detection runs small = fast)
const int    MAX_TRACKS    = 6;
const int    MIN_BLOB      = 140;     // min blob area in processing pixels
const int    TRAIL_LEN     = 28;
const int    MAX_MISSES    = 10;      // frames a target may coast before it is dropped
const int    CONFIRM_HITS  = 3;       // detections needed to confirm a target
const double BG_RATE       = 0.06;    // background adaptation speed
const double ENERGY_RATE   = 0.45;    // temporal smoothing of the motion map
const int    PARTICLE_MAX  = 700;
const int    HIST_LEN      = 160;
const int    FONT          = cv::FONT_HERSHEY_SIMPLEX;

// ─── Small helpers ────────────────────────────────────────────────────────────
static mt19937 g_rng(1234);
double frand() { return (double)g_rng() / (double)g_rng.max(); }
double clampd(double v, double lo, double hi) { return max(lo, min(hi, v)); }
float  lenf(cv::Point2f p) { return sqrtf(p.x * p.x + p.y * p.y); }
cv::Point2f lerp2(cv::Point2f a, cv::Point2f b, float t) { return a + (b - a) * t; }

// Manual HSV -> BGR (h: 0..180, s,v: 0..255). No cvtColor needed.
cv::Scalar hsv(double h, double s, double v) {
    h = fmod(h, 180.0); if (h < 0) h += 180.0;
    double H = h * 2.0 / 60.0, S = clampd(s, 0, 255) / 255.0, V = clampd(v, 0, 255);
    int i = (int)floor(H) % 6;
    double f = H - floor(H);
    double p = V * (1 - S), q = V * (1 - S * f), t = V * (1 - S * (1 - f));
    double r, g, b;
    switch (i) {
        case 0: r = V; g = t; b = p; break;
        case 1: r = q; g = V; b = p; break;
        case 2: r = p; g = V; b = t; break;
        case 3: r = p; g = q; b = V; break;
        case 4: r = t; g = p; b = V; break;
        default: r = V; g = p; b = q; break;
    }
    return cv::Scalar(b, g, r);
}

void putTextO(cv::Mat& img, const string& s, cv::Point p, double sc, cv::Scalar col, int th = 1) {
    cv::putText(img, s, p, FONT, sc, cv::Scalar(0, 0, 0), th + 2, cv::LINE_AA);
    cv::putText(img, s, p, FONT, sc, col, th, cv::LINE_AA);
}

const char* headingName(cv::Point2f v) {
    static const char* names[8] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
    if (lenf(v) < 15.f) return "HOLD";
    int idx = ((int)lround(atan2((double)v.x, (double)-v.y) / (M_PI / 4)) + 8) % 8;
    return names[idx];
}

// ─── Data structures ──────────────────────────────────────────────────────────
struct Detection {
    cv::Point2f c;       // centroid
    cv::Point2f tip;     // top-most motion point (hand / head top)
    cv::Rect2f  box;
    float       area = 0;
};

struct Track {
    int id = 0;
    cv::Point2f pos, vel, tip;
    cv::Rect2f box;
    float area = 0;
    double speed = 0;            // smoothed, processing px/s
    double alpha = 0;            // visual fade
    double phase = 0;
    double rippleCd = 0;
    int hits = 0, misses = 0, age = 0;
    bool confirmed = false, justConfirmed = false;
    deque<cv::Point2f> trail;
};

struct Particle {
    cv::Point2f pos, vel;
    double life = 1, max_life = 1;
    cv::Scalar color;
    int size = 2;
};

struct Ripple {
    cv::Point2f pos;
    double age = 0;
    cv::Scalar color;
};

vector<Track>    tracks;
vector<Particle> particles;
vector<Ripple>   ripples;
int nextTrackId = 1;

// ─── Detection ────────────────────────────────────────────────────────────────
vector<Detection> extractBlobs(const cv::Mat& mask8) {
    cv::Mat labels, stats, cents;
    int n = cv::connectedComponentsWithStats(mask8, labels, stats, cents, 8, CV_32S);
    vector<Detection> dets;
    for (int i = 1; i < n; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < MIN_BLOB) continue;
        int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
        int by = stats.at<int>(i, cv::CC_STAT_TOP);
        int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);

        Detection d;
        d.box  = cv::Rect2f((float)bx, (float)by, (float)bw, (float)bh);
        d.c    = cv::Point2f((float)cents.at<double>(i, 0), (float)cents.at<double>(i, 1));
        d.area = (float)area;

        // top-most point: average x of the first few rows that contain this blob
        float sx = 0; int cnt = 0, rowsUsed = 0, firstY = by;
        for (int y = by; y < by + bh && rowsUsed < 3; y++) {
            const int* row = labels.ptr<int>(y);
            int before = cnt;
            for (int x = bx; x < bx + bw; x++)
                if (row[x] == i) { sx += (float)x; cnt++; }
            if (cnt > before) { if (rowsUsed == 0) firstY = y; rowsUsed++; }
        }
        d.tip = (cnt > 0) ? cv::Point2f(sx / cnt, (float)firstY) : d.c;
        dets.push_back(d);
    }
    sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) { return a.area > b.area; });
    if ((int)dets.size() > MAX_TRACKS) dets.resize(MAX_TRACKS);
    return dets;
}

// ─── Tracking (alpha-beta filter + gated greedy association) ─────────────────
void updateTracks(const vector<Detection>& dets, double dt) {
    const float ALPHA = 0.6f, BETA = 0.3f;
    float fdt = (float)max(dt, 0.005);

    for (auto& t : tracks) {          // predict
        t.pos += t.vel * fdt;
        t.tip += t.vel * fdt;
        t.justConfirmed = false;
    }

    struct Pair { float d; int ti, di; };
    vector<Pair> pairs;
    for (size_t ti = 0; ti < tracks.size(); ti++)
        for (size_t di = 0; di < dets.size(); di++) {
            float d = lenf(tracks[ti].pos - dets[di].c);
            float sz = max(max(tracks[ti].box.width, tracks[ti].box.height),
                           max(dets[di].box.width, dets[di].box.height));
            if (d < 0.6f * sz + 25.f) pairs.push_back({d, (int)ti, (int)di});
        }
    sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.d < b.d; });

    vector<bool> tUsed(tracks.size(), false), dUsed(dets.size(), false);
    for (auto& p : pairs) {
        if (tUsed[p.ti] || dUsed[p.di]) continue;
        tUsed[p.ti] = dUsed[p.di] = true;
        Track& t = tracks[p.ti];
        const Detection& d = dets[p.di];

        cv::Point2f r = d.c - t.pos;
        t.pos += r * ALPHA;
        t.vel += r * (BETA / fdt);
        t.tip = lerp2(t.tip, d.tip, 0.5f);
        t.box.x      += (d.box.x - t.box.x) * 0.35f;
        t.box.y      += (d.box.y - t.box.y) * 0.35f;
        t.box.width  += (d.box.width - t.box.width) * 0.35f;
        t.box.height += (d.box.height - t.box.height) * 0.35f;
        t.area += (d.area - t.area) * 0.3f;
        t.hits++; t.misses = 0; t.age++;
        if (!t.confirmed && t.hits >= CONFIRM_HITS) { t.confirmed = true; t.justConfirmed = true; }
    }
    for (size_t i = 0; i < tracks.size(); i++)
        if (!tUsed[i]) { tracks[i].misses++; tracks[i].age++; tracks[i].vel *= 0.88f; }

    tracks.erase(remove_if(tracks.begin(), tracks.end(), [](const Track& t) {
        return t.misses > MAX_MISSES || (!t.confirmed && t.misses > 2);
    }), tracks.end());

    for (size_t di = 0; di < dets.size(); di++) {   // spawn new tracks
        if (dUsed[di] || (int)tracks.size() >= MAX_TRACKS) continue;
        Track t;
        t.id = nextTrackId++;
        t.pos = dets[di].c; t.tip = dets[di].tip; t.box = dets[di].box;
        t.area = dets[di].area; t.hits = 1; t.age = 1;
        tracks.push_back(t);
    }

    for (auto& t : tracks) {
        t.speed += (lenf(t.vel) - t.speed) * 0.2;
        t.phase += 3.0 * dt;
        t.rippleCd -= dt;
        bool visible = t.confirmed && t.misses <= 3;
        t.alpha = visible ? min(t.alpha + dt * 4.0, 1.0) : max(t.alpha - dt * 3.0, 0.0);
        if (t.confirmed) {
            t.trail.push_back(t.tip);
            if ((int)t.trail.size() > TRAIL_LEN) t.trail.pop_front();
        }
    }
}

// ─── Particles / ripples ──────────────────────────────────────────────────────
void spawnParticles(cv::Point2f p, cv::Point2f inherit, cv::Scalar color, int count) {
    for (int i = 0; i < count && (int)particles.size() < PARTICLE_MAX; i++) {
        double ang = frand() * 2 * M_PI, spd = 40 + frand() * 220;
        Particle q;
        q.pos = p;
        q.vel = cv::Point2f((float)(cos(ang) * spd), (float)(sin(ang) * spd)) + inherit;
        q.max_life = 0.4 + frand() * 0.7;
        q.color = color;
        q.size = 2 + (int)(frand() * 3);
        particles.push_back(q);
    }
}

void updateParticles(double dt) {
    float drag = (float)pow(0.03, dt);
    for (auto& p : particles) {
        p.life -= dt / p.max_life;
        p.pos += p.vel * (float)dt;
        p.vel *= drag;
    }
    particles.erase(remove_if(particles.begin(), particles.end(),
        [](const Particle& p) { return p.life <= 0; }), particles.end());
    for (auto& r : ripples) r.age += dt;
    ripples.erase(remove_if(ripples.begin(), ripples.end(),
        [](const Ripple& r) { return r.age > 0.9; }), ripples.end());
}

// ─── Drawing helpers ──────────────────────────────────────────────────────────
void drawBracketRect(cv::Mat& img, cv::Rect r, int s, cv::Scalar c, int th) {
    s = max(4, min(s, min(r.width, r.height) / 2));
    cv::Point tl = r.tl(), br = r.br(), tr(br.x, tl.y), bl(tl.x, br.y);
    cv::line(img, tl, cv::Point(tl.x + s, tl.y), c, th, cv::LINE_AA);
    cv::line(img, tl, cv::Point(tl.x, tl.y + s), c, th, cv::LINE_AA);
    cv::line(img, tr, cv::Point(tr.x - s, tr.y), c, th, cv::LINE_AA);
    cv::line(img, tr, cv::Point(tr.x, tr.y + s), c, th, cv::LINE_AA);
    cv::line(img, bl, cv::Point(bl.x + s, bl.y), c, th, cv::LINE_AA);
    cv::line(img, bl, cv::Point(bl.x, bl.y - s), c, th, cv::LINE_AA);
    cv::line(img, br, cv::Point(br.x - s, br.y), c, th, cv::LINE_AA);
    cv::line(img, br, cv::Point(br.x, br.y - s), c, th, cv::LINE_AA);
}

void darkPanel(cv::Mat& frame, cv::Rect r, double strength) {
    r &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (r.area() <= 0) return;
    cv::Mat roi = frame(r);
    cv::Mat dark(roi.size(), roi.type(), cv::Scalar(18, 12, 6));
    cv::addWeighted(roi, 1.0 - strength, dark, strength, 0, roi);
}

// Vignette + scanlines baked into one multiply mask (built once)
cv::Mat buildFxMask(cv::Size size) {
    cv::Mat mask(size, CV_8UC3);
    double cx = size.width / 2.0, cy = size.height / 2.0, maxd = sqrt(cx * cx + cy * cy);
    for (int y = 0; y < size.height; y++) {
        uchar* row = mask.ptr<uchar>(y);
        double scan = (y % 4 == 0) ? 0.82 : 1.0;
        for (int x = 0; x < size.width; x++) {
            double d = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) / maxd;
            double vig = 0.88 * (1.0 - 0.60 * pow(d, 2.2));
            uchar v = (uchar)(255.0 * clampd(vig * scan, 0, 1));
            row[x * 3] = row[x * 3 + 1] = row[x * 3 + 2] = v;
        }
    }
    return mask;
}

// ─── Main ─────────────────────────────────────────────────────────────────────
int main() {
    cv::VideoCapture camera(0, cv::CAP_DSHOW);
    if (!camera.isOpened()) camera.open(0);
    if (!camera.isOpened()) { cout << "Error opening camera" << endl; return -1; }
    camera.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    camera.set(cv::CAP_PROP_FPS, 60);

    cv::Mat frame, small, gray8, gray32, bg, diff32, bin32, energy, mask32, mask8;
    cv::Mat fx, glow, glowSmall, heat8, heatSmall, heat, prevFrame;
    cv::Mat openK  = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::Mat closeK = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9));

    double threshold = 14.0;            // motion sensitivity (lower = more sensitive)
    bool showMask = false, showHeat = true, showBloom = true;
    double fps = 0, global_time = 0, hue_shift = 0, motionPct = 0;
    deque<float> motionHist;
    int frame_count = 0;
    auto last_time = chrono::high_resolution_clock::now();

    while (true) {
        auto now = chrono::high_resolution_clock::now();
        double dt = chrono::duration<double>(now - last_time).count();
        last_time = now;
        dt = clampd(dt, 0.001, 0.1);
        fps = (fps == 0) ? 1.0 / dt : 0.95 * fps + 0.05 * (1.0 / dt);
        global_time += dt;
        hue_shift += dt * 20.0;

        if (!camera.read(frame) || frame.empty()) break;
        cv::flip(frame, frame, 1);

        int sw = PROC_W, sh = max(8, cvRound(frame.rows * (double)PROC_W / frame.cols));
        double S = (double)frame.cols / sw;
        auto P = [&](cv::Point2f p) { return cv::Point(cvRound(p.x * S), cvRound(p.y * S)); };

        if (fx.size() != frame.size()) {
            fx = buildFxMask(frame.size());
            glow = cv::Mat::zeros(frame.size(), CV_8UC3);
            bg.release(); prevFrame.release();
        }

        // ─── Motion detection (small image) ─────────────────────────────────
        cv::resize(frame, small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        cv::cvtColor(small, gray8, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray8, gray8, cv::Size(5, 5), 0);
        gray8.convertTo(gray32, CV_32F);

        if (bg.empty() || bg.size() != gray32.size()) {
            gray32.copyTo(bg);
            energy = cv::Mat::zeros(gray32.size(), CV_32F);
        }

        cv::absdiff(gray32, bg, diff32);
        cv::accumulateWeighted(gray32, bg, BG_RATE);            // still things fade into the background
        cv::threshold(diff32, bin32, threshold, 1.0, cv::THRESH_BINARY);
        cv::accumulateWeighted(bin32, energy, ENERGY_RATE);     // temporal smoothing
        cv::threshold(energy, mask32, 0.30, 255, cv::THRESH_BINARY);
        mask32.convertTo(mask8, CV_8U);
        cv::morphologyEx(mask8, mask8, cv::MORPH_OPEN, openK);
        cv::morphologyEx(mask8, mask8, cv::MORPH_CLOSE, closeK, cv::Point(-1, -1), 2);

        motionPct = 100.0 * cv::countNonZero(mask8) / (double)(sw * sh);
        vector<Detection> dets;
        if (motionPct > 50.0) {              // global change (exposure / light) -> resync
            gray32.copyTo(bg);
            energy.setTo(0);
            mask8.setTo(0);
        } else {
            dets = extractBlobs(mask8);
        }
        motionHist.push_back((float)motionPct);
        if ((int)motionHist.size() > HIST_LEN) motionHist.pop_front();

        updateTracks(dets, dt);

        // ─── Effects spawning ───────────────────────────────────────────────
        for (auto& t : tracks) {
            if (!t.confirmed || t.misses > 3) continue;
            cv::Scalar col = hsv(hue_shift + t.id * 37.0, 200, 255);
            double speedFull = t.speed * S;
            if (t.justConfirmed) ripples.push_back({t.pos * (float)S, 0.0, col});
            if (speedFull > 1300 && t.rippleCd <= 0) {
                ripples.push_back({t.tip * (float)S, 0.0, col});
                t.rippleCd = 0.5;
            }
            if (speedFull > 450) {
                int n = (int)min(6.0, speedFull / 300.0);
                spawnParticles(t.tip * (float)S, t.vel * (float)S * 0.12f, col, n);
            }
        }
        updateParticles(dt);

        // ─── Render ─────────────────────────────────────────────────────────
        if (prevFrame.size() == frame.size()) cv::addWeighted(frame, 0.85, prevFrame, 0.15, 0, frame);
        frame.copyTo(prevFrame);
        cv::multiply(frame, fx, frame, 1.0 / 255.0);

        if (showHeat) {                                   // glowing motion heatmap
            energy.convertTo(heat8, CV_8U, 255.0);
            cv::GaussianBlur(heat8, heat8, cv::Size(0, 0), 1.5);
            cv::applyColorMap(heat8, heatSmall, cv::COLORMAP_INFERNO);
            cv::resize(heatSmall, heat, frame.size(), 0, 0, cv::INTER_LINEAR);
            cv::addWeighted(frame, 1.0, heat, 0.55, 0, frame);
        }

        glow.setTo(cv::Scalar(0, 0, 0));

        // network lines between targets
        vector<const Track*> live;
        for (auto& t : tracks) if (t.confirmed && t.alpha > 0.05) live.push_back(&t);
        for (size_t i = 0; i < live.size(); i++)
            for (size_t j = i + 1; j < live.size(); j++) {
                cv::Point a = P(live[i]->pos), b = P(live[j]->pos);
                double al = min(live[i]->alpha, live[j]->alpha);
                cv::Scalar c = hsv(hue_shift + 60, 120, 130 * al);
                cv::line(glow, a, b, c, 1, cv::LINE_AA);
                cv::Point mid((a.x + b.x) / 2, (a.y + b.y) / 2);
                char buf[32];
                snprintf(buf, sizeof(buf), "%.0f", lenf(live[i]->pos - live[j]->pos) * S);
                putTextO(frame, buf, mid, 0.4, hsv(hue_shift + 60, 100, 220 * al));
            }

        // ripples + particles (glow layer)
        for (auto& r : ripples) {
            double k = r.age / 0.9;
            cv::circle(glow, P(r.pos / (float)S), (int)(k * 160), r.color * (1.0 - k), 2, cv::LINE_AA);
        }
        for (auto& p : particles) {
            double a = max(p.life, 0.0);
            cv::Point pt(cvRound(p.pos.x), cvRound(p.pos.y));
            cv::Point tail(cvRound(p.pos.x - p.vel.x * 0.035f), cvRound(p.pos.y - p.vel.y * 0.035f));
            cv::line(glow, tail, pt, p.color * a, 1, cv::LINE_AA);
            cv::circle(glow, pt, max(1, (int)(p.size * a)), p.color * a, -1, cv::LINE_AA);
        }

        // targets
        for (auto& t : tracks) {
            if (!t.confirmed || t.alpha < 0.02) continue;
            double a = t.alpha, h = hue_shift + t.id * 37.0;
            cv::Scalar mainC = hsv(h, 170, 255 * a), dimC = hsv(h, 150, 150 * a);
            cv::Point c = P(t.pos), tip = P(t.tip);

            cv::Rect box(P(cv::Point2f(t.box.x, t.box.y)),
                         P(cv::Point2f(t.box.x + t.box.width, t.box.y + t.box.height)));
            box &= cv::Rect(0, 0, frame.cols, frame.rows);
            if (box.width < 4 || box.height < 4) continue;

            drawBracketRect(frame, box, (int)(min(box.width, box.height) / 4 + 3 * sin(t.phase)), mainC, 2);
            drawBracketRect(glow,  box, 18, dimC, 4);

            // centroid crosshair
            cv::line(frame, cv::Point(c.x - 8, c.y), cv::Point(c.x + 8, c.y), dimC, 1, cv::LINE_AA);
            cv::line(frame, cv::Point(c.x, c.y - 8), cv::Point(c.x, c.y + 8), dimC, 1, cv::LINE_AA);

            // tip marker with pulsing rings
            double r1 = 14 + 6 * sin(t.phase), r2 = 26 + 5 * sin(t.phase + 1.5);
            cv::circle(frame, tip, (int)r1, mainC, 1, cv::LINE_AA);
            cv::circle(glow,  tip, (int)r2, dimC, 2, cv::LINE_AA);
            cv::circle(frame, tip, 3, mainC, -1, cv::LINE_AA);

            // trail
            for (size_t i = 1; i < t.trail.size(); i++) {
                double f = (double)i / t.trail.size() * a;
                cv::Scalar tc = hsv(h + i * 3.0, 200, 255 * f);
                cv::line(glow,  P(t.trail[i - 1]), P(t.trail[i]), tc, (int)(2 + f * 6), cv::LINE_AA);
                cv::line(frame, P(t.trail[i - 1]), P(t.trail[i]), tc, (int)(1 + f * 2), cv::LINE_AA);
            }

            // predicted path + velocity arrow
            double speedFull = t.speed * S;
            if (speedFull > 60) {
                for (int k = 1; k <= 8; k++) {
                    cv::Point2f pp = t.tip + t.vel * (0.06f * k);
                    cv::circle(glow, P(pp), max(1, 4 - k / 2), hsv(h, 120, 200 * a * (1.0 - k / 9.0)), -1, cv::LINE_AA);
                }
                cv::Point end = c + cv::Point(cvRound(t.vel.x * S * 0.12), cvRound(t.vel.y * S * 0.12));
                cv::arrowedLine(frame, c, end, mainC, 2, cv::LINE_AA, 0, 0.3);
            }

            // label
            double conf = clampd(0.35 + min(t.hits, 60) / 90.0 - t.misses * 0.12, 0, 1);
            bool right = box.br().x + 190 < frame.cols;
            cv::Point lp = right ? cv::Point(box.br().x + 14, box.y + 14) : cv::Point(box.x - 180, box.y + 14);
            cv::line(frame, right ? cv::Point(box.br().x, box.y) : box.tl(), lp + cv::Point(-4, -8), dimC, 1, cv::LINE_AA);
            char buf[96];
            snprintf(buf, sizeof(buf), "TGT-%02d", t.id);
            putTextO(frame, buf, lp, 0.55, mainC, 1);
            snprintf(buf, sizeof(buf), "SPD %.0f px/s", speedFull);
            putTextO(frame, buf, lp + cv::Point(0, 18), 0.42, mainC);
            snprintf(buf, sizeof(buf), "HDG %s", headingName(t.vel));
            putTextO(frame, buf, lp + cv::Point(0, 34), 0.42, mainC);
            snprintf(buf, sizeof(buf), "LOCK %.0f%%", conf * 100);
            putTextO(frame, buf, lp + cv::Point(0, 50), 0.42,
                     conf > 0.6 ? cv::Scalar(0, 255, 100) * a : cv::Scalar(0, 180, 255) * a);
        }

        // bloom: glow layer added sharp + blurred
        cv::add(frame, glow, frame);
        if (showBloom) {
            cv::resize(glow, glowSmall, cv::Size(), 0.25, 0.25, cv::INTER_AREA);
            cv::GaussianBlur(glowSmall, glowSmall, cv::Size(0, 0), 3);
            cv::Mat bloom;
            cv::resize(glowSmall, bloom, frame.size(), 0, 0, cv::INTER_LINEAR);
            cv::addWeighted(frame, 1.0, bloom, 1.6, 0, frame);
        }

        // ─── HUD ────────────────────────────────────────────────────────────
        cv::Scalar hudC = hsv(hue_shift, 150, 220);
        int W = frame.cols, H = frame.rows;

        // screen corner brackets
        drawBracketRect(frame, cv::Rect(10, 10, W - 20, H - 20), 40, hsv(hue_shift, 150, 160), 2);

        // left status panel
        cv::Rect panel(20, H - 190, 290, 170);
        darkPanel(frame, panel, 0.65);
        cv::rectangle(frame, panel, hudC, 1);
        int nConf = (int)live.size();
        char buf[128];
        snprintf(buf, sizeof(buf), "FPS    %.1f", fps);
        putTextO(frame, buf, cv::Point(34, H - 165), 0.55, cv::Scalar(0, 255, 180));
        snprintf(buf, sizeof(buf), "TRACKS %d/%d", nConf, MAX_TRACKS);
        putTextO(frame, buf, cv::Point(34, H - 143), 0.55, cv::Scalar(0, 200, 255));
        snprintf(buf, sizeof(buf), "MOTION %.1f%%   SENS %.0f", motionPct, 40.0 - threshold);
        putTextO(frame, buf, cv::Point(34, H - 121), 0.5, cv::Scalar(180, 255, 120));

        // motion energy graph
        cv::Rect graph(34, H - 100, 262, 68);
        cv::rectangle(frame, graph, hsv(hue_shift, 100, 110), 1);
        if (motionHist.size() > 2) {
            float peak = max(10.f, *max_element(motionHist.begin(), motionHist.end()));
            vector<cv::Point> pts;
            for (size_t i = 0; i < motionHist.size(); i++) {
                int x = graph.x + (int)(i * (graph.width - 1) / (double)(HIST_LEN - 1));
                int y = graph.y + graph.height - 2 - (int)((graph.height - 4) * motionHist[i] / peak);
                pts.push_back(cv::Point(x, y));
            }
            cv::polylines(frame, pts, false, cv::Scalar(0, 255, 180), 1, cv::LINE_AA);
        }
        putTextO(frame, "MOTION ENERGY", cv::Point(36, H - 104 + 12), 0.35, cv::Scalar(150, 150, 150));

        // status / title
        bool blink = sin(global_time * 6.0) > 0;
        if (nConf > 0) {
            snprintf(buf, sizeof(buf), "MOTION LOCK  [%d]", nConf);
            putTextO(frame, buf, cv::Point(W / 2 - 110, 40), 0.7, cv::Scalar(0, 255, 120), 2);
        } else if (blink) {
            putTextO(frame, "SCANNING...", cv::Point(W / 2 - 70, 40), 0.7, cv::Scalar(0, 190, 255), 2);
        }
        putTextO(frame, "OS", cv::Point(30, 50), hsv(hue_shift, 100, 255) == cv::Scalar() ? 1.2 : 1.2,
                 hsv(hue_shift, 100, 255), 2);
        snprintf(buf, sizeof(buf), "F:%06d", frame_count++);
        putTextO(frame, buf, cv::Point(W - 140, 40), 0.5, cv::Scalar(140, 140, 140));

        // radar
        int R = 85;
        cv::Point rc(W - R - 35, H - R - 35);
        darkPanel(frame, cv::Rect(rc.x - R, rc.y - R, 2 * R, 2 * R), 0.6);
        for (int k = 1; k <= 3; k++) cv::circle(frame, rc, R * k / 3, hsv(hue_shift, 100, 110), 1, cv::LINE_AA);
        cv::line(frame, cv::Point(rc.x - R, rc.y), cv::Point(rc.x + R, rc.y), hsv(hue_shift, 100, 90), 1);
        cv::line(frame, cv::Point(rc.x, rc.y - R), cv::Point(rc.x, rc.y + R), hsv(hue_shift, 100, 90), 1);
        double sweep = fmod(global_time * 2.0, 2 * M_PI);
        for (int k = 0; k < 14; k++) {
            double ang = sweep - k * 0.05;
            cv::line(frame, rc, cv::Point(rc.x + cvRound(cos(ang) * R), rc.y + cvRound(sin(ang) * R)),
                     cv::Scalar(0, 255, 140) * (1.0 - k / 14.0), 1, cv::LINE_AA);
        }
        for (auto* t : live) {
            cv::Point bp(rc.x + cvRound((t->pos.x / sw - 0.5) * 2 * R * 0.9),
                         rc.y + cvRound((t->pos.y / sh - 0.5) * 2 * R * 0.9));
            cv::Scalar bc = hsv(hue_shift + t->id * 37.0, 180, 255 * t->alpha);
            cv::circle(frame, bp, 4, bc, -1, cv::LINE_AA);
            cv::circle(frame, bp, 8 + (int)(3 * sin(t->phase)), bc, 1, cv::LINE_AA);
        }
        cv::rectangle(frame, cv::Rect(rc.x - R, rc.y - R, 2 * R, 2 * R), hudC, 1);

        cv::imshow("OS", frame);
        if (showMask) cv::imshow("motion mask (debug)", mask8);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 27 || key == 'q') break;
        if (key == 'm') { showMask = !showMask; if (!showMask) cv::destroyWindow("motion mask (debug)"); }
        if (key == 'h') showHeat = !showHeat;
        if (key == 'b') showBloom = !showBloom;
        if (key == 'r') { bg.release(); tracks.clear(); particles.clear(); ripples.clear(); }
        if (key == '+' || key == '=') threshold = max(4.0, threshold - 1.0);
        if (key == '-' || key == '_') threshold = min(40.0, threshold + 1.0);
    }

    camera.release();
    cv::destroyAllWindows();
    return 0;
}