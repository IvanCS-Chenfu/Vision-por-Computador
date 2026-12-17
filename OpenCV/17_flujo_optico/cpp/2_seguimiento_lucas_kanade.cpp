#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 640;
constexpr int kHeight = 360;
constexpr int kFrameCount = 36;
constexpr int kTargetPoints = 110;
constexpr int kRedetectBelow = 82;
const cv::Rect kOcclusion(220, 55, 205, 250);
const std::vector<int> kSnapshots{6, 14, 23, 31};

struct Track {
    int id;
    cv::Point2f point;
    std::vector<cv::Point> trail;
    bool active = true;
};

struct Event {
    int frame;
    int trackId;
    std::string name;
    std::string fbError;
};

cv::Mat texturedScene() {
    cv::Mat image(kHeight, kWidth, CV_8UC1, cv::Scalar(224));
    for (int row = 0; row < 7; ++row) {
        for (int col = 0; col < 11; ++col) {
            const int x = 30 + col * 57;
            const int y = 28 + row * 48;
            const int code = (row * 11 + col * 7) % 9;
            cv::rectangle(image, {x, y}, {x + 42, y + 34}, cv::Scalar(25 + code * 24), 2);
            cv::circle(image, {x + 13, y + 12}, 4 + code % 4,
                       cv::Scalar(code % 2 ? 245 : 15), -1);
            cv::line(image, {x + 4, y + 29}, {x + 36, y + 5},
                     cv::Scalar(code % 2 ? 10 : 250), 2);
            cv::rectangle(image, {x + 28, y + 20}, {x + 37, y + 28},
                          cv::Scalar(code % 2 ? 240 : 20), -1);
        }
    }
    return image;
}

int stepDx(int frameIndex) {
    if (frameIndex < 10) return 2;
    if (frameIndex < 18) return 10;
    return 3;
}

std::string phase(int frameIndex) {
    if (frameIndex <= 10) return "suave";
    if (frameIndex <= 18) return "rapido";
    if (frameIndex >= 20 && frameIndex <= 25) return "occlusion";
    return "recuperacion";
}

cv::Mat makeFrame(const cv::Mat& base, int index, int totalDx) {
    cv::Mat frame;
    cv::warpAffine(base, frame, cv::Matx23f(1, 0, static_cast<float>(totalDx), 0, 1, 0),
                   base.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    if (index >= 20 && index <= 25) {
        cv::rectangle(frame, kOcclusion, cv::Scalar(128), -1);
        cv::rectangle(frame, kOcclusion, cv::Scalar(35), 2);
        cv::putText(frame, "OCULTADOR", {kOcclusion.x + 22, kOcclusion.y + 130},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(45), 2, cv::LINE_AA);
    }
    return frame;
}

cv::Mat detectionMask(int frameIndex, const std::vector<cv::Point2f>& existing) {
    cv::Mat mask(kHeight, kWidth, CV_8UC1, cv::Scalar(255));
    if (frameIndex >= 20 && frameIndex <= 25) {
        cv::rectangle(mask, {kOcclusion.x - 12, kOcclusion.y - 12,
                             kOcclusion.width + 24, kOcclusion.height + 24}, cv::Scalar(0), -1);
    }
    for (const auto& point : existing)
        cv::circle(mask, point, 14, cv::Scalar(0), -1);
    return mask;
}

std::vector<Track> seedTracks(const cv::Mat& gray, int frame, int firstId,
                              const std::vector<cv::Point2f>& existing, int limit) {
    std::vector<Track> result;
    if (limit <= 0) return result;
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(gray, corners, limit, .012, 13,
                            detectionMask(frame, existing), 7, false, .04);
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto p = corners[i];
        result.push_back({firstId + static_cast<int>(i), p,
                          {{cvRound(p.x), cvRound(p.y)}}, true});
    }
    return result;
}

cv::Scalar colorFor(int id) {
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar((id * 37) % 180, 210, 255));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const auto c = bgr.at<cv::Vec3b>(0, 0);
    return {static_cast<double>(c[0]), static_cast<double>(c[1]), static_cast<double>(c[2])};
}

void writeResults(const fs::path& output, const std::vector<std::vector<std::string>>& rows,
                  const std::vector<Event>& events) {
    std::ofstream summary(output / "2_resumen_tracks.csv");
    summary.imbue(std::locale::classic());
    summary << "frame,fase,desplazamiento_generado_px,detectados,activos,perdidos_acumulados,error_forward_backward_medio_px\n";
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i) summary << ',';
            summary << row[i];
        }
        summary << '\n';
    }
    std::ofstream details(output / "2_eventos_tracks.csv");
    details << "frame,track_id,evento,error_fb_px\n";
    for (const auto& event : events)
        details << event.frame << ',' << event.trackId << ',' << event.name << ',' << event.fbError << '\n';
}

cv::Mat drawCountPlot(const std::vector<int>& alive, const std::vector<int>& detected,
                      const std::vector<int>& lost) {
    constexpr int width = 960, height = 440;
    const int left = 65, top = 55, right = width - 25, bottom = height - 58;
    const int maximum = *std::max_element(lost.begin(), lost.end());
    const int yMax = ((std::max(kTargetPoints, maximum) + 19) / 20) * 20;
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(250, 250, 250));
    cv::putText(image, "Tracks a lo largo de la secuencia", {left, 30},
                cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
    for (int tick = 0; tick <= yMax; tick += 20) {
        const int y = bottom - (bottom - top) * tick / yMax;
        cv::line(image, {left, y}, {right, y}, cv::Scalar(220, 220, 220), 1);
        cv::putText(image, std::to_string(tick), {20, y + 5}, cv::FONT_HERSHEY_SIMPLEX,
                    .42, cv::Scalar(60, 60, 60), 1, cv::LINE_AA);
    }
    cv::line(image, {left, top}, {left, bottom}, cv::Scalar(30, 30, 30), 1);
    cv::line(image, {left, bottom}, {right, bottom}, cv::Scalar(30, 30, 30), 1);
    for (int frameIndex : {0, 10, 20, 30}) {
        const int x = left + (right - left) * frameIndex / (kFrameCount - 1);
        cv::line(image, {x, bottom}, {x, bottom + 5}, cv::Scalar(30, 30, 30), 1);
        cv::putText(image, std::to_string(frameIndex), {x - 6, bottom + 22},
                    cv::FONT_HERSHEY_SIMPLEX, .38, cv::Scalar(60, 60, 60), 1, cv::LINE_AA);
    }
    auto draw = [&](const std::vector<int>& values, const cv::Scalar& color) {
        std::vector<cv::Point> points;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const int x = left + (right - left) * static_cast<int>(i) / (kFrameCount - 1);
            const int y = bottom - (bottom - top) * std::min(values[i], yMax) / yMax;
            points.emplace_back(x, y);
        }
        cv::polylines(image, points, false, color, 2, cv::LINE_AA);
    };
    draw(alive, cv::Scalar(210, 80, 20));
    draw(detected, cv::Scalar(40, 145, 30));
    draw(lost, cv::Scalar(30, 30, 220));
    cv::putText(image, "activos", {left + 10, height - 16}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(210, 80, 20), 2);
    cv::putText(image, "nuevos detectados", {left + 150, height - 16}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(40, 145, 30), 2);
    cv::putText(image, "perdidos acumulados", {left + 390, height - 16}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(30, 30, 220), 2);
    return image;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? argv[1] : fs::current_path();
        fs::create_directories(output);
        cv::setNumThreads(1);
        const cv::Mat base = texturedScene();
        std::vector<Track> tracks;
        std::vector<Event> events;
        std::vector<std::vector<std::string>> rows;
        std::vector<int> aliveCounts, detectedCounts, lostCounts;
        std::vector<cv::Mat> snapshots;
        int nextId = 0, totalDx = 0, totalLost = 0;
        cv::Mat previousGray;

        for (int frameIndex = 0; frameIndex < kFrameCount; ++frameIndex) {
            if (frameIndex > 0) totalDx += stepDx(frameIndex - 1);
            const cv::Mat gray = makeFrame(base, frameIndex, totalDx);
            int detectedNow = 0;
            std::vector<float> fbValues;

            if (frameIndex == 0) {
                auto added = seedTracks(gray, frameIndex, nextId, {}, kTargetPoints);
                detectedNow = static_cast<int>(added.size());
                for (const auto& track : added) events.push_back({frameIndex, track.id, "detectado", ""});
                nextId += detectedNow;
                tracks.insert(tracks.end(), added.begin(), added.end());
            } else {
                std::vector<int> indices;
                std::vector<cv::Point2f> oldPoints;
                for (std::size_t i = 0; i < tracks.size(); ++i) {
                    if (tracks[i].active) {
                        indices.push_back(static_cast<int>(i));
                        oldPoints.push_back(tracks[i].point);
                    }
                }
                if (!oldPoints.empty()) {
                    std::vector<cv::Point2f> newPoints, backward;
                    std::vector<unsigned char> statusForward, statusBackward;
                    std::vector<float> errForward, errBackward;
                    const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01);
                    cv::calcOpticalFlowPyrLK(previousGray, gray, oldPoints, newPoints,
                                             statusForward, errForward, {21, 21}, 3, criteria);
                    std::vector<cv::Point2f> candidates;
                    std::vector<int> candidateIndices;
                    for (std::size_t j = 0; j < statusForward.size(); ++j) {
                        if (statusForward[j]) {
                            candidates.push_back(newPoints[j]);
                            candidateIndices.push_back(static_cast<int>(j));
                        }
                    }
                    if (!candidates.empty())
                        cv::calcOpticalFlowPyrLK(gray, previousGray, candidates, backward,
                                                 statusBackward, errBackward, {21, 21}, 3, criteria);
                    std::vector<float> fbError(oldPoints.size(), std::numeric_limits<float>::infinity());
                    std::vector<unsigned char> backwardValid(oldPoints.size(), 0);
                    for (std::size_t k = 0; k < candidateIndices.size(); ++k) {
                        const int j = candidateIndices[k];
                        backwardValid[j] = statusBackward[k];
                        if (statusBackward[k])
                            fbError[j] = static_cast<float>(cv::norm(oldPoints[j] - backward[k]));
                    }
                    for (std::size_t j = 0; j < oldPoints.size(); ++j) {
                        const int index = indices[j];
                        const cv::Point2f point = newPoints[j];
                        const bool inside = point.x >= 8 && point.x < kWidth - 8 &&
                                            point.y >= 8 && point.y < kHeight - 8;
                        if (statusForward[j] && backwardValid[j] && fbError[j] <= 1.5F && inside) {
                            tracks[index].point = point;
                            tracks[index].trail.emplace_back(cvRound(point.x), cvRound(point.y));
                            fbValues.push_back(fbError[j]);
                            std::ostringstream error;
                            error << std::fixed << std::setprecision(4) << fbError[j];
                            events.push_back({frameIndex, tracks[index].id, "seguido", error.str()});
                        } else {
                            tracks[index].active = false;
                            ++totalLost;
                            std::string reason;
                            if (!statusForward[j]) reason = "estado_lk_invalido";
                            else if (!backwardValid[j]) reason = "sin_flujo_inverso";
                            else if (fbError[j] > 1.5F) reason = "inconsistencia_forward_backward";
                            else reason = "fuera_de_imagen";
                            std::ostringstream error;
                            if (std::isfinite(fbError[j])) error << std::fixed << std::setprecision(4) << fbError[j];
                            events.push_back({frameIndex, tracks[index].id, reason, error.str()});
                        }
                    }
                }

                std::vector<cv::Point2f> activePoints;
                for (const auto& track : tracks) if (track.active) activePoints.push_back(track.point);
                if (static_cast<int>(activePoints.size()) < kRedetectBelow) {
                    auto added = seedTracks(gray, frameIndex, nextId, activePoints,
                                            kTargetPoints - static_cast<int>(activePoints.size()));
                    detectedNow = static_cast<int>(added.size());
                    for (const auto& track : added) events.push_back({frameIndex, track.id, "detectado", ""});
                    nextId += detectedNow;
                    tracks.insert(tracks.end(), added.begin(), added.end());
                }
            }

            int activeCount = 0;
            for (const auto& track : tracks) activeCount += track.active ? 1 : 0;
            aliveCounts.push_back(activeCount);
            detectedCounts.push_back(detectedNow);
            lostCounts.push_back(totalLost);
            double meanFb = 0;
            for (float value : fbValues) meanFb += value;
            if (!fbValues.empty()) meanFb /= static_cast<double>(fbValues.size());
            std::ostringstream error;
            if (!fbValues.empty()) error << std::fixed << std::setprecision(4) << meanFb;
            rows.push_back({std::to_string(frameIndex), phase(frameIndex),
                            std::to_string(frameIndex == 0 ? 0 : stepDx(frameIndex - 1)),
                            std::to_string(detectedNow), std::to_string(activeCount),
                            std::to_string(totalLost), error.str()});

            if (std::find(kSnapshots.begin(), kSnapshots.end(), frameIndex) != kSnapshots.end()) {
                cv::Mat canvas;
                cv::cvtColor(gray, canvas, cv::COLOR_GRAY2BGR);
                for (const auto& track : tracks) {
                    if (track.id % 3 != 0) continue;
                    const cv::Scalar color = colorFor(track.id);
                    for (std::size_t i = 1; i < track.trail.size(); ++i)
                        cv::line(canvas, track.trail[i - 1], track.trail[i], color, 1, cv::LINE_AA);
                    if (track.active)
                        cv::circle(canvas, track.point, 4, color, -1, cv::LINE_AA);
                }
                cv::rectangle(canvas, {0, 0, kWidth, 32}, cv::Scalar(245, 245, 245), -1);
                const std::string label = "frame " + std::to_string(frameIndex) + ": " + phase(frameIndex) +
                                          " | activos=" + std::to_string(activeCount);
                cv::putText(canvas, label, {12, 22}, cv::FONT_HERSHEY_SIMPLEX, .55,
                            cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
                snapshots.push_back(canvas);
            }
            previousGray = gray;
        }

        writeResults(output, rows, events);
        cv::Mat top, bottom, montage;
        cv::hconcat(snapshots[0], snapshots[1], top);
        cv::hconcat(snapshots[2], snapshots[3], bottom);
        cv::vconcat(top, bottom, montage);
        if (!cv::imwrite((output / "2_trayectorias_lucas_kanade.png").string(), montage))
            throw std::runtime_error("No se pudo guardar la figura de trayectorias");
        cv::imwrite((output / "2_estado_tracks.png").string(), drawCountPlot(aliveCounts, detectedCounts, lostCounts));
        std::cout << "Frames: " << rows.size() << " | puntos activos al final: " << rows.back()[4]
                  << " | perdidos acumulados: " << rows.back()[5] << '\n'
                  << "Resultados guardados en " << output << '\n';
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
