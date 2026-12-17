#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr int kSeed = 6101;
constexpr int kCellWidth = 240;
constexpr int kCellHeight = 190;
constexpr int kSceneWidth = 3 * kCellWidth;
constexpr int kSceneHeight = 2 * kCellHeight + 68;
constexpr double kMinDistance = 8.0;
constexpr int kMaxCorners = 1000;
const std::array<std::string, 6> kCellNames = {
    "plana", "borde_recto", "esquina", "textura", "textura_desenfocada", "ruido"};
const std::array<double, 4> kHarrisLevels = {0.005, 0.01, 0.02, 0.04};
const std::array<double, 4> kShiLevels = {0.005, 0.01, 0.03, 0.08};
const std::array<int, 4> kFastLevels = {5, 10, 20, 40};

struct Setting {
    std::string detector;
    double parameter;
};
struct Row {
    std::string detector;
    double parameter;
    int count;
    int occupied_cells;
    std::array<int, 6> regions{};
};
struct Candidate {
    cv::Point point;
    float response;
};

cv::Mat make_scene() {
    cv::Mat scene(kSceneHeight, kSceneWidth, CV_8U, cv::Scalar(245));
    const std::array<std::string, 6> names = kCellNames;
    for (int i = 0; i < 6; ++i) {
        cv::Mat cell(kCellHeight, kCellWidth, CV_8U, cv::Scalar(110));
        if (i == 1) {
            cell.colRange(kCellWidth / 2, kCellWidth).setTo(185);
            cell.colRange(0, kCellWidth / 2).setTo(65);
        } else if (i == 2) {
            cell.setTo(70);
            cv::rectangle(cell, cv::Point(55, 45), cv::Point(185, 145), cv::Scalar(220), cv::FILLED);
        } else if (i == 3 || i == 4) {
            const int square = 22;
            for (int y = 28; y < 168; y += square)
                for (int x = 36; x < 212; x += square)
                    if (((x - 36) / square + (y - 28) / square) % 2)
                        cv::rectangle(cell, cv::Point(x, y), cv::Point(x + square - 1, y + square - 1),
                                      cv::Scalar(220), cv::FILLED);
            if (i == 4) cv::GaussianBlur(cell, cell, cv::Size(0, 0), 3.0);
        } else if (i == 5) {
            cv::Mat noise(kCellHeight, kCellWidth, CV_32F);
            cv::randn(noise, 110.0, 24.0);
            noise.convertTo(cell, CV_8U);
        }
        const int row = i / 3, col = i % 3;
        const int x = col * kCellWidth, y = row * (kCellHeight + 36) + 32;
        cell.copyTo(scene(cv::Rect(x, y, kCellWidth, kCellHeight)));
        cv::putText(scene, names[i], cv::Point(x + 8, y - 9), cv::FONT_HERSHEY_SIMPLEX,
                    0.48, cv::Scalar(30), 1, cv::LINE_AA);
        cv::rectangle(scene, cv::Rect(x, y, kCellWidth, kCellHeight), cv::Scalar(150), 1);
    }
    return scene;
}

cv::Mat active_mask(cv::Size size) {
    cv::Mat mask(size, CV_8U, cv::Scalar(0));
    for (int i = 0; i < 6; ++i) {
        const int row = i / 3, col = i % 3;
        const int x = col * kCellWidth, y = row * (kCellHeight + 36) + 32;
        cv::rectangle(mask, cv::Rect(x + 3, y + 3, kCellWidth - 6, kCellHeight - 6), cv::Scalar(255), cv::FILLED);
    }
    return mask;
}

std::vector<cv::Point> harris_points(const cv::Mat& response, double quality) {
    cv::Mat positive;
    cv::max(response, 0.0, positive);
    double peak = 0.0;
    cv::minMaxLoc(positive, nullptr, &peak);
    if (peak <= 0.0) return {};
    cv::Mat maxima;
    cv::dilate(positive, maxima, cv::Mat::ones(3, 3, CV_8U));
    std::vector<Candidate> candidates;
    const float cutoff = static_cast<float>(quality * peak);
    for (int y = 0; y < positive.rows; ++y) {
        const float* p = positive.ptr<float>(y);
        const float* m = maxima.ptr<float>(y);
        for (int x = 0; x < positive.cols; ++x)
            if (p[x] >= cutoff && p[x] >= m[x] - 1e-12F)
                candidates.push_back({cv::Point(x, y), p[x]});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.response != b.response) return a.response > b.response;
        if (a.point.y != b.point.y) return a.point.y < b.point.y;
        return a.point.x < b.point.x;
    });
    std::vector<cv::Point> selected;
    const double min_sq = kMinDistance * kMinDistance;
    for (const auto& candidate : candidates) {
        const bool near = std::any_of(selected.begin(), selected.end(), [&](const cv::Point& p) {
            const double dx = candidate.point.x - p.x, dy = candidate.point.y - p.y;
            return dx * dx + dy * dy < min_sq;
        });
        if (!near) selected.push_back(candidate.point);
        if (selected.size() >= kMaxCorners) break;
    }
    return selected;
}

std::vector<cv::Point> detect(const cv::Mat& gray, const cv::Mat& mask,
                              const cv::Mat& harris, const cv::Mat& shi,
                              const std::string& detector, double parameter) {
    if (detector == "Harris") return harris_points(harris, parameter);
    if (detector == "Shi-Tomasi") {
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(gray, corners, kMaxCorners, parameter, kMinDistance,
                                mask, 3, false, 0.04);
        std::vector<cv::Point> result;
        for (const auto& p : corners) result.emplace_back(cvRound(p.x), cvRound(p.y));
        return result;
    }
    auto fast = cv::FastFeatureDetector::create(static_cast<int>(parameter), true,
                                                 cv::FastFeatureDetector::TYPE_9_16);
    std::vector<cv::KeyPoint> keypoints;
    fast->detect(gray, keypoints, mask);
    std::vector<cv::Point> result;
    result.reserve(keypoints.size());
    for (const auto& kp : keypoints) result.emplace_back(cvRound(kp.pt.x), cvRound(kp.pt.y));
    return result;
}

Row measure(const cv::Mat& points_scene, const std::string& detector, double parameter,
            const std::vector<cv::Point>& points) {
    std::array<bool, 16> cells{};
    Row row{detector, parameter, static_cast<int>(points.size()), 0, {}};
    for (const auto& p : points) {
        const int grid_col = std::min(3, p.x * 4 / points_scene.cols);
        const int grid_row = std::min(3, p.y * 4 / points_scene.rows);
        cells[grid_row * 4 + grid_col] = true;
        const int col = std::clamp(p.x / kCellWidth, 0, 2);
        const int region_row = std::clamp(p.y / (kCellHeight + 36), 0, 1);
        ++row.regions[region_row * 3 + col];
    }
    row.occupied_cells = static_cast<int>(std::count(cells.begin(), cells.end(), true));
    return row;
}

void write_csv(const fs::path& path, const std::vector<Row>& rows) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo escribir " + path.string());
    out << "detector,parametro,puntos,celdas_4x4_ocupadas";
    for (const auto& name : kCellNames) out << ",region_" << name;
    out << '\n' << std::fixed << std::setprecision(3);
    for (const auto& row : rows) {
        out << row.detector << ',' << row.parameter << ',' << row.count << ',' << row.occupied_cells;
        for (int count : row.regions) out << ',' << count;
        out << '\n';
    }
}

fs::path default_output_dir() {
    const fs::path source_dir = fs::path(__FILE__).parent_path();
    const fs::path candidate_root = source_dir.parent_path().parent_path();
    const fs::path public_assets = candidate_root / "assets" / "13_esquinas";
    if (fs::exists(public_assets)) return public_assets;
    const fs::path theme_root = candidate_root.parent_path();
    return theme_root / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias";
}
}  // namespace

int run_detectores_puntos(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? fs::path(argv[1]) : default_output_dir();
        fs::create_directories(output);
        cv::setRNGSeed(kSeed);
        cv::Mat scene = make_scene();
        cv::Mat mask = active_mask(scene.size());
        cv::Mat gray_float, harris, shi;
        scene.convertTo(gray_float, CV_32F);
        cv::cornerHarris(gray_float, harris, 3, 3, 0.04);
        cv::cornerMinEigenVal(gray_float, shi, 3, 3);
        harris.setTo(0, mask == 0);
        shi.setTo(0, mask == 0);
        const std::vector<Setting> settings = {
            {"Harris", kHarrisLevels[0]}, {"Harris", kHarrisLevels[1]},
            {"Harris", kHarrisLevels[2]}, {"Harris", kHarrisLevels[3]},
            {"Shi-Tomasi", kShiLevels[0]}, {"Shi-Tomasi", kShiLevels[1]},
            {"Shi-Tomasi", kShiLevels[2]}, {"Shi-Tomasi", kShiLevels[3]},
            {"FAST", static_cast<double>(kFastLevels[0])}, {"FAST", static_cast<double>(kFastLevels[1])},
            {"FAST", static_cast<double>(kFastLevels[2])}, {"FAST", static_cast<double>(kFastLevels[3])}};
        std::vector<Row> rows;
        for (const auto& setting : settings) {
            auto points = detect(scene, mask, harris, shi, setting.detector, setting.parameter);
            rows.push_back(measure(scene, setting.detector, setting.parameter, points));
        }
        if (rows[1].count == 0 || rows[5].count == 0 || rows[9].count == 0)
            throw std::runtime_error("La escena debe activar los tres detectores en la configuracion inicial");
        if (!cv::imwrite((output / "1_Escena_Controlada.png").string(), scene))
            throw std::runtime_error("No se pudo guardar la escena sintetica");
        write_csv(output / "1_metricas_detectores.csv", rows);
        for (const std::string& detector : {"Harris", "Shi-Tomasi", "FAST"}) {
            std::cout << detector << ":";
            for (const auto& row : rows)
                if (row.detector == detector) std::cout << ' ' << row.count;
            std::cout << " puntos\n";
        }
        std::cout << "Escena y metricas guardadas en " << output << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
