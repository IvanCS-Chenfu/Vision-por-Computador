#include <opencv2/calib3d.hpp>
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
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr int kWidth = 720;
constexpr int kHeight = 480;
constexpr double kRatio = 0.75;
constexpr double kTruthTolerance = 6.0;
const std::array<double, 3> kThresholds = {2.0, 4.0, 8.0};

cv::Mat textured_plane() {
    cv::Mat image(kHeight, kWidth, CV_8U, cv::Scalar(226));
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 8; ++col) {
            const int x = 8 + col * 88, y = 8 + row * 77;
            const int code = row * 8 + col;
            const int base = 55 + (code * 37) % 145;
            cv::rectangle(image, {x, y}, {x + 74, y + 63}, cv::Scalar(base), cv::FILLED);
            cv::rectangle(image, {x, y}, {x + 74, y + 63}, cv::Scalar(28), 2);
            cv::circle(image, {x + 17 + code % 9, y + 18 + (code * 3) % 9},
                       5 + code % 8, cv::Scalar(code % 2 ? 245 : 20), 2);
            cv::line(image, {x + 8, y + 49}, {x + 18 + (code * 7) % 48, y + 34},
                     cv::Scalar(code % 3 ? 238 : 15), 3);
            cv::rectangle(image, {x + 43, y + 8}, {x + 64, y + 25},
                          cv::Scalar(code % 2 ? 16 : 248), cv::FILLED);
            cv::putText(image, cv::format("%02d", code), {x + 37, y + 53},
                        cv::FONT_HERSHEY_SIMPLEX, 0.34,
                        cv::Scalar(base < 125 ? 250 : 15), 1, cv::LINE_AA);
        }
    }
    return image;
}

cv::Matx33d planar_homography() {
    const std::array<cv::Point2f, 4> source = {{{0, 0}, {kWidth - 1.0F, 0},
                                                {kWidth - 1.0F, kHeight - 1.0F}, {0, kHeight - 1.0F}}};
    const std::array<cv::Point2f, 4> target = {{{34, 18}, {682, 5}, {708, 456}, {12, 468}}};
    cv::Mat h = cv::getPerspectiveTransform(source.data(), target.data());
    cv::Matx33d result;
    h.convertTo(h, CV_64F);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) result(r, c) = h.at<double>(r, c);
    return result;
}

cv::Mat warp(const cv::Mat& image, const cv::Matx33d& h, int interpolation = cv::INTER_LINEAR,
             double border_value = 226.0) {
    cv::Mat result;
    cv::warpPerspective(image, result, cv::Mat(h), {kWidth, kHeight}, interpolation,
                        cv::BORDER_CONSTANT, cv::Scalar(border_value));
    return result;
}

struct Scenario {
    std::string name;
    cv::Mat a, b, foreground_mask, target_foreground_mask;
    cv::Matx33d h_background, h_foreground;
};

std::vector<Scenario> make_scenarios() {
    cv::Mat plane = textured_plane();
    cv::Matx33d h_plane = planar_homography();
    cv::Mat planar_b = warp(plane, h_plane);

    cv::Mat background = textured_plane();
    cv::Matx33d h_bg(0.985, -0.018, 24.0, 0.012, 0.978, 12.0,
                     -0.000018, 0.000012, 1.0);
    cv::Matx33d h_fg(0.972, -0.015, 51.0, 0.018, 0.968, 7.0,
                     -0.000014, 0.000009, 1.0);
    cv::Mat foreground = cv::Mat::zeros(kHeight, kWidth, CV_8U);
    cv::Mat mask = cv::Mat::zeros(kHeight, kWidth, CV_8U);
    cv::rectangle(foreground, {226, 151}, {488, 341}, cv::Scalar(72), cv::FILLED);
    cv::rectangle(foreground, {226, 151}, {488, 341}, cv::Scalar(248), 4);
    cv::circle(foreground, {288, 220}, 38, cv::Scalar(22), 4);
    cv::circle(foreground, {288, 220}, 12, cv::Scalar(240), cv::FILLED);
    cv::line(foreground, {342, 188}, {455, 188}, cv::Scalar(248), 5);
    cv::line(foreground, {343, 210}, {428, 210}, cv::Scalar(190), 3);
    cv::line(foreground, {345, 235}, {455, 315}, cv::Scalar(245), 4);
    cv::line(foreground, {460, 235}, {345, 315}, cv::Scalar(120), 4);
    cv::rectangle(foreground, {375, 248}, {432, 292}, cv::Scalar(250), cv::FILLED);
    cv::putText(foreground, "NEAR", {243, 325}, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(245), 2, cv::LINE_AA);
    cv::rectangle(mask, {226, 151}, {488, 341}, cv::Scalar(255), cv::FILLED);
    cv::Mat composite = background.clone();
    foreground.copyTo(composite, mask);
    cv::Mat target_bg = warp(background, h_bg);
    cv::Mat target_fg = warp(foreground, h_fg);
    cv::Mat target_mask = warp(mask, h_fg, cv::INTER_NEAREST, 0.0);
    cv::Mat target = target_bg.clone();
    target_fg.copyTo(target, target_mask > 127);
    return {{"plano", plane, planar_b, cv::Mat(), cv::Mat(), h_plane, h_plane},
            {"paralaje", composite, target, mask, target_mask, h_bg, h_fg}};
}

cv::Ptr<cv::Feature2D> make_detector(const std::string& method) {
    if (method == "SIFT") return cv::SIFT::create(1800);
    return cv::ORB::create(1800, 1.2F, 8, 31, 0, 2);
}

cv::Point2d project_point(const cv::Point2f& point, const cv::Matx33d& h) {
    const cv::Vec3d p = h * cv::Vec3d(point.x, point.y, 1.0);
    return {p[0] / p[2], p[1] / p[2]};
}

std::vector<bool> ground_truth(const std::vector<cv::DMatch>& matches,
                               const std::vector<cv::KeyPoint>& points_a,
                               const std::vector<cv::KeyPoint>& points_b,
                               const Scenario& scene) {
    std::vector<bool> result;
    result.reserve(matches.size());
    for (const auto& match : matches) {
        const cv::Point2f source = points_a.at(match.queryIdx).pt;
        const int x = std::clamp(cvRound(source.x), 0, kWidth - 1);
        const int y = std::clamp(cvRound(source.y), 0, kHeight - 1);
        const bool foreground = !scene.foreground_mask.empty() && scene.foreground_mask.at<uchar>(y, x) > 127;
        const auto expected = project_point(source, foreground ? scene.h_foreground : scene.h_background);
        bool visible = expected.x >= 0 && expected.x < kWidth && expected.y >= 0 && expected.y < kHeight;
        if (visible && !foreground && !scene.target_foreground_mask.empty()) {
            const int tx = std::clamp(cvRound(expected.x), 0, kWidth - 1);
            const int ty = std::clamp(cvRound(expected.y), 0, kHeight - 1);
            visible = scene.target_foreground_mask.at<uchar>(ty, tx) <= 127;
        }
        if (visible && foreground && !scene.target_foreground_mask.empty()) {
            const int tx = std::clamp(cvRound(expected.x), 0, kWidth - 1);
            const int ty = std::clamp(cvRound(expected.y), 0, kHeight - 1);
            visible = scene.target_foreground_mask.at<uchar>(ty, tx) > 127;
        }
        const cv::Point2f observed = points_b.at(match.trainIdx).pt;
        result.push_back(visible && cv::norm(expected - cv::Point2d(observed.x, observed.y)) <= kTruthTolerance);
    }
    return result;
}

double median(std::vector<double> values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2.0;
}

struct Result {
    int candidates = 0, inliers = 0, scene_correct = 0, rejected_correct = 0;
    int foreground_inliers = 0, cells = 0;
    double precision = 0.0, hull_fraction = 0.0, ransac_median = 0.0, direct_median = 0.0;
};

Result evaluate(const Scenario& scene, const std::string& method, double threshold,
                std::ofstream& csv) {
    std::vector<cv::KeyPoint> points_a, points_b;
    cv::Mat descriptors_a, descriptors_b;
    auto extractor = make_detector(method);
    extractor->detectAndCompute(scene.a, cv::noArray(), points_a, descriptors_a);
    extractor->detectAndCompute(scene.b, cv::noArray(), points_b, descriptors_b);
    if (descriptors_a.empty() || descriptors_b.empty()) throw std::runtime_error("Descriptores vacios");
    const int norm = method == "SIFT" ? cv::NORM_L2 : cv::NORM_HAMMING;
    std::vector<std::vector<cv::DMatch>> knn;
    cv::BFMatcher(norm).knnMatch(descriptors_a, descriptors_b, knn, 2);
    std::vector<cv::DMatch> matches;
    for (const auto& pair : knn)
        if (pair.size() >= 2 && pair[0].distance < kRatio * pair[1].distance) matches.push_back(pair[0]);
    if (matches.size() < 4) throw std::runtime_error("No hay cuatro matches para estimar la homografia");
    std::vector<cv::Point2f> src, dst;
    for (const auto& match : matches) {
        src.push_back(points_a[match.queryIdx].pt);
        dst.push_back(points_b[match.trainIdx].pt);
    }
    cv::Mat mask;
    cv::setRNGSeed(42);
    const cv::Mat homography = cv::findHomography(src, dst, cv::RANSAC, threshold, mask, 5000, 0.999);
    if (homography.empty() || mask.empty()) throw std::runtime_error("RANSAC no encontro homografia");
    cv::Mat direct = cv::findHomography(src, dst, 0);
    const auto truth = ground_truth(matches, points_a, points_b, scene);
    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(src, projected, homography);
    std::vector<cv::Point2f> projected_direct;
    if (!direct.empty()) cv::perspectiveTransform(src, projected_direct, direct);
    Result result;
    result.candidates = static_cast<int>(matches.size());
    std::vector<double> robust_residuals, direct_residuals;
    std::set<std::pair<int, int>> cells;
    std::vector<cv::Point2f> inlier_points;
    for (size_t i = 0; i < matches.size(); ++i) {
        const bool inlier = mask.at<uchar>(static_cast<int>(i)) != 0;
        result.inliers += inlier;
        result.scene_correct += truth[i];
        result.rejected_correct += truth[i] && !inlier;
        const cv::Point2f source = src[i];
        const int x = std::clamp(cvRound(source.x), 0, kWidth - 1);
        const int y = std::clamp(cvRound(source.y), 0, kHeight - 1);
        if (inlier && !scene.foreground_mask.empty() && scene.foreground_mask.at<uchar>(y, x) > 127)
            ++result.foreground_inliers;
        if (inlier) {
            robust_residuals.push_back(cv::norm(projected[i] - dst[i]));
            cells.insert({std::min(3, 4 * x / kWidth), std::min(3, 4 * y / kHeight)});
            inlier_points.push_back(source);
        }
        if (!projected_direct.empty()) direct_residuals.push_back(cv::norm(projected_direct[i] - dst[i]));
    }
    int correct_inliers = 0;
    for (size_t i = 0; i < truth.size(); ++i) correct_inliers += truth[i] && mask.at<uchar>(static_cast<int>(i));
    result.precision = result.inliers ? static_cast<double>(correct_inliers) / result.inliers : 0.0;
    result.cells = static_cast<int>(cells.size());
    if (inlier_points.size() >= 3) {
        std::vector<cv::Point2f> hull;
        cv::convexHull(inlier_points, hull);
        result.hull_fraction = cv::contourArea(hull) / static_cast<double>(kWidth * kHeight);
    }
    result.ransac_median = median(robust_residuals);
    result.direct_median = median(direct_residuals);
    csv << scene.name << ',' << method << ',' << threshold << ',' << result.candidates << ',' << result.inliers << ','
        << result.precision << ',' << result.scene_correct << ',' << result.rejected_correct << ','
        << result.foreground_inliers << ',' << result.cells << ',' << result.hull_fraction << ','
        << result.ransac_median << ',' << result.direct_median << '\n';
    return result;
}

fs::path default_output_dir() {
    const fs::path source_dir = fs::path(__FILE__).parent_path();
    const fs::path candidate_root = source_dir.parent_path().parent_path();
    const fs::path public_assets = candidate_root / "assets" / "16_matching_homografia";
    if (fs::exists(public_assets)) return public_assets;
    return candidate_root.parent_path() / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias";
}
}  // namespace

int run_ransac_homografia(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? fs::path(argv[1]) : default_output_dir();
        fs::create_directories(output);
        const auto scenarios = make_scenarios();
        for (const auto& scene : scenarios) {
            cv::imwrite((output / ("4_" + scene.name + "_A.png")).string(), scene.a);
            cv::imwrite((output / ("4_" + scene.name + "_B.png")).string(), scene.b);
        }
        std::ofstream csv(output / "4_metricas_ransac.csv");
        if (!csv) throw std::runtime_error("No se pudo escribir el CSV");
        csv << "escenario,descriptor,umbral_px,candidatos_ratio,inliers_ransac,precision_inliers_sobre_verdad_sintetica,"
               "matches_correctos_en_escena,matches_correctos_rechazados,inliers_en_primer_plano,celdas_cubiertas_4x4,"
               "fraccion_area_convexa,mediana_residuo_ransac_px,mediana_residuo_ajuste_directo_px\n";
        csv << std::fixed << std::setprecision(6);
        for (const auto& scene : scenarios) {
            for (const std::string method : {"SIFT", "ORB"}) {
                for (const double threshold : kThresholds) {
                    const Result result = evaluate(scene, method, threshold, csv);
                    if (threshold == 4.0)
                        std::cout << scene.name << '/' << method << ": " << result.candidates << " candidatos, "
                                  << result.inliers << " inliers, precision sintetica " << result.precision
                                  << ", cobertura " << result.cells << "/16\n";
                }
            }
        }
        std::cout << "OpenCV " << CV_VERSION << "; imagenes y metricas guardadas en " << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
