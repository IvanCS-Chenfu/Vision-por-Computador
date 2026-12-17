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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr int kWidth = 720;
constexpr int kHeight = 480;
constexpr double kRatioLimit = 0.75;
constexpr double kGroundTruthTolerance = 6.0;
const std::array<std::string, 3> kFilterNames = {
    "vecino_mas_cercano", "ratio_test", "cross_check"};

cv::Mat make_scene() {
    cv::Mat image(kHeight, kWidth, CV_8U, cv::Scalar(232));
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 6; ++col) {
            const int x = 18 + col * 114, y = 18 + row * 108;
            cv::rectangle(image, {x, y}, {x + 82, y + 72}, cv::Scalar(178), cv::FILLED);
            cv::rectangle(image, {x, y}, {x + 82, y + 72}, cv::Scalar(40), 2);
            cv::rectangle(image, {x + 11, y + 12}, {x + 35, y + 34}, cv::Scalar(238), cv::FILLED);
            cv::rectangle(image, {x + 46, y + 12}, {x + 70, y + 34}, cv::Scalar(58), cv::FILLED);
            cv::line(image, {x + 12, y + 52}, {x + 70, y + 52}, cv::Scalar(235), 3);
            cv::circle(image, {x + 41, y + 43}, 8, cv::Scalar(25), 2);
        }
    }
    cv::rectangle(image, {235, 145}, {495, 345}, cv::Scalar(72), cv::FILLED);
    cv::rectangle(image, {235, 145}, {495, 345}, cv::Scalar(250), 4);
    cv::circle(image, {300, 210}, 42, cv::Scalar(242), 4);
    cv::circle(image, {300, 210}, 13, cv::Scalar(30), cv::FILLED);
    cv::line(image, {354, 180}, {450, 180}, cv::Scalar(245), 5);
    cv::line(image, {354, 201}, {423, 201}, cv::Scalar(190), 3);
    cv::line(image, {355, 222}, {465, 310}, cv::Scalar(245), 4);
    cv::line(image, {465, 222}, {355, 310}, cv::Scalar(120), 4);
    cv::rectangle(image, {377, 238}, {439, 287}, cv::Scalar(248), cv::FILLED);
    cv::circle(image, {407, 262}, 11, cv::Scalar(42), cv::FILLED);
    cv::putText(image, "CV", {260, 326}, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(240), 2, cv::LINE_AA);
    std::vector<cv::Point> polygon = {{570, 360}, {625, 345}, {665, 385}, {628, 440}, {575, 420}};
    cv::polylines(image, polygon, true, cv::Scalar(25), 4, cv::LINE_AA);
    cv::line(image, {582, 405}, {650, 366}, cv::Scalar(250), 4, cv::LINE_AA);
    cv::circle(image, {620, 395}, 10, cv::Scalar(25), cv::FILLED, cv::LINE_AA);
    return image;
}

struct Pair {
    cv::Mat source;
    cv::Mat target;
    cv::Matx33d transform;
};

Pair make_pair() {
    cv::Mat source = make_scene();
    cv::Mat affine = cv::getRotationMatrix2D({kWidth / 2.0, kHeight / 2.0}, 12.0, 1.06);
    affine.at<double>(0, 2) += 18.0;
    affine.at<double>(1, 2) -= 9.0;
    cv::Mat target;
    cv::warpAffine(source, target, affine, {kWidth, kHeight}, cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(232));
    target.convertTo(target, CV_8U, 0.92, 13.0);
    cv::rectangle(target, {500, 35}, {590, 112}, cv::Scalar(225), cv::FILLED);
    cv::Matx33d h = cv::Matx33d::eye();
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col)
            h(row, col) = affine.at<double>(row, col);
    return {source, target, h};
}

bool is_true_match(const cv::DMatch& match, const std::vector<cv::KeyPoint>& keypoints_a,
                   const std::vector<cv::KeyPoint>& keypoints_b, const cv::Matx33d& h) {
    const cv::Point2f p = keypoints_a.at(match.queryIdx).pt;
    const cv::Vec3d projected = h * cv::Vec3d(p.x, p.y, 1.0);
    const double x = projected[0] / projected[2], y = projected[1] / projected[2];
    const cv::Point2f observed = keypoints_b.at(match.trainIdx).pt;
    return std::hypot(x - observed.x, y - observed.y) <= kGroundTruthTolerance;
}

struct Row {
    std::string method, filter;
    int keypoints_a = 0, keypoints_b = 0, candidates = 0, correct = 0, false_matches = 0;
    double precision = 0.0, ratio_median = -1.0, correlation = -1.0, localization_error = -1.0;
};

Row measure(const std::string& method, const std::string& filter, int keypoints_a, int keypoints_b,
            const std::vector<cv::DMatch>& matches, const std::vector<double>& ratios,
            const std::vector<cv::KeyPoint>& points_a, const std::vector<cv::KeyPoint>& points_b,
            const cv::Matx33d& h) {
    Row row;
    row.method = method; row.filter = filter; row.keypoints_a = keypoints_a; row.keypoints_b = keypoints_b;
    row.candidates = static_cast<int>(matches.size());
    row.correct = static_cast<int>(std::count_if(matches.begin(), matches.end(), [&](const cv::DMatch& m) {
        return is_true_match(m, points_a, points_b, h);
    }));
    row.false_matches = row.candidates - row.correct;
    row.precision = row.candidates ? static_cast<double>(row.correct) / row.candidates : 0.0;
    if (!ratios.empty()) {
        auto sorted = ratios;
        std::sort(sorted.begin(), sorted.end());
        const auto middle = sorted.size() / 2;
        row.ratio_median = sorted.size() % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0;
    }
    return row;
}

void write_row(std::ofstream& out, const Row& row) {
    out << row.method << ',' << row.filter << ',';
    if (row.method == "plantilla") out << ",,";
    else out << row.keypoints_a << ',' << row.keypoints_b << ',';
    out << row.candidates << ',';
    if (row.method == "plantilla") out << ",,,";
    else out << row.correct << ',' << row.false_matches << ',' << row.precision << ',';
    if (row.ratio_median < 0.0) out << ','; else out << row.ratio_median << ',';
    if (row.correlation < 0.0) out << ','; else out << row.correlation << ',';
    if (row.localization_error < 0.0) out << '\n'; else out << row.localization_error << '\n';
}

std::vector<Row> run_detector(const std::string& method, const cv::Mat& a, const cv::Mat& b,
                              const cv::Matx33d& h, std::ofstream& csv) {
    cv::Ptr<cv::Feature2D> extractor;
    if (method == "SIFT") extractor = cv::SIFT::create(1200);
    else extractor = cv::ORB::create(1200, 1.2F, 8, 31, 0, 2);
    std::vector<cv::KeyPoint> keypoints_a, keypoints_b;
    cv::Mat descriptors_a, descriptors_b;
    extractor->detectAndCompute(a, cv::noArray(), keypoints_a, descriptors_a);
    extractor->detectAndCompute(b, cv::noArray(), keypoints_b, descriptors_b);
    if (descriptors_a.empty() || descriptors_b.empty()) throw std::runtime_error("Descriptores vacios");
    const int norm = method == "SIFT" ? cv::NORM_L2 : cv::NORM_HAMMING;
    cv::BFMatcher matcher(norm, false);
    std::vector<cv::DMatch> nearest;
    matcher.match(descriptors_a, descriptors_b, nearest);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(descriptors_a, descriptors_b, knn, 2);
    std::vector<cv::DMatch> ratio_matches;
    std::vector<double> ratios;
    for (const auto& neighbors : knn) {
        if (neighbors.size() < 2) continue;
        const auto& first = neighbors[0]; const auto& second = neighbors[1];
        if (first.distance < kRatioLimit * second.distance) {
            ratio_matches.push_back(first);
            ratios.push_back(second.distance > 0.0F ? first.distance / second.distance : 0.0);
        }
    }
    cv::BFMatcher mutual_matcher(norm, true);
    std::vector<cv::DMatch> cross;
    mutual_matcher.match(descriptors_a, descriptors_b, cross);
    const std::array<std::vector<cv::DMatch>, 3> match_sets = {nearest, ratio_matches, cross};
    std::vector<Row> rows;
    for (size_t i = 0; i < match_sets.size(); ++i) {
        rows.push_back(measure(method, kFilterNames[i], static_cast<int>(keypoints_a.size()),
                               static_cast<int>(keypoints_b.size()), match_sets[i],
                               i == 1 ? ratios : std::vector<double>{}, keypoints_a, keypoints_b, h));
        write_row(csv, rows.back());
    }
    std::cout << method << ": vecino=" << rows[0].candidates << " (" << rows[0].correct
              << " correctos), ratio=" << rows[1].candidates << " (" << rows[1].correct
              << " correctos), cross-check=" << rows[2].candidates << " (" << rows[2].correct
              << " correctos)\n";
    return rows;
}

Row template_result(const cv::Mat& image, const cv::Mat& templ, const std::string& label,
                    const cv::Matx33d& h, cv::Point origin) {
    cv::Mat response;
    cv::matchTemplate(image, templ, response, cv::TM_CCOEFF_NORMED);
    double maximum = 0.0;
    cv::Point location;
    cv::minMaxLoc(response, nullptr, &maximum, nullptr, &location);
    const int side = templ.rows;
    const cv::Vec3d center = h * cv::Vec3d(origin.x + side / 2.0, origin.y + side / 2.0, 1.0);
    const cv::Point2d expected(center[0] / center[2] - side / 2.0, center[1] / center[2] - side / 2.0);
    Row row;
    row.method = "plantilla"; row.filter = label; row.candidates = 1;
    row.correlation = maximum; row.localization_error = cv::norm(cv::Point2d(location.x, location.y) - expected);
    return row;
}

fs::path default_output_dir() {
    const fs::path source_dir = fs::path(__FILE__).parent_path();
    const fs::path candidate_root = source_dir.parent_path().parent_path();
    const fs::path public_assets = candidate_root / "assets" / "16_matching_homografia";
    if (fs::exists(public_assets)) return public_assets;
    return candidate_root.parent_path() / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias";
}
}  // namespace

int run_matching_descriptores(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? fs::path(argv[1]) : default_output_dir();
        fs::create_directories(output);
        const Pair pair = make_pair();
        cv::imwrite((output / "3_Imagen_A.png").string(), pair.source);
        cv::imwrite((output / "3_Imagen_B.png").string(), pair.target);
        std::ofstream csv(output / "3_metricas_matching.csv");
        if (!csv) throw std::runtime_error("No se pudo escribir el CSV");
        csv << "metodo,filtro,keypoints_A,keypoints_B,candidatos,correctos,falsos,precision,ratio_mediano_aceptado,correlacion_maxima,error_localizacion_px\n";
        csv << std::fixed << std::setprecision(6);
        run_detector("SIFT", pair.source, pair.target, pair.transform, csv);
        run_detector("ORB", pair.source, pair.target, pair.transform, csv);
        const cv::Rect template_rect(331, 188, 64, 64);
        const cv::Mat templ = pair.source(template_rect);
        write_row(csv, template_result(pair.source, templ, "sin_transformacion", cv::Matx33d::eye(),
                                       template_rect.tl()));
        write_row(csv, template_result(pair.target, templ, "rotacion_escala_luz", pair.transform,
                                       template_rect.tl()));
        std::cout << "OpenCV " << CV_VERSION << "; imagenes y metricas guardadas en " << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
