#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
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
constexpr float kKeypointSize = 31.0F;
const std::array<cv::Point2f, 6> kCenters = {{{220, 165}, {360, 165}, {500, 165},
                                               {220, 315}, {360, 315}, {500, 315}}};
const std::array<std::string, 5> kConditions = {
    "base", "rotacion_30", "escala_1_25", "brillo_contraste", "desenfoque"};

cv::Mat make_scene() {
    cv::Mat image(kHeight, kWidth, CV_8U, cv::Scalar(226));
    for (int i = 0; i < 6; ++i) {
        const int cx = static_cast<int>(kCenters[i].x), cy = static_cast<int>(kCenters[i].y);
        cv::Mat tile(121, 121, CV_8U, cv::Scalar(35 + 17 * i));
        constexpr int tx = 60, ty = 60;
        if (i == 0) {
            for (int y = 6; y < 116; y += 12)
                for (int x = 6; x < 116; x += 12)
                    if (((x - 6) / 12 + (y - 6) / 12) % 2 == 0)
                        cv::rectangle(tile, {x, y}, {x + 5, y + 5}, cv::Scalar(245), cv::FILLED);
        } else if (i == 1) {
            for (int radius : {9, 17, 26, 35, 44})
                cv::circle(tile, {tx, ty}, radius, cv::Scalar(radius % 2 ? 245 : 105), 3);
            cv::line(tile, {tx - 52, ty}, {tx + 52, ty}, cv::Scalar(210), 2);
        } else if (i == 2) {
            for (int offset = -54; offset < 60; offset += 14) {
                cv::line(tile, {tx - 54, ty + offset}, {tx + 54, ty + offset - 32}, cv::Scalar(235), 3);
                cv::line(tile, {tx - 54, ty + offset}, {tx + 54, ty + offset + 32}, cv::Scalar(100), 2);
            }
        } else if (i == 3) {
            for (int offset : {-40, -20, 0, 20, 40}) {
                cv::line(tile, {tx + offset, 6}, {tx + offset, ty + 54}, cv::Scalar(235), 3);
                cv::line(tile, {6, ty + offset}, {tx + 54, ty + offset}, cv::Scalar(110), 3);
            }
            cv::circle(tile, {tx, ty}, 16, cv::Scalar(245), 2);
        } else if (i == 4) {
            for (int radius : {8, 16, 24, 33, 43})
                cv::ellipse(tile, {tx, ty}, {radius, std::max(5, radius / 2)}, 25, 0, 300,
                            cv::Scalar(235), 3);
            cv::line(tile, {tx - 48, ty + 38}, {tx + 48, ty - 32}, cv::Scalar(110), 3);
        } else {
            for (int k = 0; k < 10; ++k) {
                const int px = 15 + ((k * 31 + 13) % 90);
                const int py = 15 + ((k * 37 + 29) % 90);
                const int radius = 4 + (k * 5) % 11;
                cv::circle(tile, {px, py}, radius, cv::Scalar(k % 2 ? 245 : 105), 2 + k % 2);
                cv::line(tile, {px - radius, py + radius}, {px + radius, py - radius}, cv::Scalar(225), 2);
            }
        }
        const int x0 = cx - 60, y0 = cy - 60;
        tile.copyTo(image(cv::Rect(x0, y0, tile.cols, tile.rows)));
        cv::rectangle(image, {x0, y0}, {cx + 60, cy + 60}, cv::Scalar(245), 2);
    }
    return image;
}

struct Variant {
    cv::Mat image;
    cv::Mat affine;
    float scale;
    float angle_delta;
};

Variant transform_scene(const cv::Mat& base, const std::string& condition) {
    cv::Mat affine = cv::Mat::eye(2, 3, CV_64F);
    if (condition == "rotacion_30") {
        affine = cv::getRotationMatrix2D({kWidth / 2.0, kHeight / 2.0}, 30.0, 1.0);
        cv::Mat out;
        cv::warpAffine(base, out, affine, base.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(226));
        return {out, affine, 1.0F, -30.0F};
    }
    if (condition == "escala_1_25") {
        affine = cv::getRotationMatrix2D({kWidth / 2.0, kHeight / 2.0}, 0.0, 1.25);
        cv::Mat out;
        cv::warpAffine(base, out, affine, base.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(226));
        return {out, affine, 1.25F, 0.0F};
    }
    if (condition == "brillo_contraste") {
        cv::Mat out;
        base.convertTo(out, CV_8U, 0.72, 38.0);
        return {out, affine, 1.0F, 0.0F};
    }
    if (condition == "desenfoque") {
        cv::Mat out;
        cv::GaussianBlur(base, out, {0, 0}, 1.4);
        return {out, affine, 1.0F, 0.0F};
    }
    return {base.clone(), affine, 1.0F, 0.0F};
}

std::vector<cv::KeyPoint> keypoints_for(const Variant& variant) {
    std::vector<cv::KeyPoint> points;
    for (const auto& p : kCenters) {
        const double x = variant.affine.at<double>(0, 0) * p.x + variant.affine.at<double>(0, 1) * p.y +
                         variant.affine.at<double>(0, 2);
        const double y = variant.affine.at<double>(1, 0) * p.x + variant.affine.at<double>(1, 1) * p.y +
                         variant.affine.at<double>(1, 2);
        points.emplace_back(cv::Point2f(static_cast<float>(x), static_cast<float>(y)),
                            kKeypointSize * variant.scale, 360.0F + variant.angle_delta, 1.0F, 0, -1);
    }
    return points;
}

std::vector<float> distances(const cv::Mat& reference, const cv::Mat& transformed, int norm) {
    if (reference.rows != static_cast<int>(kCenters.size()) || transformed.rows != reference.rows)
        throw std::runtime_error("El extractor no devolvio todos los descriptores previstos");
    std::vector<float> values;
    for (int i = 0; i < reference.rows; ++i)
        values.push_back(static_cast<float>(cv::norm(reference.row(i), transformed.row(i), norm)));
    return values;
}

double median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

void write_rows(std::ofstream& out, const std::string& method, const std::string& condition,
                const std::vector<float>& values, int dimension, const std::string& type,
                const std::string& metric) {
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    const auto [low, high] = std::minmax_element(values.begin(), values.end());
    out << method << ',' << condition << ',' << values.size() << ',' << dimension << ',' << type << ',' << metric
        << ',' << median(values) << ',' << mean << ',' << *low << ',' << *high << '\n';
}

fs::path default_output_dir() {
    const fs::path source_dir = fs::path(__FILE__).parent_path();
    const fs::path candidate_root = source_dir.parent_path().parent_path();
    const fs::path public_assets = candidate_root / "assets" / "14_sift";
    if (fs::exists(public_assets)) return public_assets;
    return candidate_root.parent_path() / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias";
}
}  // namespace

int run_descriptores_locales(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? fs::path(argv[1]) : default_output_dir();
        fs::create_directories(output);
        const cv::Mat base = make_scene();
        if (!cv::imwrite((output / "2_Escena_Descriptores.png").string(), base))
            throw std::runtime_error("No se pudo guardar la escena");

        const Variant base_variant = transform_scene(base, "base");
        auto sift = cv::SIFT::create();
        auto orb = cv::ORB::create(1000, 1.2F, 8, 31, 0, 2);
        auto base_points_sift = keypoints_for(base_variant);
        auto base_points_orb = keypoints_for(base_variant);
        cv::Mat base_sift, base_orb;
        sift->compute(base_variant.image, base_points_sift, base_sift);
        orb->compute(base_variant.image, base_points_orb, base_orb);
        if (base_sift.empty() || base_orb.empty()) throw std::runtime_error("No se calcularon descriptores base");

        std::ofstream out(output / "2_metricas_descriptores.csv");
        if (!out) throw std::runtime_error("No se pudo escribir el CSV");
        out << "descriptor,transformacion,puntos_comunes,dimension,tipo,distancia,distancia_mediana,distancia_media,distancia_min,distancia_max\n";
        out << std::fixed << std::setprecision(4);
        for (const auto& condition : kConditions) {
            const Variant variant = transform_scene(base, condition);
            auto points_sift = keypoints_for(variant);
            auto points_orb = keypoints_for(variant);
            cv::Mat desc_sift, desc_orb;
            sift->compute(variant.image, points_sift, desc_sift);
            orb->compute(variant.image, points_orb, desc_orb);
            write_rows(out, "SIFT", condition, distances(base_sift, desc_sift, cv::NORM_L2),
                       desc_sift.cols, "float32", "L2");
            write_rows(out, "ORB", condition, distances(base_orb, desc_orb, cv::NORM_HAMMING),
                       desc_orb.cols, "uint8", "Hamming");
        }
        std::cout << "OpenCV " << CV_VERSION << "; CSV y escena guardados en " << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
