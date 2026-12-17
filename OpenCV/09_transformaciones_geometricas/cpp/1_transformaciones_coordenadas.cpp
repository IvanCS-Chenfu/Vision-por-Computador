#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr double kScale = 1.2;
constexpr int kCropX = 20;
constexpr int kCropY = 20;
constexpr int kCropW = 600;
constexpr int kCropH = 440;

const std::array<cv::Point2f, 4> kSourceCorners = {{{80, 60}, {560, 50}, {570, 400}, {70, 410}}};
const std::array<cv::Point2f, 3> kAffineSource = {{{80, 60}, {560, 50}, {70, 410}}};
const std::array<cv::Point2f, 3> kAffineDestination = {{{100, 90}, {550, 70}, {150, 410}}};
const std::array<cv::Point2f, 4> kPerspectiveDestination = {{{95, 95}, {545, 45}, {590, 420}, {45, 385}}};
const std::array<std::pair<std::string, cv::Point2d>, 6> kLandmarks = {{
    {"A", {160, 130}}, {"B", {300, 120}}, {"C", {470, 140}},
    {"D", {170, 310}}, {"E", {330, 300}}, {"F", {480, 320}}
}};

cv::Mat make_scene() {
    cv::Mat image(kHeight, kWidth, CV_8UC3, cv::Scalar(248, 248, 246));
    for (int x = 40; x < kWidth; x += 40) cv::line(image, {x, 0}, {x, kHeight - 1}, cv::Scalar(221, 224, 225), 1);
    for (int y = 40; y < kHeight; y += 40) cv::line(image, {0, y}, {kWidth - 1, y}, cv::Scalar(221, 224, 225), 1);

    const std::vector<cv::Point> card = {{205, 155}, {425, 145}, {445, 295}, {190, 305}};
    cv::fillConvexPoly(image, card, cv::Scalar(205, 225, 238));
    cv::polylines(image, card, true, cv::Scalar(65, 75, 85), 3, cv::LINE_AA);
    for (int i = 1; i <= 5; ++i) {
        const double t = i / 6.0;
        const cv::Point top(cvRound(card[0].x * (1 - t) + card[1].x * t), cvRound(card[0].y * (1 - t) + card[1].y * t));
        const cv::Point bottom(cvRound(card[3].x * (1 - t) + card[2].x * t), cvRound(card[3].y * (1 - t) + card[2].y * t));
        cv::line(image, top, bottom, cv::Scalar(118, 144, 162), 1);
    }
    for (int i = 1; i <= 3; ++i) {
        const double t = i / 4.0;
        const cv::Point left(cvRound(card[0].x * (1 - t) + card[3].x * t), cvRound(card[0].y * (1 - t) + card[3].y * t));
        const cv::Point right(cvRound(card[1].x * (1 - t) + card[2].x * t), cvRound(card[1].y * (1 - t) + card[2].y * t));
        cv::line(image, left, right, cv::Scalar(118, 144, 162), 1);
    }

    const cv::Point origin(40, 430);
    cv::arrowedLine(image, origin, {125, 430}, cv::Scalar(40, 70, 210), 2, cv::LINE_AA, 0, 0.15);
    cv::arrowedLine(image, origin, {40, 345}, cv::Scalar(40, 70, 210), 2, cv::LINE_AA, 0, 0.15);
    cv::putText(image, "x = columnas", {130, 435}, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(40, 50, 60), 1, cv::LINE_AA);
    cv::putText(image, "y = filas", {45, 340}, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(40, 50, 60), 1, cv::LINE_AA);
    cv::putText(image, "Plano de referencia", {205, 225}, cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(35, 45, 55), 1, cv::LINE_AA);
    return image;
}

cv::Point2d map_point(const cv::Matx33d& matrix, const cv::Point2d& point) {
    const cv::Vec3d mapped = matrix * cv::Vec3d(point.x, point.y, 1.0);
    if (std::abs(mapped[2]) <= 1e-12) return {NAN, NAN};
    return {mapped[0] / mapped[2], mapped[1] / mapped[2]};
}

cv::Matx33d as_homogeneous(const cv::Mat& affine) {
    return cv::Matx33d(affine.at<double>(0, 0), affine.at<double>(0, 1), affine.at<double>(0, 2),
                       affine.at<double>(1, 0), affine.at<double>(1, 1), affine.at<double>(1, 2),
                       0.0, 0.0, 1.0);
}

void write_csv(const cv::Matx23d& affine, const cv::Matx33d& homography, const fs::path& path) {
    const cv::Matx33d translation(1.0, 0.0, -kCropX,
                                  0.0, 1.0, -kCropY,
                                  0.0, 0.0, 1.0);
    const cv::Matx33d scale(kScale, 0.0, 0.0,
                            0.0, kScale, 0.0,
                            0.0, 0.0, 1.0);
    const cv::Matx33d affine_h(affine(0, 0), affine(0, 1), affine(0, 2),
                               affine(1, 0), affine(1, 1), affine(1, 2),
                               0.0, 0.0, 1.0);
    const cv::Matx33d composed = scale * translation * homography;

    std::ofstream output(path);
    if (!output) throw std::runtime_error("No se pudo crear " + path.string());
    output << "punto,x_origen,y_origen,x_afin,y_afin,x_proyectiva,y_proyectiva,visible_recorte,x_recorte_escala,y_recorte_escala,error_composicion_px\n";
    output << std::fixed << std::setprecision(6);
    for (const auto& [label, source] : kLandmarks) {
        const cv::Point2d affine_point = map_point(affine_h, source);
        const cv::Point2d projected = map_point(homography, source);
        const cv::Point2d final_point = map_point(composed, source);
        const cv::Point2d sequential((projected.x - kCropX) * kScale, (projected.y - kCropY) * kScale);
        const bool in_crop = projected.x >= kCropX && projected.x < kCropX + kCropW &&
                             projected.y >= kCropY && projected.y < kCropY + kCropH;
        const double error = cv::norm(sequential - final_point);
        output << label << ',' << source.x << ',' << source.y << ',' << affine_point.x << ',' << affine_point.y << ','
               << projected.x << ',' << projected.y << ',' << (in_crop ? 1 : 0) << ','
               << final_point.x << ',' << final_point.y << ',' << std::setprecision(12) << error << std::setprecision(6) << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        const fs::path source_dir = fs::path(__FILE__).parent_path();
        const fs::path candidate_assets_root = source_dir.parent_path().parent_path();
        const fs::path local_theme_root = candidate_assets_root.parent_path();
        const bool published_layout = fs::exists(candidate_assets_root / "assets" / "09_transformaciones_geometricas");
        const fs::path default_output = published_layout
                                            ? candidate_assets_root / "assets" / "09_transformaciones_geometricas"
                                            : local_theme_root / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones";
        const fs::path output_dir = argc > 1 ? fs::path(argv[1]) : default_output;
        fs::create_directories(output_dir);

        const cv::Mat affine = cv::getAffineTransform(kAffineSource.data(), kAffineDestination.data());
        const cv::Mat homography_mat = cv::getPerspectiveTransform(kSourceCorners.data(), kPerspectiveDestination.data());
        const cv::Matx23d affine_x(affine.at<double>(0, 0), affine.at<double>(0, 1), affine.at<double>(0, 2),
                                   affine.at<double>(1, 0), affine.at<double>(1, 1), affine.at<double>(1, 2));
        const cv::Matx33d homography(homography_mat.at<double>(0, 0), homography_mat.at<double>(0, 1), homography_mat.at<double>(0, 2),
                                     homography_mat.at<double>(1, 0), homography_mat.at<double>(1, 1), homography_mat.at<double>(1, 2),
                                     homography_mat.at<double>(2, 0), homography_mat.at<double>(2, 1), homography_mat.at<double>(2, 2));
        write_csv(affine_x, homography, output_dir / "1_mapeo_coordenadas.csv");

        std::cout << "Matriz afin (2x3):\n" << affine << '\n';
        std::cout << "Homografia (3x3):\n" << homography_mat << '\n';
        std::cout << "Orden de composicion: escala x" << kScale << " @ traslacion de recorte @ homografia\n";
        double max_error = 0.0;
        for (const auto& [label, source] : kLandmarks) {
            const cv::Point2d projected = map_point(homography, source);
            const cv::Point2d sequential((projected.x - kCropX) * kScale, (projected.y - kCropY) * kScale);
            max_error = std::max(max_error, cv::norm(sequential - map_point(
                cv::Matx33d(kScale, 0.0, 0.0, 0.0, kScale, 0.0, 0.0, 0.0, 1.0) *
                cv::Matx33d(1.0, 0.0, -kCropX, 0.0, 1.0, -kCropY, 0.0, 0.0, 1.0) * homography, source)));
        }
        std::cout << "Error maximo de composicion de puntos: " << std::scientific << max_error << " px\n";
        std::cout << "Filas CSV: " << kLandmarks.size() << "; " << (output_dir / "1_mapeo_coordenadas.csv") << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
