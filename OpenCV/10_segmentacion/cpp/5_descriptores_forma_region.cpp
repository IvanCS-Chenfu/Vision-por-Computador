#include <opencv2/opencv.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

struct Metrics {
    std::string shape;
    std::string transform;
    int area;
    double perimeter;
    double centroid_x;
    double centroid_y;
    double aspect;
    double compactness;
    int components;
    int holes;
    std::array<double, 7> hu_log;
};

using NamedMasks = std::vector<std::pair<std::string, cv::Mat>>;

NamedMasks make_shapes() {
    cv::Mat concave = cv::Mat::zeros(256, 256, CV_8UC1);
    const std::vector<cv::Point> polygon = {{55, 50}, {198, 50}, {198, 82}, {104, 82},
                                            {104, 116}, {174, 116}, {174, 148}, {104, 148},
                                            {104, 202}, {55, 202}};
    cv::fillPoly(concave, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    cv::circle(concave, {76, 105}, 7, cv::Scalar(0), -1);

    cv::Mat triangle = cv::Mat::zeros(256, 256, CV_8UC1);
    cv::fillPoly(triangle,
                 std::vector<std::vector<cv::Point>>{{{55, 196}, {128, 48}, {202, 196}}}, cv::Scalar(255));
    cv::rectangle(triangle, {118, 148}, {138, 196}, cv::Scalar(0), -1);

    cv::Mat ellipse = cv::Mat::zeros(256, 256, CV_8UC1);
    cv::ellipse(ellipse, {128, 128}, {74, 48}, 25, 0, 360, cv::Scalar(255), -1);
    return {{"concava", concave}, {"triangular", triangle}, {"eliptica", ellipse}};
}

NamedMasks transform_masks(const cv::Mat& mask) {
    const cv::Point2f center(mask.cols / 2.0F, mask.rows / 2.0F);
    cv::Mat translate = (cv::Mat_<double>(2, 3) << 1, 0, 24, 0, 1, -17);
    const cv::Mat rotate = cv::getRotationMatrix2D(center, 27.0, 1.0);
    const cv::Mat scale = cv::getRotationMatrix2D(center, 0.0, 1.35);
    cv::Mat shifted, rotated, enlarged, small, low_resolution;
    const cv::Size size(mask.cols, mask.rows);
    cv::warpAffine(mask, shifted, translate, size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::warpAffine(mask, rotated, rotate, size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::warpAffine(mask, enlarged, scale, size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::resize(mask, small, {mask.cols / 2, mask.rows / 2}, 0, 0, cv::INTER_NEAREST);
    cv::resize(small, low_resolution, size, 0, 0, cv::INTER_NEAREST);

    cv::Mat perturbed = mask.clone();
    for (const cv::Point point : std::vector<cv::Point>{{202, 154}, {203, 154}, {202, 155}, {90, 45}, {91, 45}})
        cv::circle(perturbed, point, 1, cv::Scalar(255), -1);
    for (const cv::Point point : std::vector<cv::Point>{{55, 106}, {56, 106}, {57, 106}, {75, 98}})
        cv::circle(perturbed, point, 1, cv::Scalar(0), -1);
    return {{"original", mask.clone()}, {"traslacion", shifted}, {"rotacion_27_grados", rotated},
            {"escala_1_35", enlarged}, {"resolucion_mitad", low_resolution}, {"perturbacion_borde", perturbed}};
}

int count_holes(const std::vector<cv::Vec4i>& hierarchy) {
    int holes = 0;
    for (int index = 0; index < static_cast<int>(hierarchy.size()); ++index) {
        int depth = 0;
        int parent = hierarchy[index][3];
        while (parent != -1) {
            ++depth;
            parent = hierarchy[parent][3];
        }
        holes += depth % 2;
    }
    return holes;
}

Metrics measure(const std::string& shape, const std::string& transform, const cv::Mat& mask) {
    cv::Mat binary;
    cv::compare(mask, 0, binary, cv::CMP_GT);
    const int area = cv::countNonZero(binary);
    const cv::Moments moments = cv::moments(binary, true);
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(binary.clone(), contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_NONE);
    double perimeter = 0.0;
    for (const auto& contour : contours) perimeter += cv::arcLength(contour, true);
    const double centroid_x = moments.m00 ? moments.m10 / moments.m00 : 0.0;
    const double centroid_y = moments.m00 ? moments.m01 / moments.m00 : 0.0;
    const cv::Rect box = cv::boundingRect(binary);
    cv::Mat labels;
    const int component_labels = cv::connectedComponents(binary, labels, 8, CV_32S);
    const double compactness = perimeter ? 4.0 * CV_PI * area / (perimeter * perimeter) : 0.0;
    double hu[7]{};
    cv::HuMoments(moments, hu);
    std::array<double, 7> hu_log{};
    for (int index = 0; index < 7; ++index) {
        const double value = hu[index];
        hu_log[index] = value == 0.0 ? 0.0 : -std::copysign(std::log10(std::max(std::abs(value), 1e-30)), value);
    }
    return {shape, transform, area, perimeter, centroid_x, centroid_y,
            box.height ? static_cast<double>(box.width) / box.height : 0.0,
            compactness, component_labels - 1, count_holes(hierarchy), hu_log};
}

void write_csv(const std::vector<Metrics>& rows, const fs::path& path) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("No se pudo crear " + path.string());
    output << "forma,transformacion,area_pixeles,perimetro_px,centroide_x,centroide_y,aspecto_caja,compacidad,componentes_8,huecos";
    for (int index = 1; index <= 7; ++index) output << ",hu" << index << "_log";
    output << '\n' << std::fixed << std::setprecision(8);
    for (const auto& row : rows) {
        output << row.shape << ',' << row.transform << ',' << row.area << ',' << row.perimeter << ','
               << row.centroid_x << ',' << row.centroid_y << ',' << row.aspect << ',' << row.compactness << ','
               << row.components << ',' << row.holes;
        for (const double value : row.hu_log) output << ',' << value;
        output << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        const fs::path source_dir = fs::path(__FILE__).parent_path();
        const fs::path candidate_assets_root = source_dir.parent_path().parent_path();
        const fs::path local_theme_root = candidate_assets_root.parent_path();
        const bool published_layout = fs::exists(candidate_assets_root / "assets" / "10_segmentacion");
        const fs::path default_output = published_layout
                                            ? candidate_assets_root / "assets" / "10_segmentacion"
                                            : local_theme_root / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones";
        const fs::path output_dir = argc > 1 ? fs::path(argv[1]) : default_output;
        fs::create_directories(output_dir);

        std::vector<Metrics> rows;
        for (const auto& [shape, mask] : make_shapes())
            for (const auto& [transform, variant] : transform_masks(mask))
                rows.push_back(measure(shape, transform, variant));
        write_csv(rows, output_dir / "5_metricas_descriptores.csv");

        for (const std::string transform : {"original", "traslacion", "rotacion_27_grados", "escala_1_35",
                                            "resolucion_mitad", "perturbacion_borde"}) {
            for (const auto& row : rows) {
                if (row.shape == "concava" && row.transform == transform) {
                    std::cout << "concava/" << transform << ": area=" << row.area << ", perimetro="
                              << row.perimeter << ", compacidad=" << row.compactness << ", centroide=("
                              << row.centroid_x << ", " << row.centroid_y << "), aspecto=" << row.aspect
                              << ", componentes=" << row.components << ", huecos=" << row.holes
                              << ", Hu1_log=" << row.hu_log[0] << '\n';
                    break;
                }
            }
        }
        std::cout << "Filas de metricas: " << rows.size() << "; CSV: "
                  << (output_dir / "5_metricas_descriptores.csv") << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
