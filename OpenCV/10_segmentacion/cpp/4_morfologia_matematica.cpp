#include <opencv2/opencv.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

struct Metrics {
    int area;
    double perimeter;
    int components;
};

struct Result {
    std::string operation;
    std::string shape;
    int size;
    cv::Mat image;
    Metrics metrics;
};

cv::Mat make_mask() {
    cv::Mat mask = cv::Mat::zeros(300, 520, CV_8UC1);
    cv::rectangle(mask, {32, 32}, {180, 160}, cv::Scalar(255), -1);
    cv::circle(mask, {92, 92}, 20, cv::Scalar(0), -1);
    cv::circle(mask, {139, 92}, 5, cv::Scalar(0), -1);
    cv::line(mask, {180, 95}, {218, 95}, cv::Scalar(255), 5);
    cv::circle(mask, {294, 78}, 27, cv::Scalar(255), -1);
    cv::circle(mask, {360, 78}, 27, cv::Scalar(255), -1);
    cv::line(mask, {250, 178}, {394, 178}, cv::Scalar(255), 3);
    cv::rectangle(mask, {254, 211}, {269, 225}, cv::Scalar(255), -1);
    const std::vector<cv::Point> specks = {{447, 50}, {470, 72}, {445, 105}, {487, 125}, {425, 157}};
    for (const auto& center : specks) cv::circle(mask, center, 2, cv::Scalar(255), -1);
    return mask;
}

cv::Mat element(int shape, int size) {
    return cv::getStructuringElement(shape, {size, size});
}

Metrics measure(const cv::Mat& mask) {
    const int area = cv::countNonZero(mask);
    cv::Mat labels;
    const int labels_count = cv::connectedComponents(mask, labels, 8, CV_32S);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    double perimeter = 0.0;
    for (const auto& contour : contours) perimeter += cv::arcLength(contour, true);
    return {area, perimeter, labels_count - 1};
}

cv::Mat concave_shape() {
    cv::Mat mask = cv::Mat::zeros(180, 220, CV_8UC1);
    const std::vector<cv::Point> polygon = {{25, 25}, {190, 25}, {190, 65}, {120, 65},
                                            {120, 125}, {190, 125}, {190, 160}, {25, 160}};
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    return mask;
}

int main(int argc, char** argv) {
    const fs::path project_dir = fs::path(__FILE__).parent_path().parent_path().parent_path();
    const fs::path published_assets = project_dir / "assets";
    const fs::path local_figures = project_dir / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones";
    const fs::path output_dir = argc > 1 ? fs::path(argv[1]) : (fs::exists(published_assets) ? published_assets / "10_segmentacion" : local_figures);
    fs::create_directories(output_dir);

    const cv::Mat mask = make_mask();
    const Metrics baseline = measure(mask);
    std::vector<Result> results;
    const std::vector<std::pair<std::string, int>> shapes = {
        {"rectangulo", cv::MORPH_RECT}, {"cruz", cv::MORPH_CROSS}, {"elipse", cv::MORPH_ELLIPSE}
    };
    for (const auto& [shape_name, shape] : shapes) {
        for (const int size : {3, 7, 15}) {
            const cv::Mat kernel = element(shape, size);
            cv::Mat opened, closed;
            cv::morphologyEx(mask, opened, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(mask, closed, cv::MORPH_CLOSE, kernel);
            results.push_back({"apertura", shape_name, size, opened, measure(opened)});
            results.push_back({"cierre", shape_name, size, closed, measure(closed)});
        }
    }
    for (const int size : {3, 7, 15}) {
        cv::Mat eroded, dilated;
        const cv::Mat kernel = element(cv::MORPH_ELLIPSE, size);
        cv::erode(mask, eroded, kernel);
        cv::dilate(mask, dilated, kernel);
        results.push_back({"erosion", "elipse", size, eroded, measure(eroded)});
        results.push_back({"dilatacion", "elipse", size, dilated, measure(dilated)});
    }
    cv::Mat gradient;
    cv::morphologyEx(mask, gradient, cv::MORPH_GRADIENT, element(cv::MORPH_ELLIPSE, 5));
    results.push_back({"gradiente", "elipse", 5, gradient, measure(gradient)});
    std::sort(results.begin(), results.end(), [](const Result& a, const Result& b) {
        return std::tie(a.operation, a.shape, a.size) < std::tie(b.operation, b.shape, b.size);
    });

    std::ofstream csv(output_dir / "4_metricas_morfologia.csv");
    csv << "operacion,elemento,tamano,area_pixeles,perimetro_px,componentes_8\n";
    csv << std::fixed << std::setprecision(2);
    csv << "entrada,ninguno,0," << baseline.area << ',' << baseline.perimeter << ',' << baseline.components << '\n';
    for (const auto& result : results) {
        csv << result.operation << ',' << result.shape << ',' << result.size << ','
            << result.metrics.area << ',' << result.metrics.perimeter << ',' << result.metrics.components << '\n';
    }

    std::cout << "Entrada: area=" << baseline.area << " px, perimetro=" << baseline.perimeter
              << " px, componentes8=" << baseline.components << '\n';
    for (const auto& result : results) {
        if ((result.operation == "apertura" && result.shape == "cruz" && result.size == 3) ||
            (result.operation == "apertura" && result.shape == "elipse" && result.size == 7) ||
            (result.operation == "apertura" && result.shape == "rectangulo" && result.size == 15) ||
            (result.operation == "cierre" && result.shape == "cruz" && result.size == 3) ||
            (result.operation == "cierre" && result.shape == "elipse" && result.size == 7) ||
            (result.operation == "cierre" && result.shape == "elipse" && result.size == 15) ||
            (result.operation == "gradiente")) {
            std::cout << result.operation << ' ' << result.shape << ' ' << result.size
                      << ": area=" << result.metrics.area << ", perimetro=" << result.metrics.perimeter
                      << ", componentes8=" << result.metrics.components << '\n';
        }
    }

    cv::Mat pattern = cv::Mat::zeros(25, 25, CV_8UC1), hitmiss;
    cv::line(pattern, {4, 12}, {20, 12}, cv::Scalar(255), 1);
    cv::line(pattern, {12, 4}, {12, 20}, cv::Scalar(255), 1);
    const cv::Mat hitmiss_kernel = (cv::Mat_<int>(3, 3) << 0, 0, 0, -1, 1, 1, 0, 0, 0);
    cv::morphologyEx(pattern, hitmiss, cv::MORPH_HITMISS, hitmiss_kernel);

    cv::Mat skeleton_input = cv::Mat::zeros(190, 220, CV_8UC1);
    cv::rectangle(skeleton_input, {35, 25}, {78, 164}, cv::Scalar(255), -1);
    cv::rectangle(skeleton_input, {78, 55}, {187, 98}, cv::Scalar(255), -1);
    cv::Mat remaining = skeleton_input.clone(), skeleton = cv::Mat::zeros(skeleton_input.size(), CV_8UC1);
    const cv::Mat cross = element(cv::MORPH_CROSS, 3);
    int layers = 0;
    while (cv::countNonZero(remaining)) {
        cv::Mat eroded, opened, residue;
        cv::erode(remaining, eroded, cross);
        cv::dilate(eroded, opened, cross);
        cv::subtract(remaining, opened, residue);
        cv::bitwise_or(skeleton, residue, skeleton);
        remaining = eroded;
        ++layers;
    }

    cv::Mat concave = concave_shape();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(concave.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> hull;
    cv::convexHull(contours.front(), hull);
    cv::Mat hull_mask = cv::Mat::zeros(concave.size(), CV_8UC1);
    cv::fillConvexPoly(hull_mask, hull, cv::Scalar(255));

    std::cout << "Hit-or-miss: " << cv::countNonZero(hitmiss) << " coincidencias; esqueleto: "
              << cv::countNonZero(skeleton) << " pixeles en " << layers << " capas; envolvente convexa: "
              << cv::countNonZero(hull_mask) - cv::countNonZero(concave) << " px añadidos\n";
    std::cout << "Metricas CSV: " << output_dir / "4_metricas_morfologia.csv" << '\n';
    return 0;
}
