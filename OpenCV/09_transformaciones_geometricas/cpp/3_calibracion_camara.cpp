#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

constexpr int kPatternCols = 9;
constexpr int kPatternRows = 6;
constexpr double kSquareSize = 1.0;  // el tutorial no documenta la longitud fisica del cuadrado
const std::vector<std::string> kTrainingNames = {
    "3_left01.jpg", "3_left02.jpg", "3_left03.jpg", "3_left04.jpg", "3_left05.jpg",
    "3_left06.jpg", "3_left07.jpg", "3_left08.jpg", "3_left09.jpg"};
const std::vector<std::string> kValidationNames = {
    "3_left11.jpg", "3_left12.jpg", "3_left13.jpg", "3_left14.jpg"};

struct View {
    std::string name;
    std::string split;
    cv::Mat image;
    std::vector<cv::Point2f> corners;
};

struct Residual {
    std::string split;
    std::string image;
    int corner;
    cv::Point2f observed;
    cv::Point2f projected;
    cv::Point2f delta;
    double error;
    int region_row;
    int region_col;
};

struct ViewMetric {
    std::string split;
    std::string image;
    int count;
    double rms;
    double mean;
    double maximum;
};

std::vector<cv::Point3f> object_grid() {
    std::vector<cv::Point3f> points;
    points.reserve(kPatternCols * kPatternRows);
    for (int row = 0; row < kPatternRows; ++row)
        for (int col = 0; col < kPatternCols; ++col)
            points.emplace_back(static_cast<float>(col * kSquareSize), static_cast<float>(row * kSquareSize), 0.0F);
    return points;
}

View read_view(const fs::path& input_dir, const std::string& name, const std::string& split,
               cv::Size& image_size) {
    const fs::path path = input_dir / name;
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("No se pudo leer " + path.string());
    if (image_size.area() == 0) image_size = image.size();
    if (image.size() != image_size) throw std::runtime_error("Resolucion inconsistente en " + name);
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> corners;
    const cv::Size pattern(kPatternCols, kPatternRows);
    const int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    if (!cv::findChessboardCorners(gray, pattern, corners, flags) ||
        corners.size() != static_cast<size_t>(kPatternCols * kPatternRows)) {
        throw std::runtime_error("No se detecto el tablero completo en " + name + "; no se omitira silenciosamente.");
    }
    cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 30, 1e-3));
    std::cout << split << " " << name << ": " << corners.size() << " esquinas refinadas\n";
    return {name, split, image, corners};
}

void write_residual_csv(const fs::path& path, const std::vector<Residual>& residuals) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << "grupo,imagen,esquina,u_observado_px,v_observado_px,u_proyectado_px,v_proyectado_px,du_px,dv_px,error_px,zona_3x3\n";
    out << std::fixed << std::setprecision(9);
    for (const auto& r : residuals) {
        out << r.split << ',' << r.image << ',' << r.corner << ','
            << r.observed.x << ',' << r.observed.y << ',' << r.projected.x << ',' << r.projected.y << ','
            << r.delta.x << ',' << r.delta.y << ',' << r.error << ",r" << r.region_row + 1 << "c" << r.region_col + 1 << '\n';
    }
}

void write_view_csv(const fs::path& path, const std::vector<ViewMetric>& metrics) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << "grupo,imagen,esquinas,rms_px,error_medio_px,error_maximo_px\n" << std::fixed << std::setprecision(9);
    for (const auto& m : metrics)
        out << m.split << ',' << m.image << ',' << m.count << ',' << m.rms << ',' << m.mean << ',' << m.maximum << '\n';
}

void write_zone_csv(const fs::path& path, const std::map<std::pair<std::string, std::string>, std::vector<double>>& zones) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << "grupo,zona_3x3,esquinas,rms_px,error_medio_px\n" << std::fixed << std::setprecision(9);
    for (const auto& [key, values] : zones) {
        const double squared = std::inner_product(values.begin(), values.end(), values.begin(), 0.0);
        const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        out << key.first << ',' << key.second << ',' << values.size() << ','
            << std::sqrt(squared / values.size()) << ',' << mean << '\n';
    }
}

void write_calibration_yaml(const fs::path& path, cv::Size image_size, double rms,
                            const cv::Mat& camera_matrix, const cv::Mat& distortion) {
    cv::FileStorage fs_out(path.string(), cv::FileStorage::WRITE);
    if (!fs_out.isOpened()) throw std::runtime_error("No se pudo escribir " + path.string());
    fs_out << "camera_matrix" << camera_matrix;
    fs_out << "distortion_coefficients" << distortion;
    fs_out << "image_width" << image_size.width;
    fs_out << "image_height" << image_size.height;
    fs_out << "pattern_inner_corners" << "[" << kPatternCols << kPatternRows << "]";
    fs_out << "square_size_in_board_units" << kSquareSize;
    fs_out << "rms_calibracion_px" << rms;
    fs_out << "training_images" << "[";
    for (const auto& name : kTrainingNames) fs_out << name;
    fs_out << "]";
    fs_out << "validation_images" << "[";
    for (const auto& name : kValidationNames) fs_out << name;
    fs_out << "]";
}

int main(int argc, char** argv) {
    try {
        const fs::path source_dir = fs::path(__FILE__).parent_path();
        const fs::path candidate_root = source_dir.parent_path().parent_path();
        const bool published_layout = fs::exists(candidate_root / "assets" / "09_transformaciones_geometricas");
        const fs::path public_assets = candidate_root / "assets" / "09_transformaciones_geometricas";
        const fs::path local_section = source_dir.parent_path();
        const fs::path local_theme = candidate_root.parent_path();
        const fs::path default_input = published_layout ? public_assets : local_section;
        const fs::path default_output = published_layout
                                            ? public_assets
                                            : local_theme / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones";
        const fs::path input_dir = argc > 1 ? fs::path(argv[1]) : default_input;
        const fs::path output_dir = argc > 2 ? fs::path(argv[2]) : default_output;
        fs::create_directories(output_dir);

        cv::Size image_size;
        std::vector<View> views;
        for (const auto& name : kTrainingNames) views.push_back(read_view(input_dir, name, "calibracion", image_size));
        for (const auto& name : kValidationNames) views.push_back(read_view(input_dir, name, "validacion", image_size));

        const std::vector<cv::Point3f> object = object_grid();
        std::vector<std::vector<cv::Point3f>> object_points(kTrainingNames.size(), object);
        std::vector<std::vector<cv::Point2f>> image_points;
        for (size_t i = 0; i < kTrainingNames.size(); ++i) image_points.push_back(views[i].corners);
        cv::Mat camera_matrix = cv::Mat::eye(3, 3, CV_64F);
        cv::Mat distortion;
        std::vector<cv::Mat> train_rvecs, train_tvecs;
        const double calibration_rms = cv::calibrateCamera(object_points, image_points, image_size,
                                                            camera_matrix, distortion, train_rvecs, train_tvecs);

        std::vector<cv::Mat> rvecs(views.size()), tvecs(views.size());
        for (size_t i = 0; i < kTrainingNames.size(); ++i) {
            rvecs[i] = train_rvecs[i];
            tvecs[i] = train_tvecs[i];
        }
        for (size_t i = kTrainingNames.size(); i < views.size(); ++i) {
            if (!cv::solvePnP(object, views[i].corners, camera_matrix, distortion, rvecs[i], tvecs[i]))
                throw std::runtime_error("solvePnP fallo para vista reservada " + views[i].name);
        }

        std::vector<Residual> residuals;
        std::vector<ViewMetric> metrics;
        std::map<std::pair<std::string, std::string>, std::vector<double>> zones;
        for (size_t vi = 0; vi < views.size(); ++vi) {
            std::vector<cv::Point2f> projected;
            cv::projectPoints(object, rvecs[vi], tvecs[vi], camera_matrix, distortion, projected);
            std::vector<double> errors;
            errors.reserve(object.size());
            for (size_t pi = 0; pi < object.size(); ++pi) {
                const cv::Point2f obs = views[vi].corners[pi];
                const cv::Point2f delta = obs - projected[pi];
                const double error = cv::norm(delta);
                const int region_col = std::min(2, static_cast<int>(obs.x * 3 / image_size.width));
                const int region_row = std::min(2, static_cast<int>(obs.y * 3 / image_size.height));
                const std::string region = "r" + std::to_string(region_row + 1) + "c" + std::to_string(region_col + 1);
                zones[{views[vi].split, region}].push_back(error);
                residuals.push_back({views[vi].split, views[vi].name, static_cast<int>(pi), obs, projected[pi], delta,
                                     error, region_row, region_col});
                errors.push_back(error);
            }
            const double squares = std::inner_product(errors.begin(), errors.end(), errors.begin(), 0.0);
            const double mean = std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
            metrics.push_back({views[vi].split, views[vi].name, static_cast<int>(errors.size()),
                               std::sqrt(squares / errors.size()), mean,
                               *std::max_element(errors.begin(), errors.end())});
        }

        const fs::path residual_file = output_dir / "3_residuos_esquinas.csv";
        write_residual_csv(residual_file, residuals);
        write_view_csv(output_dir / "3_residuos_por_vista.csv", metrics);
        write_zone_csv(output_dir / "3_residuos_por_zona.csv", zones);
        write_calibration_yaml(output_dir / "3_calibracion.yaml", image_size, calibration_rms,
                               camera_matrix, distortion);

        double train_squares = 0.0, val_squares = 0.0;
        size_t train_count = 0, val_count = 0;
        for (const auto& metric : metrics) {
            if (metric.split == "calibracion") {
                train_squares += metric.rms * metric.rms * metric.count;
                train_count += metric.count;
            } else {
                val_squares += metric.rms * metric.rms * metric.count;
                val_count += metric.count;
            }
        }
        std::cout << "OpenCV " << CV_VERSION << "; tablero interior " << kPatternCols << "x" << kPatternRows << '\n';
        std::cout << "Calibracion: " << kTrainingNames.size() << " vistas; RMS OpenCV=" << calibration_rms
                  << " px; RMS reproyectado=" << std::sqrt(train_squares / train_count) << " px\n";
        std::cout << "Validacion reservada: " << kValidationNames.size()
                  << " vistas; RMS ponderado por esquinas=" << std::sqrt(val_squares / val_count) << " px\n";
        std::cout << "Matriz intrinseca K:\n" << camera_matrix << '\n';
        std::cout << "Distorsion [k1,k2,p1,p2,k3,...]: " << distortion << '\n';
        std::cout << "CSV de esquinas: " << residual_file << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
