#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
constexpr int kSeed = 20261217;
constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr int kOutlierCount = 12;
constexpr double kNoiseSigma = 0.45;
constexpr double kRansacThreshold = 2.0;

struct Metrics {
    double rotation_error_deg;
    double translation_error_units;
    double rmse_observations_px;
    double rmse_correct_px;
    double rmse_inliers_px;
    int inliers;
};

std::vector<cv::Point3f> object_points() {
    std::set<std::tuple<float, float, float>> unique;
    for (int iy = 0; iy < 5; ++iy)
        for (int ix = 0; ix < 6; ++ix)
            unique.emplace(1.2F * ix / 5.0F, 0.8F * iy / 4.0F, 0.0F);
    for (int iz = 0; iz < 4; ++iz)
        for (int ix = 0; ix < 6; ++ix)
            unique.emplace(1.2F * ix / 5.0F, 0.0F, 0.6F * iz / 3.0F);
    for (int iz = 0; iz < 4; ++iz)
        for (int iy = 0; iy < 5; ++iy)
            unique.emplace(0.0F, 0.8F * iy / 4.0F, 0.6F * iz / 3.0F);
    std::vector<cv::Point3f> points;
    for (const auto& [x, y, z] : unique) points.emplace_back(x, y, z);
    return points;
}

void load_calibration(const fs::path& path, cv::Mat& camera, cv::Mat& distortion) {
    cv::FileStorage storage(path.string(), cv::FileStorage::READ);
    if (!storage.isOpened()) throw std::runtime_error("No se pudo abrir la calibracion 5.3: " + path.string());
    storage["camera_matrix"] >> camera;
    storage["distortion_coefficients"] >> distortion;
    int width = 0, height = 0;
    storage["image_width"] >> width;
    storage["image_height"] >> height;
    if (camera.empty() || distortion.empty()) throw std::runtime_error("El YAML no contiene K y D");
    if (width != kWidth || height != kHeight) throw std::runtime_error("La escena requiere una calibracion de 640x480");
}

double rotation_error_degrees(const cv::Mat& estimated, const cv::Mat& truth) {
    cv::Mat r_est, r_true;
    cv::Rodrigues(estimated, r_est);
    cv::Rodrigues(truth, r_true);
    const cv::Mat delta = r_est * r_true.t();
    const double cosine = std::clamp((cv::trace(delta)[0] - 1.0) / 2.0, -1.0, 1.0);
    return std::acos(cosine) * 180.0 / CV_PI;
}

Metrics measure(const cv::Mat& rvec, const cv::Mat& tvec, const cv::Mat& true_rvec,
                const cv::Mat& true_tvec, const std::vector<cv::Point3f>& object,
                const std::vector<cv::Point2f>& observed, const std::vector<int>& correct,
                const std::vector<int>& inliers, const cv::Mat& camera, const cv::Mat& distortion) {
    std::vector<cv::Point2f> projected;
    cv::projectPoints(object, rvec, tvec, camera, distortion, projected);
    double all_squared = 0.0, correct_squared = 0.0, inlier_squared = 0.0;
    std::set<int> inlier_set(inliers.begin(), inliers.end());
    int n_inliers = 0;
    for (size_t i = 0; i < observed.size(); ++i) {
        const double error = cv::norm(observed[i] - projected[i]);
        all_squared += error * error;
        if (std::find(correct.begin(), correct.end(), static_cast<int>(i)) != correct.end())
            correct_squared += error * error;
        if (inlier_set.count(static_cast<int>(i))) {
            inlier_squared += error * error;
            ++n_inliers;
        }
    }
    const cv::Mat dt = tvec.reshape(1, 3) - true_tvec.reshape(1, 3);
    const double translation_error = cv::norm(dt);
    return {rotation_error_degrees(rvec, true_rvec), translation_error,
            std::sqrt(all_squared / observed.size()),
            std::sqrt(correct_squared / correct.size()),
            n_inliers ? std::sqrt(inlier_squared / n_inliers) : 0.0, n_inliers};
}

void write_metrics(const fs::path& path, const Metrics& pnp, const Metrics& robust) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo escribir " + path.string());
    out << "metodo,error_rotacion_grados,error_traslacion_unidades,rmse_observaciones_px,"
           "rmse_correspondencias_correctas_px,rmse_inliers_px,inliers\n";
    out << std::fixed << std::setprecision(9)
        << "PnP," << pnp.rotation_error_deg << ',' << pnp.translation_error_units << ','
        << pnp.rmse_observations_px << ',' << pnp.rmse_correct_px << ",,\n"
        << "PnP-RANSAC-refinado," << robust.rotation_error_deg << ',' << robust.translation_error_units << ','
        << robust.rmse_observations_px << ',' << robust.rmse_correct_px << ','
        << robust.rmse_inliers_px << ',' << robust.inliers << '\n';
}

void write_poses(const fs::path& path, const cv::Mat& truth_rvec, const cv::Mat& truth_tvec,
                 const cv::Mat& pnp_rvec, const cv::Mat& pnp_tvec,
                 const cv::Mat& robust_rvec, const cv::Mat& robust_tvec) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo escribir " + path.string());
    out << "metodo,rvec_x_rad,rvec_y_rad,rvec_z_rad,tvec_x_unidades,tvec_y_unidades,tvec_z_unidades\n";
    out << std::fixed << std::setprecision(9);
    for (const auto& entry : std::vector<std::pair<std::string, std::pair<cv::Mat, cv::Mat>>>{
             {"ground_truth", {truth_rvec, truth_tvec}}, {"PnP", {pnp_rvec, pnp_tvec}},
             {"PnP-RANSAC-refinado", {robust_rvec, robust_tvec}}}) {
        cv::Mat r = entry.second.first.reshape(1, 3), t = entry.second.second.reshape(1, 3);
        out << entry.first << ',' << r.at<double>(0) << ',' << r.at<double>(1) << ',' << r.at<double>(2) << ','
            << t.at<double>(0) << ',' << t.at<double>(1) << ',' << t.at<double>(2) << '\n';
    }
}

void write_correspondences(const fs::path& path, const std::vector<cv::Point3f>& object,
                           const std::vector<cv::Point2f>& ideal, const std::vector<cv::Point2f>& observed,
                           const std::vector<cv::Point2f>& pnp_projected,
                           const std::vector<cv::Point2f>& robust_projected,
                           const std::set<int>& outliers, const std::vector<int>& inliers) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo escribir " + path.string());
    out << "punto,X_objeto,Y_objeto,Z_objeto,u_ideal_px,v_ideal_px,u_observado_px,v_observado_px,"
           "outlier_inyectado,inlier_ransac,error_pnp_px,error_ransac_px\n";
    out << std::fixed << std::setprecision(6);
    std::set<int> inlier_set(inliers.begin(), inliers.end());
    for (size_t i = 0; i < object.size(); ++i)
        out << i << ',' << object[i].x << ',' << object[i].y << ',' << object[i].z << ','
            << ideal[i].x << ',' << ideal[i].y << ',' << observed[i].x << ',' << observed[i].y << ','
            << outliers.count(static_cast<int>(i)) << ',' << inlier_set.count(static_cast<int>(i)) << ','
            << cv::norm(observed[i] - pnp_projected[i]) << ','
            << cv::norm(observed[i] - robust_projected[i]) << '\n';
}

void run(const fs::path& calibration, const fs::path& output) {
    fs::create_directories(output);
    cv::Mat camera, distortion;
    load_calibration(calibration, camera, distortion);
    const auto object = object_points();
    cv::Mat true_rvec = (cv::Mat_<double>(3, 1) << 0.12, -0.16, 0.06);
    cv::Mat true_tvec = (cv::Mat_<double>(3, 1) << -0.60, -0.40, 3.80);
    std::vector<cv::Point2f> ideal;
    cv::projectPoints(object, true_rvec, true_tvec, camera, distortion, ideal);

    std::mt19937 generator(kSeed);
    std::normal_distribution<double> noise(0.0, kNoiseSigma);
    std::uniform_real_distribution<float> random_x(12.0F, kWidth - 12.0F);
    std::uniform_real_distribution<float> random_y(12.0F, kHeight - 12.0F);
    std::vector<cv::Point2f> observed = ideal;
    for (auto& point : observed) {
        point.x += static_cast<float>(noise(generator));
        point.y += static_cast<float>(noise(generator));
    }
    std::vector<int> order(object.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), generator);
    std::set<int> outliers(order.begin(), order.begin() + kOutlierCount);
    for (int i : outliers) observed[i] = {random_x(generator), random_y(generator)};
    std::vector<int> correct;
    for (size_t i = 0; i < object.size(); ++i)
        if (!outliers.count(static_cast<int>(i))) correct.push_back(static_cast<int>(i));

    cv::Mat pnp_rvec, pnp_tvec, robust_rvec, robust_tvec;
    if (!cv::solvePnP(object, observed, camera, distortion, pnp_rvec, pnp_tvec, false, cv::SOLVEPNP_EPNP))
        throw std::runtime_error("solvePnP no obtuvo pose");
    std::vector<int> inliers;
    cv::setRNGSeed(kSeed);
    if (!cv::solvePnPRansac(object, observed, camera, distortion, robust_rvec, robust_tvec, false,
                            300, kRansacThreshold, 0.999, inliers, cv::SOLVEPNP_EPNP) || inliers.size() < 30)
        throw std::runtime_error("solvePnPRansac no encontro suficientes inliers");
    std::vector<cv::Point3f> inlier_object;
    std::vector<cv::Point2f> inlier_image;
    for (int i : inliers) {
        inlier_object.push_back(object[i]);
        inlier_image.push_back(observed[i]);
    }
    if (!cv::solvePnP(inlier_object, inlier_image, camera, distortion, robust_rvec, robust_tvec,
                      true, cv::SOLVEPNP_ITERATIVE))
        throw std::runtime_error("Fallo el refinamiento de la pose robusta");
    const Metrics pnp = measure(pnp_rvec, pnp_tvec, true_rvec, true_tvec, object, observed,
                                correct, {}, camera, distortion);
    const Metrics robust = measure(robust_rvec, robust_tvec, true_rvec, true_tvec, object, observed,
                                   correct, inliers, camera, distortion);
    if (robust.rotation_error_deg >= 2.0 || robust.translation_error_units >= 0.12 ||
        robust.rotation_error_deg >= pnp.rotation_error_deg)
        throw std::runtime_error("La pose robusta quedo fuera de la tolerancia de la escena controlada");

    std::vector<cv::Point2f> pnp_projected, robust_projected;
    cv::projectPoints(object, pnp_rvec, pnp_tvec, camera, distortion, pnp_projected);
    cv::projectPoints(object, robust_rvec, robust_tvec, camera, distortion, robust_projected);
    write_metrics(output / "4_metricas_pose.csv", pnp, robust);
    write_poses(output / "4_pose_estimada.csv", true_rvec, true_tvec, pnp_rvec, pnp_tvec, robust_rvec, robust_tvec);
    write_correspondences(output / "4_correspondencias_y_reproyeccion.csv", object, ideal, observed,
                          pnp_projected, robust_projected, outliers, inliers);
    std::cout << "OpenCV " << CV_VERSION << "; " << object.size() << " correspondencias; "
              << kOutlierCount << " outliers inyectados\n"
              << "PnP: rotacion=" << pnp.rotation_error_deg << " grados; traslacion="
              << pnp.translation_error_units << "; RMSE pares correctos=" << pnp.rmse_correct_px << " px\n"
              << "PnP-RANSAC refinado: " << robust.inliers << " inliers; rotacion="
              << robust.rotation_error_deg << " grados; traslacion=" << robust.translation_error_units
              << "; RMSE pares correctos=" << robust.rmse_correct_px << " px\n"
              << "Resultados en " << output << '\n';
}

int main(int argc, char** argv) {
    try {
        const fs::path source = fs::path(__FILE__).parent_path();
        const fs::path candidate_root = source.parent_path().parent_path();
        const fs::path public_assets = candidate_root / "assets" / "09_transformaciones_geometricas";
        const bool published_layout = fs::exists(public_assets / "3_calibracion.yaml");
        const fs::path local_theme = candidate_root.parent_path();
        const fs::path default_calibration = published_layout
            ? public_assets / "3_calibracion.yaml"
            : local_theme / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones" / "3_calibracion.yaml";
        const fs::path default_output = published_layout
            ? public_assets
            : local_theme / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones";
        const fs::path calibration = argc > 1 ? argv[1] : default_calibration;
        const fs::path output = argc > 2 ? argv[2] : default_output;
        run(calibration, output);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
