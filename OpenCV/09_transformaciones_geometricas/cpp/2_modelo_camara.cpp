#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr double kFx = 700.0;
constexpr double kFy = 720.0;
constexpr double kCx = 320.0;
constexpr double kCy = 240.0;
constexpr double kPi = 3.14159265358979323846;

cv::Matx33d intrinsic_matrix() {
    return {kFx, 0.0, kCx,
            0.0, kFy, kCy,
            0.0, 0.0, 1.0};
}

cv::Point3d project_manual(const cv::Point3d& world, const cv::Matx33d& rotation,
                           const cv::Vec3d& translation, cv::Point2d& pixel) {
    const cv::Vec3d camera_vec = rotation * cv::Vec3d(world.x, world.y, world.z) + translation;
    if (camera_vec[2] <= 0.0) throw std::runtime_error("El punto debe quedar delante de la cámara (Z_c > 0).");
    const double x = camera_vec[0] / camera_vec[2];
    const double y = camera_vec[1] / camera_vec[2];
    pixel = {kFx * x + kCx, kFy * y + kCy};
    return {camera_vec[0], camera_vec[1], camera_vec[2]};
}

cv::Point3d world_from_camera(const cv::Point3d& camera, const cv::Matx33d& rotation,
                              const cv::Vec3d& translation) {
    const cv::Vec3d centered(camera.x - translation[0], camera.y - translation[1], camera.z - translation[2]);
    const cv::Vec3d world = rotation.t() * centered;
    return {world[0], world[1], world[2]};
}

void write_csv(const std::vector<std::string>& labels, const std::vector<cv::Point3d>& world_points,
               const std::vector<cv::Point3d>& camera_points, const std::vector<cv::Point2d>& manual_pixels,
               const std::vector<cv::Point2d>& opencv_pixels, const fs::path& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << "punto,X_mundo,Y_mundo,Z_mundo,X_camara,Y_camara,Z_camara,u_manual_px,v_manual_px,u_opencv_px,v_opencv_px,error_manual_opencv_px\n";
    out << std::fixed << std::setprecision(10);
    for (size_t i = 0; i < labels.size(); ++i) {
        const double error = cv::norm(manual_pixels[i] - opencv_pixels[i]);
        out << labels[i] << ','
            << world_points[i].x << ',' << world_points[i].y << ',' << world_points[i].z << ','
            << camera_points[i].x << ',' << camera_points[i].y << ',' << camera_points[i].z << ','
            << manual_pixels[i].x << ',' << manual_pixels[i].y << ','
            << opencv_pixels[i].x << ',' << opencv_pixels[i].y << ','
            << std::scientific << std::setprecision(12) << error << std::fixed << std::setprecision(10) << '\n';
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

        const cv::Vec3d rvec(0.0, 15.0 * kPi / 180.0, 0.0);
        const cv::Vec3d translation(0.1, -0.05, 0.2);
        cv::Mat rotation_mat;
        cv::Rodrigues(rvec, rotation_mat);
        const cv::Matx33d rotation(rotation_mat);
        const cv::Matx33d camera_matrix = intrinsic_matrix();

        const cv::Point3d world_initial(0.5, 0.5, 4.0);
        cv::Point2d initial_pixel;
        const cv::Point3d camera_initial = project_manual(world_initial, rotation, translation, initial_pixel);
        const cv::Vec3d ray((initial_pixel.x - kCx) / kFx, (initial_pixel.y - kCy) / kFy, 1.0);
        const cv::Point3d camera_a(ray[0] * camera_initial.z, ray[1] * camera_initial.z, camera_initial.z);
        const cv::Point3d camera_b(ray[0] * (2.0 * camera_initial.z), ray[1] * (2.0 * camera_initial.z), 2.0 * camera_initial.z);
        const std::vector<cv::Point3d> camera_points = {camera_a, camera_b};
        const std::vector<cv::Point3d> world_points = {
            world_from_camera(camera_a, rotation, translation),
            world_from_camera(camera_b, rotation, translation)
        };

        std::vector<cv::Point2d> manual_pixels;
        for (const auto& world : world_points) {
            cv::Point2d pixel;
            project_manual(world, rotation, translation, pixel);
            manual_pixels.push_back(pixel);
        }
        std::vector<cv::Point2d> opencv_pixels;
        cv::projectPoints(world_points, rvec, translation, camera_matrix, cv::Mat::zeros(1, 5, CV_64F), opencv_pixels);

        const double max_error = std::max(cv::norm(manual_pixels[0] - opencv_pixels[0]),
                                          cv::norm(manual_pixels[1] - opencv_pixels[1]));
        const double same_ray_error = cv::norm(opencv_pixels[0] - opencv_pixels[1]);
        if (max_error > 1e-8 || same_ray_error > 1e-8) {
            throw std::runtime_error("Falló la comprobación de proyección/retroproyección.");
        }

        write_csv({"P", "2P_en_rayo"}, world_points, camera_points, manual_pixels, opencv_pixels,
                  output_dir / "2_proyeccion_puntos.csv");
        std::cout << "Frame: +X derecha, +Y abajo, +Z adelante\n";
        std::cout << "K:\n" << cv::Mat(camera_matrix) << '\n';
        std::cout << "Rotación alrededor de Y: 15 deg; t=(0.1,-0.05,0.2)\n";
        std::cout << "Píxel compartido: (" << std::fixed << std::setprecision(6)
                  << opencv_pixels[0].x << ", " << opencv_pixels[0].y << ") px\n";
        std::cout << "Profundidades sobre el mismo rayo: " << camera_points[0].z << " y " << camera_points[1].z << '\n';
        std::cout << "Diferencia máxima manual/OpenCV: " << std::scientific << max_error << " px\n";
        std::cout << "Diferencia entre proyecciones del rayo: " << same_ray_error << " px\n";
        std::cout << "Filas CSV: 2; " << (output_dir / "2_proyeccion_puntos.csv") << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
