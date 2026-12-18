#include <open3d/Open3D.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kLatitudeSteps = 10;
constexpr int kLongitudeSteps = 20;
constexpr double kPi = 3.14159265358979323846;

open3d::geometry::PointCloud CreateSampleCloud() {
    open3d::geometry::PointCloud cloud;
    cloud.points_.emplace_back(0.0, 0.0, -1.0);

    for (int latitude_index = 1; latitude_index < kLatitudeSteps;
         ++latitude_index) {
        const double latitude =
                -kPi / 2.0 + kPi * latitude_index / kLatitudeSteps;
        for (int longitude_index = 0; longitude_index < kLongitudeSteps;
             ++longitude_index) {
            const double longitude =
                    2.0 * kPi * longitude_index / kLongitudeSteps;
            cloud.points_.emplace_back(std::cos(latitude) * std::cos(longitude),
                                       std::cos(latitude) * std::sin(longitude),
                                       std::sin(latitude));
        }
    }
    cloud.points_.emplace_back(0.0, 0.0, 1.0);

    for (const auto& point : cloud.points_) {
        cloud.normals_.push_back(point);
        cloud.colors_.emplace_back((point.x() + 1.0) / 2.0,
                                   (point.y() + 1.0) / 2.0,
                                   (point.z() + 1.0) / 2.0);
    }
    return cloud;
}

double MaxVectorError(const std::vector<Eigen::Vector3d>& expected,
                      const std::vector<Eigen::Vector3d>& actual) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("Las dimensiones de los atributos no coinciden");
    }
    double maximum = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        maximum = std::max(maximum, (expected[i] - actual[i]).norm());
    }
    return maximum;
}

void InspectCloud(const std::string& label,
                  const open3d::geometry::PointCloud& cloud) {
    std::cout << label << ": puntos=" << cloud.points_.size()
              << ", colores=" << cloud.HasColors()
              << ", normales=" << cloud.HasNormals() << '\n';
    if (!cloud.points_.empty()) {
        const auto bounds = cloud.GetAxisAlignedBoundingBox();
        std::cout << "  límites XYZ: mínimo=" << bounds.min_bound_.transpose()
                  << ", máximo=" << bounds.max_bound_.transpose() << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output_dir = "salidas";
        bool visualize = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--visualizar") {
                visualize = true;
            } else if (argument == "--salida" && i + 1 < argc) {
                output_dir = argv[++i];
            } else {
                throw std::invalid_argument(
                        "Uso: inspeccionar_nube [--salida CARPETA] [--visualizar]");
            }
        }
        std::filesystem::create_directories(output_dir);

        const auto original = CreateSampleCloud();
        const auto ply_path = output_dir / "1_nube_con_atributos.ply";
        const auto xyz_path = output_dir / "1_nube_solo_coordenadas.xyz";
        if (!open3d::io::WritePointCloud(ply_path.string(), original, true)) {
            throw std::runtime_error("No se pudo escribir el archivo PLY");
        }
        if (!open3d::io::WritePointCloud(xyz_path.string(), original, true)) {
            throw std::runtime_error("No se pudo escribir el archivo XYZ");
        }

        open3d::geometry::PointCloud ply_cloud;
        open3d::geometry::PointCloud xyz_cloud;
        if (!open3d::io::ReadPointCloud(ply_path.string(), ply_cloud)) {
            throw std::runtime_error("No se pudo volver a leer el archivo PLY");
        }
        if (!open3d::io::ReadPointCloud(xyz_path.string(), xyz_cloud)) {
            throw std::runtime_error("No se pudo volver a leer el archivo XYZ");
        }
        InspectCloud("Original", original);
        InspectCloud("PLY recargado", ply_cloud);
        InspectCloud("XYZ recargado", xyz_cloud);

        if (ply_cloud.points_.size() != original.points_.size() ||
            !ply_cloud.HasColors() || !ply_cloud.HasNormals()) {
            throw std::runtime_error(
                    "PLY no conservó la cantidad de puntos y sus atributos");
        }
        if (xyz_cloud.points_.size() != original.points_.size() ||
            xyz_cloud.HasColors() || xyz_cloud.HasNormals()) {
            throw std::runtime_error(
                    "XYZ no produjo solo coordenadas como se esperaba");
        }

        const double point_error =
                MaxVectorError(original.points_, ply_cloud.points_);
        const double xyz_point_error =
                MaxVectorError(original.points_, xyz_cloud.points_);
        const double color_error =
                MaxVectorError(original.colors_, ply_cloud.colors_);
        const double normal_error =
                MaxVectorError(original.normals_, ply_cloud.normals_);
        std::cout << "Errores máximos tras recargar PLY: puntos=" << point_error
                  << ", colores=" << color_error
                  << ", normales=" << normal_error << '\n';
        std::cout << "Error máximo de coordenadas tras recargar XYZ: "
                  << xyz_point_error << '\n';
        if (point_error > 1e-6 || xyz_point_error > 1e-6 ||
            color_error > 1.0 / 255.0 + 1e-6 || normal_error > 1e-6) {
            throw std::runtime_error(
                    "Los atributos PLY superaron la tolerancia esperada");
        }

        std::cout << "Archivos escritos en: "
                  << std::filesystem::absolute(output_dir) << '\n';
        if (visualize) {
            auto cloud = std::make_shared<open3d::geometry::PointCloud>(
                    std::move(ply_cloud));
            open3d::visualization::DrawGeometries(
                    {cloud}, "Nube sintética: color y normales", 1280, 720, 50,
                    50, true);
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
