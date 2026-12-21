#include <open3d/Open3D.h>

#include <Eigen/Geometry>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 34;
constexpr int kColumns = 26;
constexpr double kPi = 3.14159265358979323846;
constexpr double kVoxelSize = 0.035;
constexpr double kNormalRadius = 0.085;
const Eigen::Vector3d kSourceColor(0.10, 0.48, 0.88);
const Eigen::Vector3d kTargetColor(0.96, 0.56, 0.14);

struct Captures {
    open3d::geometry::PointCloud source;
    open3d::geometry::PointCloud target;
    Eigen::Matrix4d target_to_source = Eigen::Matrix4d::Identity();
};

Captures CreateCaptures() {
    Captures captures;
    std::vector<Eigen::Vector3d> source_points;
    std::vector<Eigen::Vector3d> shared_points;
    std::vector<int> shared_ids;
    for (int row = 0; row < kRows; ++row) {
        const double x = -0.48 + row * 0.029 + 0.003 * std::sin(row * 1.7);
        for (int column = 0; column < kColumns; ++column) {
            const double y = -0.34 + column * 0.027 +
                             0.002 * std::cos(column * 2.1 + row * 0.7);
            const double z =
                    0.07 * std::sin(4.3 * x + 1.2 * y) +
                    0.045 * std::cos(5.1 * y - 0.8 * x) +
                    0.12 * std::exp(-((x - 0.14) * (x - 0.14) +
                                      (y + 0.08) * (y + 0.08)) /
                                    0.015) +
                    0.07 * std::exp(-((x + 0.26) * (x + 0.26) +
                                     (y - 0.18) * (y - 0.18)) /
                                   0.009);
            source_points.emplace_back(x, y, z);
            if (x > -0.38 && y < 0.29) {
                shared_points.emplace_back(x, y, z);
                shared_ids.push_back(row * kColumns + column);
            }
        }
    }
    captures.source.points_ = source_points;

    const double radians = kPi / 180.0;
    const Eigen::Matrix3d rotation =
            Eigen::AngleAxisd(22.0 * radians, Eigen::Vector3d::UnitZ())
                    .toRotationMatrix() *
            Eigen::AngleAxisd(18.0 * radians, Eigen::Vector3d::UnitY())
                    .toRotationMatrix() *
            Eigen::AngleAxisd(-13.0 * radians, Eigen::Vector3d::UnitX())
                    .toRotationMatrix();
    const Eigen::Vector3d translation(0.32, -0.17, 0.23);
    for (size_t index = 0; index < shared_points.size(); ++index) {
        const double identity = static_cast<double>(shared_ids[index]);
        const Eigen::Vector3d noise(
                0.00025 * std::sin(identity * 0.71),
                0.00025 * std::cos(identity * 1.13),
                0.00025 * std::sin(identity * 0.37 + 0.9));
        captures.target.points_.push_back(
                rotation * (shared_points[index] + noise) + translation);
    }
    for (int row = 0; row < 10; ++row) {
        for (int column = 0; column < 7; ++column) {
            const double x = -0.40 + row * 0.04;
            const double y = 0.38 + column * 0.035;
            const double z = 0.08 + 0.05 * std::sin(row * 0.8) *
                                             std::cos(column * 0.7);
            captures.target.points_.push_back(
                    rotation * Eigen::Vector3d(x, y, z) + translation);
        }
    }
    captures.source.colors_.assign(captures.source.points_.size(), kSourceColor);
    captures.target.colors_.assign(captures.target.points_.size(), kTargetColor);
    captures.target_to_source.block<3, 3>(0, 0) = rotation.transpose();
    captures.target_to_source.block<3, 1>(0, 3) = -rotation.transpose() * translation;
    return captures;
}

void WriteMetrics(const std::filesystem::path& output,
                  size_t source_count,
                  size_t target_count,
                  size_t fused_count,
                  size_t reduced_count,
                  size_t vertex_count,
                  size_t triangle_count) {
    std::ofstream file(output);
    if (!file) throw std::runtime_error("No se pudo escribir el CSV de métricas.");
    file << "elemento,cantidad\n"
         << "captura_a," << source_count << '\n'
         << "captura_b_registrada," << target_count << '\n'
         << "fusion_por_acumulacion," << fused_count << '\n'
         << "fusion_voxel_035_m," << reduced_count << '\n'
         << "vertices_malla_bpa," << vertex_count << '\n'
         << "triangulos_malla_bpa," << triangle_count << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output = "salidas-fusion-cpp";
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--salida" && index + 1 < argc) {
                output = argv[++index];
            } else if (argument == "--ayuda" || argument == "-h") {
                std::cout << "Uso: 3_fusionar_capturas_y_reconstruir_superficie "
                             "[--salida DIRECTORIO]\n";
                return 0;
            } else {
                throw std::runtime_error("Argumento no reconocido: " + argument);
            }
        }
        std::filesystem::create_directories(output);
        Captures captures = CreateCaptures();
        captures.target.Transform(captures.target_to_source);
        open3d::geometry::PointCloud fused = captures.source;
        fused += captures.target;
        auto reduced = fused.VoxelDownSample(kVoxelSize);
        if (!reduced || reduced->points_.empty()) {
            throw std::runtime_error("La voxelización no produjo puntos.");
        }
        reduced->EstimateNormals(
                open3d::geometry::KDTreeSearchParamHybrid(kNormalRadius, 40));
        reduced->OrientNormalsToAlignWithDirection(Eigen::Vector3d(0, 0, 1));
        auto mesh = open3d::geometry::TriangleMesh::CreateFromPointCloudBallPivoting(
                *reduced, std::vector<double>{0.045, 0.065, 0.09});
        mesh->ComputeVertexNormals();

        open3d::io::WritePointCloud(output / "3_captura_a.ply", captures.source, true);
        open3d::io::WritePointCloud(output / "3_captura_b_registrada.ply", captures.target, true);
        open3d::io::WritePointCloud(output / "3_nube_fusionada.ply", fused, true);
        open3d::io::WritePointCloud(output / "3_nube_fusionada_voxel.ply", *reduced, true);
        open3d::io::WriteTriangleMesh(output / "3_malla_ball_pivoting.ply", *mesh, true);
        WriteMetrics(output / "3_metricas_fusion.csv",
                     captures.source.points_.size(), captures.target.points_.size(),
                     fused.points_.size(), reduced->points_.size(),
                     mesh->vertices_.size(), mesh->triangles_.size());

        std::cout << "Captura A: " << captures.source.points_.size() << " puntos\n"
                  << "Captura B registrada: " << captures.target.points_.size() << " puntos\n"
                  << "Acumulación: " << fused.points_.size()
                  << " puntos; voxelización: " << reduced->points_.size() << '\n'
                  << "Malla BPA: " << mesh->vertices_.size() << " vértices, "
                  << mesh->triangles_.size() << " triángulos\n"
                  << "Salidas: " << output << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
