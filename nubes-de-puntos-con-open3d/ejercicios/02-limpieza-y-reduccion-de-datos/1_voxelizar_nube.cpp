#include <open3d/Open3D.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr std::array<double, 3> kVoxelSizes = {0.02, 0.05, 0.10};
using PointKey = std::tuple<int, int, int>;
using Color = Eigen::Vector3d;

open3d::geometry::PointCloud CreateSampleCloud() {
    std::map<PointKey, Color> colors_by_point;
    const Color ground_color(0.60, 0.67, 0.72);
    for (int x_cm = -50; x_cm <= 50; x_cm += 2) {
        for (int y_cm = -30; y_cm <= 30; y_cm += 2) {
            colors_by_point[{x_cm, y_cm, 0}] = ground_color;
        }
    }

    struct Feature {
        int center_x_cm;
        int width_cm;
        Color color;
    };
    const std::array<Feature, 3> features = {
            Feature{-30, 2, Color(0.90, 0.22, 0.20)},
            Feature{0, 6, Color(0.98, 0.62, 0.12)},
            Feature{30, 12, Color(0.20, 0.48, 0.88)}};
    constexpr int kDepthCm = 8;
    constexpr int kHeightCm = 16;
    for (const auto& feature : features) {
        const int x_min = feature.center_x_cm - feature.width_cm / 2;
        const int x_max = feature.center_x_cm + feature.width_cm / 2;
        const int y_min = -kDepthCm / 2;
        const int y_max = kDepthCm / 2;

        // Cara superior y cuatro laterales, desde 1 cm sobre el suelo.
        for (int x_cm = x_min; x_cm <= x_max; ++x_cm) {
            for (int y_cm = y_min; y_cm <= y_max; ++y_cm) {
                colors_by_point[{x_cm, y_cm, kHeightCm}] = feature.color;
            }
        }
        for (int z_cm = 1; z_cm <= kHeightCm; ++z_cm) {
            for (int y_cm = y_min; y_cm <= y_max; ++y_cm) {
                colors_by_point[{x_min, y_cm, z_cm}] = feature.color;
                colors_by_point[{x_max, y_cm, z_cm}] = feature.color;
            }
            for (int x_cm = x_min; x_cm <= x_max; ++x_cm) {
                colors_by_point[{x_cm, y_min, z_cm}] = feature.color;
                colors_by_point[{x_cm, y_max, z_cm}] = feature.color;
            }
        }
    }

    open3d::geometry::PointCloud cloud;
    for (const auto& [key, color] : colors_by_point) {
        const auto [x_cm, y_cm, z_cm] = key;
        cloud.points_.emplace_back(x_cm / 100.0, y_cm / 100.0, z_cm / 100.0);
        cloud.colors_.push_back(color);
    }
    return cloud;
}

std::string VoxelLabel(double voxel_size) {
    std::ostringstream label;
    label << std::fixed << std::setprecision(2) << voxel_size;
    return label.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output_dir = "salidas";
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--salida" && i + 1 < argc) {
                output_dir = argv[++i];
            } else {
                throw std::invalid_argument(
                        "Uso: voxelizar_nube [--salida CARPETA]");
            }
        }
        std::filesystem::create_directories(output_dir);

        const auto original = CreateSampleCloud();
        const auto original_path = output_dir / "1_nube_original.ply";
        if (!open3d::io::WritePointCloud(original_path.string(), original, true)) {
            throw std::runtime_error("No se pudo escribir la nube original");
        }

        const auto metrics_path = output_dir / "1_metricas_voxel.csv";
        std::ofstream metrics_file(metrics_path);
        if (!metrics_file) {
            throw std::runtime_error("No se pudo escribir el CSV de métricas");
        }
        metrics_file << "voxel_size_m,puntos,retencion_pct,reduccion_pct\n";
        const double original_count =
                static_cast<double>(original.points_.size());
        std::cout << "Original: " << original.points_.size() << " puntos\n";
        for (double voxel_size : kVoxelSizes) {
            auto reduced = original.VoxelDownSample(voxel_size);
            const auto output_path = output_dir /
                    ("1_nube_voxel_s" + VoxelLabel(voxel_size) + "m.ply");
            if (!open3d::io::WritePointCloud(output_path.string(), *reduced, true)) {
                throw std::runtime_error("No se pudo escribir " + output_path.string());
            }
            const double count = static_cast<double>(reduced->points_.size());
            const double retention = 100.0 * count / original_count;
            const double reduction = 100.0 - retention;
            metrics_file << std::fixed << std::setprecision(2) << voxel_size << ','
                         << reduced->points_.size() << ',' << std::setprecision(4)
                         << retention << ',' << reduction << '\n';
            std::cout << "voxel=" << std::fixed << std::setprecision(2)
                      << voxel_size << " m: " << reduced->points_.size()
                      << " puntos; retención=" << std::setprecision(2) << retention
                      << " %; reducción=" << reduction << " %\n";
        }
        std::cout << "Métricas: " << std::filesystem::absolute(metrics_path) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
