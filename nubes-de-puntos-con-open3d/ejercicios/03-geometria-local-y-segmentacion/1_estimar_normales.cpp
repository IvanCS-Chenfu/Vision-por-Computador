#include <open3d/Open3D.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::array<double, 3> kRadii = {0.05, 0.10, 0.20};
constexpr size_t kMaxNeighbors = 60;
constexpr double kPi = 3.14159265358979323846;
constexpr std::array<const char*, 5> kRegionNames = {
        "suelo_denso", "suelo_disperse", "pared", "banda_arista", "total"};
const Eigen::Vector3d kCamera(1.0, -1.0, 1.0);

struct SampleSet {
    open3d::geometry::PointCloud cloud;
    std::vector<Eigen::Vector3d> truth_normals;
    std::vector<int> regions;
};

SampleSet CreateCornerCloud() {
    SampleSet data;
    const auto add_point = [&](double x, double y, double z,
                               const Eigen::Vector3d& normal, int region) {
        data.cloud.points_.emplace_back(x, y, z);
        data.truth_normals.push_back(normal);
        data.regions.push_back(region);
    };

    // Suelo de muestreo denso, paso 2 cm.
    for (int x_cm = -40; x_cm <= -2; x_cm += 2) {
        const int ix = (x_cm + 40) / 2;
        for (int y_cm = -50; y_cm <= 0; y_cm += 2) {
            const int iy = (y_cm + 50) / 2;
            const double z = 0.0015 * std::sin(ix * 1.7 + iy * 0.9);
            add_point(x_cm / 100.0, y_cm / 100.0, z,
                      Eigen::Vector3d(0.0, 0.0, 1.0), 0);
        }
    }

    // Continuación del suelo, paso 4 cm para representar menor densidad.
    for (int x_cm = -40; x_cm <= -4; x_cm += 4) {
        const int ix = (x_cm + 40) / 4;
        for (int y_cm = 4; y_cm <= 50; y_cm += 4) {
            const int iy = (y_cm - 4) / 4;
            const double z = 0.0015 * std::sin(ix * 1.7 + iy * 0.9 + 0.4);
            add_point(x_cm / 100.0, y_cm / 100.0, z,
                      Eigen::Vector3d(0.0, 0.0, 1.0), 1);
        }
    }

    // Pared vertical, paso 2 cm; su normal verdadera apunta hacia +X.
    for (int y_cm = -50; y_cm <= 50; y_cm += 2) {
        const int iy = (y_cm + 50) / 2;
        for (int z_cm = 2; z_cm <= 50; z_cm += 2) {
            const int iz = (z_cm - 2) / 2;
            const double x = 0.0015 * std::sin(iy * 0.7 + iz * 0.4);
            add_point(x, y_cm / 100.0, z_cm / 100.0,
                      Eigen::Vector3d(1.0, 0.0, 0.0), 2);
        }
    }
    return data;
}

open3d::geometry::PointCloud ColorByNormal(
        const open3d::geometry::PointCloud& cloud) {
    open3d::geometry::PointCloud result = cloud;
    result.colors_.clear();
    result.colors_.reserve(cloud.normals_.size());
    for (const auto& normal : cloud.normals_) {
        Eigen::Vector3d color = normal.cwiseAbs();
        if (color.norm() < 1e-8) {
            color = Eigen::Vector3d(0.45, 0.45, 0.45);
        }
        result.colors_.push_back(color);
    }
    return result;
}

bool IsValidNormal(const Eigen::Vector3d& normal) {
    return normal.allFinite() && normal.norm() > 1e-8;
}

double Quantile(std::vector<double> values, double q) {
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(values.begin(), values.end());
    const double position = q * static_cast<double>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

struct MetricRow {
    double radius;
    std::string region;
    size_t points;
    size_t valid;
    double mean;
    double median;
    double p90;
};

std::vector<MetricRow> CalculateMetrics(const SampleSet& data, double radius,
                                        const open3d::geometry::PointCloud& cloud) {
    std::vector<MetricRow> rows;
    const size_t count = data.cloud.points_.size();
    const double edge_squared = 0.08 * 0.08;
    for (size_t region_index = 0; region_index < kRegionNames.size();
         ++region_index) {
        std::vector<double> errors;
        size_t selected = 0;
        for (size_t index = 0; index < count; ++index) {
            const auto& point = data.cloud.points_[index];
            const bool edge_band = point.x() * point.x() +
                                           point.z() * point.z() <=
                                   edge_squared;
            const bool in_region =
                    region_index < 3
                            ? data.regions[index] ==
                                      static_cast<int>(region_index)
                            : (region_index == 3 ? edge_band : true);
            if (!in_region) {
                continue;
            }
            ++selected;
            const auto& normal = cloud.normals_[index];
            if (!IsValidNormal(normal)) {
                continue;
            }
            const double dot = std::clamp(
                    normal.dot(data.truth_normals[index]), -1.0, 1.0);
            errors.push_back(std::acos(dot) * 180.0 / kPi);
        }
        const double mean =
                errors.empty()
                        ? std::numeric_limits<double>::quiet_NaN()
                        : std::accumulate(errors.begin(), errors.end(), 0.0) /
                                  static_cast<double>(errors.size());
        rows.push_back({radius, kRegionNames[region_index], selected,
                        errors.size(), mean, Quantile(errors, 0.5),
                        Quantile(errors, 0.9)});
    }
    return rows;
}

void WriteMetrics(const std::filesystem::path& path,
                  const std::vector<MetricRow>& rows) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("No se pudo escribir " + path.string());
    }
    output << "radio_m,max_nn,region,puntos,validos,error_medio_deg,"
              "error_mediano_deg,error_p90_deg\n";
    for (const auto& row : rows) {
        output << std::fixed << std::setprecision(2) << row.radius << ','
               << kMaxNeighbors << ',' << row.region << ',' << row.points << ','
               << row.valid << ',' << std::setprecision(4) << row.mean << ','
               << row.median << ',' << row.p90 << '\n';
    }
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
                        "Uso: estimar_normales [--salida CARPETA]");
            }
        }
        std::filesystem::create_directories(output_dir);

        const auto data = CreateCornerCloud();
        const auto input_path = output_dir / "1_esquina_original.ply";
        if (!open3d::io::WritePointCloud(input_path.string(), data.cloud, true)) {
            throw std::runtime_error("No se pudo escribir la nube de entrada");
        }

        std::vector<MetricRow> all_rows;
        for (double radius : kRadii) {
            auto estimated = data.cloud;
            estimated.EstimateNormals(
                    open3d::geometry::KDTreeSearchParamHybrid(
                            radius, kMaxNeighbors));
            estimated.OrientNormalsTowardsCameraLocation(kCamera);
            const auto output_cloud = ColorByNormal(estimated);
            std::ostringstream filename;
            filename << "1_normales_radio_" << std::fixed
                     << std::setw(2) << std::setfill('0')
                     << std::setprecision(0) << radius * 100.0 << "cm.ply";
            const auto output_path = output_dir / filename.str();
            if (!open3d::io::WritePointCloud(output_path.string(), output_cloud,
                                             true)) {
                throw std::runtime_error("No se pudo escribir " +
                                         output_path.string());
            }

            const auto rows = CalculateMetrics(data, radius, estimated);
            all_rows.insert(all_rows.end(), rows.begin(), rows.end());
            const auto& total = rows.back();
            const auto& edge = rows[3];
            std::cout << "radio=" << std::fixed << std::setprecision(2)
                      << radius << " m: mediana=" << std::setprecision(3)
                      << total.median << "°, p90=" << total.p90
                      << "°; banda de arista p90=" << edge.p90 << "°\n";
        }
        const auto metrics_path = output_dir / "1_metricas_normales.csv";
        WriteMetrics(metrics_path, all_rows);
        std::cout << "Entrada: " << data.cloud.points_.size() << " puntos ("
                  << std::filesystem::absolute(input_path)
                  << ")\nMétricas: "
                  << std::filesystem::absolute(metrics_path) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
