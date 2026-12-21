#include <open3d/Open3D.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace registration = open3d::pipelines::registration;
constexpr int kRows = 34;
constexpr int kColumns = 26;
constexpr double kPi = 3.14159265358979323846;
constexpr double kDisplayThreshold = 0.030;
const std::vector<double> kThresholds{0.015, 0.030, 0.060};
const Eigen::Vector3d kGoodColor(0.12, 0.66, 0.34);
const Eigen::Vector3d kWarnColor(0.96, 0.69, 0.12);
const Eigen::Vector3d kBadColor(0.86, 0.20, 0.22);

struct Dataset {
    open3d::geometry::PointCloud source;
    open3d::geometry::PointCloud target;
    Eigen::Matrix4d ground_truth = Eigen::Matrix4d::Identity();
    std::vector<size_t> shared_indices;
};

struct Case {
    std::string name;
    std::string title;
    open3d::geometry::PointCloud source;
    open3d::geometry::PointCloud target;
    Eigen::Matrix4d transformation = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d ground_truth = Eigen::Matrix4d::Identity();
};

Eigen::Matrix3d RotationMatrix() {
    const double radians = kPi / 180.0;
    return Eigen::AngleAxisd(22.0 * radians, Eigen::Vector3d::UnitZ())
                   .toRotationMatrix() *
           Eigen::AngleAxisd(18.0 * radians, Eigen::Vector3d::UnitY())
                   .toRotationMatrix() *
           Eigen::AngleAxisd(-13.0 * radians, Eigen::Vector3d::UnitX())
                   .toRotationMatrix();
}

Dataset CreateScene() {
    Dataset data;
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
                data.shared_indices.push_back(source_points.size() - 1);
                shared_points.emplace_back(x, y, z);
                shared_ids.push_back(row * kColumns + column);
            }
        }
    }
    data.source.points_ = source_points;
    const Eigen::Matrix3d rotation = RotationMatrix();
    const Eigen::Vector3d translation(0.32, -0.17, 0.23);
    data.ground_truth.block<3, 3>(0, 0) = rotation;
    data.ground_truth.block<3, 1>(0, 3) = translation;
    for (size_t index = 0; index < shared_points.size(); ++index) {
        const double identity = static_cast<double>(shared_ids[index]);
        const Eigen::Vector3d noise(
                0.00025 * std::sin(identity * 0.71),
                0.00025 * std::cos(identity * 1.13),
                0.00025 * std::sin(identity * 0.37 + 0.9));
        data.target.points_.push_back(
                rotation * (shared_points[index] + noise) + translation);
    }
    for (int row = 0; row < 10; ++row) {
        for (int column = 0; column < 7; ++column) {
            const double x = -0.40 + row * 0.04;
            const double y = 0.38 + column * 0.035;
            const double z = 0.08 + 0.05 * std::sin(row * 0.8) *
                                             std::cos(column * 0.7);
            data.target.points_.push_back(
                    rotation * Eigen::Vector3d(x, y, z) + translation);
        }
    }
    data.source.colors_.assign(data.source.points_.size(), Eigen::Vector3d(0.10, 0.48, 0.88));
    data.target.colors_.assign(data.target.points_.size(), Eigen::Vector3d(0.96, 0.56, 0.14));
    return data;
}

std::vector<Case> MakeCases() {
    Dataset data = CreateScene();
    Case good{"alineacion_buena", "Alineación correcta", data.source, data.target,
              data.ground_truth, data.ground_truth};
    good.source.Transform(good.transformation);

    Case bad{"inicio_malo", "Inicialización incorrecta", data.source, data.target,
             Eigen::Matrix4d::Identity(), data.ground_truth};

    std::vector<size_t> selected;
    selected.reserve(80);
    for (size_t index : data.shared_indices) {
        const Eigen::Vector3d& point = data.source.points_[index];
        if (point.x() >= -0.10 && point.x() <= 0.14 &&
            point.y() >= -0.12 && point.y() <= 0.10) {
            selected.push_back(index);
        }
    }
    Case partial{"poco_solapamiento", "Solapamiento limitado",
                 *data.source.SelectByIndex(selected), data.target,
                 data.ground_truth, data.ground_truth};
    partial.source.Transform(partial.transformation);
    return {good, bad, partial};
}

std::pair<double, double> PoseError(const Eigen::Matrix4d& transform,
                                    const Eigen::Matrix4d& ground_truth) {
    const Eigen::Matrix4d delta = ground_truth.inverse() * transform;
    const double cosine = std::clamp(
            (delta.block<3, 3>(0, 0).trace() - 1.0) * 0.5, -1.0, 1.0);
    return {std::acos(cosine) * 180.0 / kPi,
            delta.block<3, 1>(0, 3).norm()};
}

std::vector<Eigen::Vector3d> ResidualColors(const std::vector<double>& distances) {
    std::vector<Eigen::Vector3d> colors;
    colors.reserve(distances.size());
    for (double distance : distances) {
        if (distance <= kDisplayThreshold * 0.5) {
            colors.push_back(kGoodColor);
        } else if (distance < kDisplayThreshold) {
            colors.push_back(kWarnColor);
        } else {
            colors.push_back(kBadColor);
        }
    }
    return colors;
}

void WriteMetricsAndResiduals(const std::vector<Case>& cases,
                              const std::filesystem::path& output) {
    std::ofstream metrics(output / "4_metricas_diagnostico.csv");
    std::ofstream residuals(output / "4_residuos_por_punto.csv");
    if (!metrics || !residuals) throw std::runtime_error("No se pudieron crear los CSV.");
    metrics << "caso,umbral_m,direccion,puntos_consultados,puntos_referencia,"
               "correspondencias,cobertura,rmse_inliers_m,mediana_residuo_m,"
               "p90_residuo_m,error_rotacion_deg,error_traslacion_m\n";
    residuals << "caso,direccion,indice_punto,residuo_m,inlier_umbral_030_m\n";
    metrics << std::fixed << std::setprecision(8);
    residuals << std::fixed << std::setprecision(8);

    for (const Case& item : cases) {
        const auto pose_error = PoseError(item.transformation, item.ground_truth);
        const std::vector<std::pair<std::string,
                std::pair<const open3d::geometry::PointCloud*,
                          const open3d::geometry::PointCloud*>>> directions{
                {"origen_a_destino", {&item.source, &item.target}},
                {"destino_a_origen", {&item.target, &item.source}}};
        for (const auto& direction : directions) {
            const std::string& direction_name = direction.first;
            const auto& query = *direction.second.first;
            const auto& reference = *direction.second.second;
            open3d::geometry::PointCloud query_copy = query;
            const std::vector<double> distances = query_copy.ComputePointCloudDistance(reference);
            for (double threshold : kThresholds) {
                const auto result = registration::EvaluateRegistration(
                        query, reference, threshold, Eigen::Matrix4d::Identity());
                const size_t count = result.correspondence_set_.size();
                const double coverage = query.points_.empty()
                                                ? 0.0
                                                : static_cast<double>(count) /
                                                          query.points_.size();
                const double rmse = count ? result.inlier_rmse_ : 0.0;
                std::vector<double> sorted = distances;
                std::sort(sorted.begin(), sorted.end());
                const auto percentile = [&sorted](double fraction) {
                    const double position = fraction * (sorted.size() - 1);
                    const size_t low = static_cast<size_t>(std::floor(position));
                    const size_t high = static_cast<size_t>(std::ceil(position));
                    const double alpha = position - low;
                    return sorted[low] * (1.0 - alpha) + sorted[high] * alpha;
                };
                metrics << item.name << ',' << std::setprecision(3) << threshold
                        << std::setprecision(8) << ',' << direction_name << ','
                        << query.points_.size() << ',' << reference.points_.size() << ','
                        << count << ',' << coverage << ',';
                if (count) metrics << rmse;
                metrics << ',' << percentile(0.5) << ',' << percentile(0.9) << ','
                        << pose_error.first << ',' << pose_error.second << '\n';

                if (std::abs(threshold - kDisplayThreshold) < 1e-12) {
                    for (size_t index = 0; index < distances.size(); ++index) {
                        residuals << item.name << ',' << direction_name << ',' << index << ','
                                  << distances[index] << ','
                                  << static_cast<int>(distances[index] < threshold) << '\n';
                    }
                }
            }
        }
    }
}

void WriteColoredClouds(const std::vector<Case>& cases,
                        const std::filesystem::path& output) {
    for (const Case& item : cases) {
        open3d::geometry::PointCloud colored = item.source;
        const auto distances = colored.ComputePointCloudDistance(item.target);
        colored.colors_ = ResidualColors(distances);
        open3d::io::WritePointCloud(
                output / ("4_origen_residuos_" + item.name + ".ply"), colored, true);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output = "salidas-diagnostico-cpp";
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--salida" && index + 1 < argc) {
                output = argv[++index];
            } else if (argument == "--ayuda" || argument == "-h") {
                std::cout << "Uso: 4_diagnosticar_registro_y_residuos [--salida DIRECTORIO]\n";
                return 0;
            } else {
                throw std::runtime_error("Argumento no reconocido: " + argument);
            }
        }
        std::filesystem::create_directories(output);
        const auto cases = MakeCases();
        WriteMetricsAndResiduals(cases, output);
        WriteColoredClouds(cases, output);

        for (const Case& item : cases) {
            const auto forward = registration::EvaluateRegistration(
                    item.source, item.target, kDisplayThreshold, Eigen::Matrix4d::Identity());
            const auto reverse = registration::EvaluateRegistration(
                    item.target, item.source, kDisplayThreshold, Eigen::Matrix4d::Identity());
            std::cout << item.name << ": origen->destino " << std::fixed
                      << std::setprecision(3) << forward.fitness_ << " ("
                      << forward.correspondence_set_.size() << " correspondencias), destino->origen "
                      << reverse.fitness_ << "; RMSE origen->destino ";
            if (forward.correspondence_set_.empty()) {
                std::cout << "n/d\n";
            } else {
                std::cout << std::setprecision(5) << forward.inlier_rmse_ << " m\n";
            }
        }
        std::cout << "Salidas: " << output << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
