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
#include <vector>

namespace {

constexpr std::array<const char*, 4> kClassNames = {
        "superficie_densa", "superficie_disparsa", "estructura_fina",
        "outlier_inyectado"};
const std::array<double, 3> kRoiMin = {-0.55, -0.08, -0.01};
const std::array<double, 3> kRoiMax = {0.95, 0.08, 0.82};
const Eigen::Vector3d kInlierColor(0.10, 0.58, 0.43);
const Eigen::Vector3d kRejectedColor(0.90, 0.23, 0.20);

struct Dataset {
    open3d::geometry::PointCloud cloud;
    std::vector<int> labels;
};

Dataset CreateSampleCloud() {
    Dataset data;
    const auto add_point = [&](int x_cm, int y_cm, int z_cm, int label) {
        data.cloud.points_.emplace_back(x_cm / 100.0, y_cm / 100.0,
                                        z_cm / 100.0);
        data.labels.push_back(label);
    };

    // Zona densa: separación de 2 cm.
    for (int x_cm = -40; x_cm <= 40; x_cm += 2) {
        for (int z_cm = 0; z_cm <= 80; z_cm += 2) {
            add_point(x_cm, 0, z_cm, 0);
        }
    }

    // Continuación válida de la pared, muestreada a 10 cm.
    for (int x_cm = 50; x_cm <= 90; x_cm += 10) {
        for (int z_cm = 0; z_cm <= 80; z_cm += 10) {
            add_point(x_cm, 0, z_cm, 1);
        }
    }

    // Estructura lineal estrecha y válida, separada de la pared.
    for (int z_cm = 20; z_cm <= 60; z_cm += 2) {
        add_point(-50, -6, z_cm, 2);
    }

    constexpr std::array<std::array<int, 3>, 24> kOutliersCm = {{
            {{-120, 30, 10}}, {{120, -25, 70}}, {{-100, 20, 40}},
            {{-80, -40, 10}}, {{10, 40, 30}}, {{70, 30, 20}},
            {{40, -30, 50}}, {{110, 5, 100}}, {{-20, 30, 10}},
            {{-110, -20, 80}}, {{20, -40, 70}}, {{95, 30, 5}},
            {{10, 50, 90}}, {{60, -30, 80}}, {{-70, 50, 70}},
            {{30, 40, 40}}, {{85, 20, 40}}, {{-85, 10, 20}},
            {{130, -40, 40}}, {{-30, -50, 90}}, {{20, -20, 110}},
            {{10, 45, 10}}, {{75, 35, 90}}, {{-60, 40, 30}}}};
    for (const auto& point : kOutliersCm) {
        add_point(point[0], point[1], point[2], 3);
    }
    return data;
}

bool WriteCloud(const std::filesystem::path& path,
                const open3d::geometry::PointCloud& cloud) {
    if (!open3d::io::WritePointCloud(path.string(), cloud, true)) {
        throw std::runtime_error("No se pudo escribir " + path.string());
    }
    return true;
}

open3d::geometry::PointCloud MakeDecisionCloud(
        const open3d::geometry::PointCloud& cloud,
        const std::vector<size_t>& indices) {
    std::vector<bool> accepted(cloud.points_.size(), false);
    for (size_t index : indices) {
        accepted.at(index) = true;
    }
    open3d::geometry::PointCloud result = cloud;
    result.colors_.reserve(cloud.points_.size());
    for (bool is_accepted : accepted) {
        result.colors_.push_back(is_accepted ? kInlierColor : kRejectedColor);
    }
    return result;
}

struct Result {
    std::string name;
    std::string configuration;
    std::shared_ptr<open3d::geometry::PointCloud> filtered;
    std::vector<size_t> indices;
};

std::vector<size_t> RoiIndices(const open3d::geometry::PointCloud& cloud) {
    std::vector<size_t> indices;
    for (size_t index = 0; index < cloud.points_.size(); ++index) {
        const auto& point = cloud.points_[index];
        bool inside = true;
        for (int axis = 0; axis < 3; ++axis) {
            inside = inside && point[axis] >= kRoiMin[axis] &&
                     point[axis] <= kRoiMax[axis];
        }
        if (inside) {
            indices.push_back(index);
        }
    }
    return indices;
}

void WriteMetrics(const std::filesystem::path& path,
                  const std::vector<Result>& results,
                  const std::vector<int>& labels) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("No se pudo escribir " + path.string());
    }
    output << "metodo,configuracion,clase,puntos_entrada,retenidos,rechazados,retencion_pct\n";
    const size_t total = labels.size();
    for (const auto& result : results) {
        std::vector<bool> accepted(total, false);
        for (size_t index : result.indices) {
            accepted.at(index) = true;
        }
        for (size_t class_id = 0; class_id < kClassNames.size(); ++class_id) {
            size_t class_total = 0;
            size_t class_kept = 0;
            for (size_t index = 0; index < total; ++index) {
                if (labels[index] == static_cast<int>(class_id)) {
                    ++class_total;
                    class_kept += accepted[index] ? 1 : 0;
                }
            }
            const double retention =
                    100.0 * static_cast<double>(class_kept) / class_total;
            output << result.name << ",\"" << result.configuration << "\","
                   << kClassNames[class_id] << ',' << class_total << ','
                   << class_kept << ',' << class_total - class_kept << ','
                   << std::fixed << std::setprecision(2) << retention << '\n';
        }
        const size_t kept = result.indices.size();
        const double retention = 100.0 * static_cast<double>(kept) / total;
        output << result.name << ",\"" << result.configuration
               << "\",total," << total << ',' << kept << ',' << total - kept
               << ',' << std::fixed << std::setprecision(2) << retention << '\n';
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
                        "Uso: filtrar_outliers [--salida CARPETA]");
            }
        }
        std::filesystem::create_directories(output_dir);

        auto data = CreateSampleCloud();
        WriteCloud(output_dir / "2_nube_con_ruido.ply", data.cloud);
        std::vector<Result> results;

        for (double std_ratio : {1.0, 2.0}) {
            auto [filtered, indices] =
                    data.cloud.RemoveStatisticalOutliers(20, std_ratio);
            std::ostringstream name;
            name << "estadistico_k20_std" << std::fixed << std::setprecision(1)
                 << std_ratio;
            std::ostringstream configuration;
            configuration << "k=20; std_ratio=" << std::fixed
                          << std::setprecision(1) << std_ratio;
            results.push_back(
                    {name.str(), configuration.str(), filtered, indices});
        }

        for (double radius : {0.07, 0.12}) {
            auto [filtered, indices] =
                    data.cloud.RemoveRadiusOutliers(8, radius);
            std::ostringstream name;
            name << "radio_n8_r" << std::setw(2) << std::setfill('0')
                 << static_cast<int>(radius * 100) << "cm";
            std::ostringstream configuration;
            configuration << "nb_points=8; radio=" << std::fixed
                          << std::setprecision(2) << radius << " m";
            results.push_back(
                    {name.str(), configuration.str(), filtered, indices});
        }

        const Eigen::Vector3d roi_min(kRoiMin[0], kRoiMin[1], kRoiMin[2]);
        const Eigen::Vector3d roi_max(kRoiMax[0], kRoiMax[1], kRoiMax[2]);
        auto roi = data.cloud.Crop(
                open3d::geometry::AxisAlignedBoundingBox(roi_min, roi_max));
        results.push_back({"recorte_roi",
                           "x=[-0.55,0.95]; y=[-0.08,0.08]; z=[-0.01,0.82] m",
                           roi, RoiIndices(data.cloud)});

        for (const auto& result : results) {
            const auto kept_path = output_dir /
                    ("2_" + result.name + "_retenidos.ply");
            const auto decision_path = output_dir /
                    ("2_" + result.name + "_decision.ply");
            WriteCloud(kept_path, *result.filtered);
            WriteCloud(decision_path,
                       MakeDecisionCloud(data.cloud, result.indices));
            std::cout << result.name << ": " << result.indices.size() << '/'
                      << data.cloud.points_.size() << " puntos retenidos; "
                      << data.cloud.points_.size() - result.indices.size()
                      << " rechazados\n";
        }
        WriteMetrics(output_dir / "2_metricas_filtros.csv", results,
                     data.labels);
        std::cout << "Entrada: " << data.cloud.points_.size()
                  << " puntos (" << std::filesystem::absolute(
                             output_dir / "2_nube_con_ruido.ply")
                  << ")\nMétricas por clase: "
                  << std::filesystem::absolute(
                             output_dir / "2_metricas_filtros.csv")
                  << "\nEn cada archivo *_decision.ply: verde = retenido; "
                     "rojo = rechazado.\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
