#include <open3d/Open3D.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr int kRandomSeed = 0;
constexpr double kProbability = 1.0;
constexpr std::array<const char*, 4> kClassNames = {
        "plano_objetivo", "escalon_cercano", "pared_secundaria",
        "fondo_alejado"};
const Eigen::Vector3d kInlierColor(0.10, 0.62, 0.43);
const Eigen::Vector3d kOutlierColor(0.90, 0.24, 0.20);

struct Configuration {
    std::string name;
    double threshold;
    int sample_size;
    int iterations;
};

const std::array<Configuration, 6> kConfigurations = {{
        {"umbral_003", 0.003, 3, 500},
        {"umbral_015", 0.015, 3, 500},
        {"umbral_040", 0.040, 3, 500},
        {"muestra_4", 0.015, 4, 500},
        {"iteraciones_001", 0.015, 3, 1},
        {"iteraciones_005", 0.015, 3, 5},
}};

struct Dataset {
    open3d::geometry::PointCloud cloud;
    std::vector<int> labels;
};

Dataset CreateScene() {
    Dataset data;
    const auto add_point = [&](double x, double y, double z, int label) {
        data.cloud.points_.emplace_back(x, y, z);
        data.labels.push_back(label);
    };

    // Plano dominante: 800 puntos y perturbación vertical determinista.
    for (int ix = 0; ix < 40; ++ix) {
        const double x = -0.50 + ix * 0.025;
        for (int iy = 0; iy < 20; ++iy) {
            const double y = -0.25 + iy * 0.025;
            const double z = 0.0025 * std::sin(ix * 0.77 + iy * 1.13) +
                             0.001 * std::cos(ix * 0.30 - iy * 0.91);
            add_point(x, y, z, 0);
        }
    }

    // Escalón bajo: geometría real cercana al plano, sensible al umbral.
    for (int ix = 0; ix < 10; ++ix) {
        const double x = 0.05 + ix * 0.02;
        for (int iy = 0; iy < 10; ++iy) {
            const double y = -0.10 + iy * 0.02;
            const double z = 0.027 + 0.001 * std::sin(ix * 0.8 + iy * 0.6);
            add_point(x, y, z, 1);
        }
    }

    // Pared secundaria, perpendicular al plano de mayor soporte.
    for (int iy = 0; iy < 20; ++iy) {
        const double y = -0.25 + iy * 0.025;
        for (int iz = 0; iz < 11; ++iz) {
            const double z = 0.05 + iz * 0.025;
            const double x = 0.55 + 0.001 * std::sin(iy * 0.7 + iz * 0.4);
            add_point(x, y, z, 2);
        }
    }

    // Fondo disperso determinista, alejado de los planos de la escena.
    for (int index = 0; index < 700; ++index) {
        const double x = ((index * 37) % 997) / 997.0 * 1.6 - 0.8;
        const double y = ((index * 101 + 17) % 991) / 991.0 * 1.2 - 0.6;
        const double z = 0.10 + ((index * 211 + 43) % 983) / 983.0 * 0.8;
        add_point(x, y, z, 3);
    }
    return data;
}

open3d::geometry::PointCloud MakeDecisionCloud(
        const open3d::geometry::PointCloud& cloud,
        const std::vector<size_t>& inliers) {
    std::vector<bool> accepted(cloud.points_.size(), false);
    for (size_t index : inliers) {
        accepted.at(index) = true;
    }
    auto result = cloud;
    result.colors_.reserve(cloud.points_.size());
    for (bool is_inlier : accepted) {
        result.colors_.push_back(is_inlier ? kInlierColor : kOutlierColor);
    }
    return result;
}

struct MetricRow {
    std::string config;
    double threshold;
    int sample_size;
    int iterations;
    std::string class_name;
    size_t points;
    size_t inliers;
    size_t outliers;
    double precision;
    double recall;
    Eigen::Vector4d model;
};

std::vector<MetricRow> CalculateRows(const Dataset& data,
                                    const Configuration& config,
                                    const std::vector<size_t>& inliers,
                                    const Eigen::Vector4d& model) {
    std::vector<bool> accepted(data.labels.size(), false);
    for (size_t index : inliers) {
        accepted.at(index) = true;
    }
    size_t true_positives = 0;
    size_t target_points = 0;
    for (size_t index = 0; index < data.labels.size(); ++index) {
        const bool target = data.labels[index] == 0;
        target_points += target ? 1 : 0;
        true_positives += target && accepted[index] ? 1 : 0;
    }
    const double precision = inliers.empty()
                                    ? 0.0
                                    : static_cast<double>(true_positives) /
                                              inliers.size();
    const double recall = target_points == 0
                                  ? 0.0
                                  : static_cast<double>(true_positives) /
                                            target_points;

    std::vector<MetricRow> rows;
    for (size_t class_id = 0; class_id < kClassNames.size(); ++class_id) {
        size_t class_total = 0;
        size_t class_inliers = 0;
        for (size_t index = 0; index < data.labels.size(); ++index) {
            if (data.labels[index] == static_cast<int>(class_id)) {
                ++class_total;
                class_inliers += accepted[index] ? 1 : 0;
            }
        }
        rows.push_back({config.name, config.threshold, config.sample_size,
                        config.iterations, kClassNames[class_id], class_total,
                        class_inliers, class_total - class_inliers, precision,
                        recall, model});
    }
    rows.push_back({config.name, config.threshold, config.sample_size,
                    config.iterations, "total", data.labels.size(),
                    inliers.size(), data.labels.size() - inliers.size(),
                    precision, recall, model});
    return rows;
}

void WriteMetrics(const std::filesystem::path& path,
                  const std::vector<MetricRow>& rows) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("No se pudo escribir " + path.string());
    }
    output << "configuracion,umbral_m,ransac_n,num_iterations,clase,puntos,"
              "inliers,outliers,precision_plano,recall_plano,a,b,c,d\n";
    for (const auto& row : rows) {
        output << row.config << ',' << std::fixed << std::setprecision(3)
               << row.threshold << ',' << row.sample_size << ','
               << row.iterations << ',' << row.class_name << ',' << row.points
               << ',' << row.inliers << ',' << row.outliers << ','
               << std::setprecision(6) << row.precision << ',' << row.recall
               << ',' << std::setprecision(8) << row.model[0] << ','
               << row.model[1] << ',' << row.model[2] << ',' << row.model[3]
               << '\n';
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
                        "Uso: segmentar_plano_ransac [--salida CARPETA]");
            }
        }
        std::filesystem::create_directories(output_dir);

        const auto data = CreateScene();
        const auto input_path = output_dir / "2_nube_ransac_entrada.ply";
        if (!open3d::io::WritePointCloud(input_path.string(), data.cloud, true)) {
            throw std::runtime_error("No se pudo escribir la nube de entrada");
        }

        std::vector<MetricRow> all_rows;
        for (const auto& config : kConfigurations) {
            open3d::utility::random::Seed(kRandomSeed);
            auto [raw_model, inliers] = data.cloud.SegmentPlane(
                    config.threshold, config.sample_size, config.iterations,
                    kProbability);
            const double normal_length = raw_model.head<3>().norm();
            if (normal_length <= 1e-12) {
                throw std::runtime_error("RANSAC devolvió un plano degenerado");
            }
            Eigen::Vector4d model = raw_model / normal_length;
            if (model[2] < 0.0) {
                model *= -1.0;
            }

            const auto decision_cloud = MakeDecisionCloud(data.cloud, inliers);
            const auto decision_path = output_dir /
                    ("2_" + config.name + "_decision.ply");
            if (!open3d::io::WritePointCloud(decision_path.string(),
                                             decision_cloud, true)) {
                throw std::runtime_error("No se pudo escribir " +
                                         decision_path.string());
            }
            const auto rows = CalculateRows(data, config, inliers, model);
            all_rows.insert(all_rows.end(), rows.begin(), rows.end());
            const auto& total = rows.back();
            std::cout << config.name << ": " << total.inliers << '/'
                      << total.points << " inliers; precisión="
                      << std::fixed << std::setprecision(3) << total.precision
                      << "; recall=" << total.recall << "; plano=("
                      << std::setprecision(4) << model[0] << ", " << model[1]
                      << ", " << model[2] << ", " << model[3] << ")\n";
        }
        const auto metrics_path = output_dir / "2_metricas_ransac.csv";
        WriteMetrics(metrics_path, all_rows);
        std::cout << "Entrada: " << data.cloud.points_.size() << " puntos ("
                  << std::filesystem::absolute(input_path)
                  << ")\nMétricas por clase: "
                  << std::filesystem::absolute(metrics_path)
                  << "\nEn cada *_decision.ply: verde = inlier; rojo = outlier.\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
