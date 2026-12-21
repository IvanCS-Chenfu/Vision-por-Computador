#include <open3d/Open3D.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 34;
constexpr int kColumns = 26;
constexpr double kNormalRadius = 0.09;
constexpr double kFeatureRadius = 0.18;
constexpr int kMaxNormalNeighbors = 40;
constexpr int kMaxFeatureNeighbors = 100;
constexpr double kRatioLimit = 0.8;
constexpr double kPi = 3.14159265358979323846;
const Eigen::Vector3d kTrueColor(0.08, 0.62, 0.38);
const Eigen::Vector3d kFalseColor(0.89, 0.25, 0.20);
const Eigen::Vector3d kRejectedColor(0.66, 0.69, 0.73);

struct Dataset {
    open3d::geometry::PointCloud source;
    std::vector<int> source_ids;
    open3d::geometry::PointCloud target;
    std::vector<int> target_ids;
    Eigen::Matrix3d rotation;
};

struct Match {
    int source_index;
    int target_index;
    double first_distance;
    double second_distance;
    double ratio;
    bool mutual;
    bool retained;
    bool correct;
};

struct Summary {
    int candidates = 0;
    int correct = 0;
    double precision = 0.0;
    double recall = 0.0;
};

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
            const Eigen::Vector3d point(x, y, z);
            const int identity = row * kColumns + column;
            source_points.push_back(point);
            data.source_ids.push_back(identity);
            if (x > -0.38 && y < 0.29) {
                shared_points.push_back(point);
                shared_ids.push_back(identity);
            }
        }
    }
    data.source.points_ = source_points;

    const double radians = kPi / 180.0;
    const Eigen::Matrix3d rx =
            Eigen::AngleAxisd(-13.0 * radians, Eigen::Vector3d::UnitX())
                    .toRotationMatrix();
    const Eigen::Matrix3d ry =
            Eigen::AngleAxisd(18.0 * radians, Eigen::Vector3d::UnitY())
                    .toRotationMatrix();
    const Eigen::Matrix3d rz =
            Eigen::AngleAxisd(22.0 * radians, Eigen::Vector3d::UnitZ())
                    .toRotationMatrix();
    data.rotation = rz * ry * rx;
    const Eigen::Vector3d translation(0.32, -0.17, 0.23);

    for (size_t index = 0; index < shared_points.size(); ++index) {
        const double identity = static_cast<double>(shared_ids[index]);
        const Eigen::Vector3d noise(
                0.00025 * std::sin(identity * 0.71),
                0.00025 * std::cos(identity * 1.13),
                0.00025 * std::sin(identity * 0.37 + 0.9));
        data.target.points_.push_back(
                data.rotation * (shared_points[index] + noise) + translation);
        data.target_ids.push_back(shared_ids[index]);
    }
    for (int row = 0; row < 10; ++row) {
        for (int column = 0; column < 7; ++column) {
            const double x = -0.40 + row * 0.04;
            const double y = 0.38 + column * 0.035;
            const double z = 0.08 + 0.05 * std::sin(row * 0.8) *
                                             std::cos(column * 0.7);
            data.target.points_.push_back(
                    data.rotation * Eigen::Vector3d(x, y, z) + translation);
            data.target_ids.push_back(-1);
        }
    }

    data.source.colors_.assign(data.source.points_.size(),
                               Eigen::Vector3d(0.50, 0.56, 0.65));
    data.target.colors_.assign(data.target.points_.size(),
                               Eigen::Vector3d(0.25, 0.48, 0.78));
    return data;
}

std::shared_ptr<open3d::pipelines::registration::Feature> EstimateFeatures(
        open3d::geometry::PointCloud& cloud,
        const Eigen::Vector3d& view_direction) {
    cloud.EstimateNormals(open3d::geometry::KDTreeSearchParamHybrid(
            kNormalRadius, kMaxNormalNeighbors));
    cloud.OrientNormalsToAlignWithDirection(view_direction);
    return open3d::pipelines::registration::ComputeFPFHFeature(
            cloud, open3d::geometry::KDTreeSearchParamHybrid(
                           kFeatureRadius, kMaxFeatureNeighbors));
}

double DescriptorDistance(const Eigen::MatrixXd& first,
                          Eigen::Index first_index,
                          const Eigen::MatrixXd& second,
                          Eigen::Index second_index) {
    return (first.col(first_index) - second.col(second_index)).norm();
}

void FindNearestTwo(const Eigen::MatrixXd& query,
                    const Eigen::MatrixXd& reference,
                    std::vector<int>& nearest,
                    std::vector<double>& first_distance,
                    std::vector<double>& second_distance) {
    nearest.resize(query.cols());
    first_distance.resize(query.cols());
    second_distance.resize(query.cols());
    for (Eigen::Index query_index = 0; query_index < query.cols();
         ++query_index) {
        double best = std::numeric_limits<double>::infinity();
        double next = std::numeric_limits<double>::infinity();
        int best_index = -1;
        for (Eigen::Index reference_index = 0;
             reference_index < reference.cols(); ++reference_index) {
            const double distance = DescriptorDistance(
                    query, query_index, reference, reference_index);
            if (distance < best) {
                next = best;
                best = distance;
                best_index = static_cast<int>(reference_index);
            } else if (distance < next) {
                next = distance;
            }
        }
        nearest[query_index] = best_index;
        first_distance[query_index] = best;
        second_distance[query_index] = next;
    }
}

Summary Summarize(const std::vector<Match>& matches,
                  bool filtered,
                  int shared_source_count) {
    Summary summary;
    for (const Match& match : matches) {
        if (filtered && !match.retained) continue;
        ++summary.candidates;
        if (match.correct) ++summary.correct;
    }
    summary.precision = summary.candidates
                                ? static_cast<double>(summary.correct) /
                                          summary.candidates
                                : 0.0;
    summary.recall = shared_source_count
                             ? static_cast<double>(summary.correct) /
                                       shared_source_count
                             : 0.0;
    return summary;
}

void WriteOutputs(const std::filesystem::path& output_dir,
                  const Dataset& data,
                  const std::vector<Match>& matches,
                  int shared_source_count,
                  int feature_dimension) {
    std::filesystem::create_directories(output_dir);
    open3d::io::WritePointCloud((output_dir / "1_nube_origen.ply").string(),
                                data.source, true);
    open3d::io::WritePointCloud((output_dir / "1_nube_destino.ply").string(),
                                data.target, true);
    open3d::geometry::PointCloud decisions = data.source;
    decisions.colors_.assign(decisions.points_.size(), kRejectedColor);
    for (const Match& match : matches) {
        if (match.retained) {
            decisions.colors_[match.source_index] =
                    match.correct ? kTrueColor : kFalseColor;
        }
    }
    open3d::io::WritePointCloud(
            (output_dir / "1_nube_origen_decisiones.ply").string(), decisions,
            true);

    std::ofstream correspondence_file(output_dir / "1_correspondencias.csv");
    correspondence_file << "source_index,target_index,descriptor_distancia_1,"
                           "descriptor_distancia_2,razon,mutua,retenida,verdadera\n";
    correspondence_file << std::fixed << std::setprecision(6);
    for (const Match& match : matches) {
        correspondence_file << match.source_index << ',' << match.target_index
                            << ',' << match.first_distance << ','
                            << match.second_distance << ',' << match.ratio << ','
                            << (match.mutual ? "true" : "false") << ','
                            << (match.retained ? "true" : "false") << ','
                            << (match.correct ? "true" : "false") << '\n';
    }

    const Summary raw = Summarize(matches, false, shared_source_count);
    const Summary filtered = Summarize(matches, true, shared_source_count);
    std::ofstream metrics_file(output_dir / "1_metricas_correspondencias.csv");
    metrics_file << "metrica,valor\n";
    metrics_file << "puntos_origen," << data.source.points_.size() << '\n'
                 << "puntos_destino," << data.target.points_.size() << '\n'
                 << "puntos_compartidos," << shared_source_count << '\n'
                 << "descriptores_origen," << data.source.points_.size()
                 << '\n'
                 << "descriptores_destino," << data.target.points_.size()
                 << '\n'
                 << "dimension_fpfh," << feature_dimension << '\n'
                 << std::fixed << std::setprecision(6)
                 << "radio_normales_m," << kNormalRadius << '\n'
                 << "radio_fpfh_m," << kFeatureRadius << '\n'
                 << "limite_razon," << kRatioLimit << '\n'
                 << "sin_filtro_candidatas," << raw.candidates << '\n'
                 << "sin_filtro_correctas," << raw.correct << '\n'
                 << "sin_filtro_precision," << raw.precision << '\n'
                 << "sin_filtro_recall," << raw.recall << '\n'
                 << "mutuas_y_razon_candidatas," << filtered.candidates << '\n'
                 << "mutuas_y_razon_correctas," << filtered.correct << '\n'
                 << "mutuas_y_razon_precision," << filtered.precision << '\n'
                 << "mutuas_y_razon_recall," << filtered.recall << '\n';
}

void PrintSummary(const std::string& label, const Summary& summary) {
    std::cout << label << ": " << summary.candidates << " candidatas, "
              << "precisión=" << std::fixed << std::setprecision(3)
              << summary.precision << ", recall=" << summary.recall << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output_dir = "salidas-fpfh-cpp";
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--salida" && index + 1 < argc) {
                output_dir = argv[++index];
            } else if (argument == "--ayuda" || argument == "--help") {
                std::cout << "Uso: 1_calcular_fpfh_correspondencias "
                             "[--salida DIRECTORIO]\n";
                return 0;
            } else {
                throw std::invalid_argument("Argumento no reconocido: " +
                                            argument);
            }
        }

        Dataset data = CreateScene();
        const auto source_features = EstimateFeatures(
                data.source, Eigen::Vector3d(0.0, 0.0, 1.0));
        const Eigen::Vector3d target_direction =
                data.rotation * Eigen::Vector3d(0.0, 0.0, 1.0);
        const auto target_features =
                EstimateFeatures(data.target, target_direction);

        std::vector<int> nearest_target;
        std::vector<double> first_distance, second_distance;
        FindNearestTwo(source_features->data_, target_features->data_,
                       nearest_target, first_distance, second_distance);
        std::vector<int> nearest_source;
        std::vector<double> reverse_first, reverse_second;
        FindNearestTwo(target_features->data_, source_features->data_,
                       nearest_source, reverse_first, reverse_second);

        int shared_source_count = 0;
        for (int source_id : data.source_ids) {
            if (std::find(data.target_ids.begin(), data.target_ids.end(),
                          source_id) != data.target_ids.end()) {
                ++shared_source_count;
            }
        }
        std::vector<Match> matches;
        matches.reserve(nearest_target.size());
        for (size_t source_index = 0; source_index < nearest_target.size();
             ++source_index) {
            const int target_index = nearest_target[source_index];
            const double ratio = first_distance[source_index] /
                                 std::max(second_distance[source_index], 1e-12);
            const bool mutual =
                    nearest_source[target_index] ==
                    static_cast<int>(source_index);
            const bool correct = data.target_ids[target_index] ==
                                 data.source_ids[source_index];
            matches.push_back({static_cast<int>(source_index), target_index,
                               first_distance[source_index],
                               second_distance[source_index], ratio, mutual,
                               mutual && ratio < kRatioLimit, correct});
        }

        WriteOutputs(output_dir, data, matches, shared_source_count,
                     static_cast<int>(source_features->Dimension()));
        PrintSummary("sin_filtro", Summarize(matches, false,
                                              shared_source_count));
        PrintSummary("mutuas_y_razon", Summarize(matches, true,
                                                 shared_source_count));
        std::cout << "Puntos: origen=" << data.source.points_.size()
                  << ", destino=" << data.target.points_.size()
                  << "; FPFH: " << source_features->Dimension()
                  << " dimensiones\n";
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
