#include <open3d/Open3D.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace registration = open3d::pipelines::registration;

constexpr int kRows = 34;
constexpr int kColumns = 26;
constexpr double kVoxelSize = 0.03;
constexpr double kNormalRadius = 0.06;
constexpr double kFeatureRadius = 0.15;
constexpr double kGlobalDistance = 0.045;
constexpr double kEvaluationDistance = 0.03;
constexpr double kCoarseIcpDistance = 0.06;
constexpr double kFineIcpDistance = 0.025;
constexpr int kMaxIterations = 50;
constexpr int kRansacMaxIterations = 10000;
constexpr int kRandomSeed = 0;
constexpr double kPi = 3.14159265358979323846;
const Eigen::Vector3d kSourceColor(0.10, 0.48, 0.88);
const Eigen::Vector3d kTargetColor(0.96, 0.56, 0.14);

struct Dataset {
    open3d::geometry::PointCloud source;
    open3d::geometry::PointCloud target;
    Eigen::Matrix4d ground_truth = Eigen::Matrix4d::Identity();
};

struct Stage {
    std::string name;
    Eigen::Matrix4d transformation;
};

struct Metrics {
    std::string stage;
    double fitness;
    double inlier_rmse;
    int correspondences;
    double rotation_error_deg;
    double translation_error_m;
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
            source_points.push_back(point);
            if (x > -0.38 && y < 0.29) {
                shared_points.push_back(point);
                shared_ids.push_back(row * kColumns + column);
            }
        }
    }
    data.source.points_ = source_points;

    const double radians = kPi / 180.0;
    const Eigen::Matrix3d rotation =
            Eigen::AngleAxisd(22.0 * radians, Eigen::Vector3d::UnitZ())
                    .toRotationMatrix() *
            Eigen::AngleAxisd(18.0 * radians, Eigen::Vector3d::UnitY())
                    .toRotationMatrix() *
            Eigen::AngleAxisd(-13.0 * radians, Eigen::Vector3d::UnitX())
                    .toRotationMatrix();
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
    data.source.colors_.assign(data.source.points_.size(), kSourceColor);
    data.target.colors_.assign(data.target.points_.size(), kTargetColor);
    return data;
}

void EstimateNormals(open3d::geometry::PointCloud& cloud,
                     double radius,
                     int max_nn,
                     const Eigen::Vector3d& direction) {
    cloud.EstimateNormals(
            open3d::geometry::KDTreeSearchParamHybrid(radius, max_nn));
    cloud.OrientNormalsToAlignWithDirection(direction);
}

std::pair<double, double> PoseError(const Eigen::Matrix4d& estimate,
                                    const Eigen::Matrix4d& ground_truth) {
    const Eigen::Matrix4d delta = ground_truth.inverse() * estimate;
    const double cosine = std::clamp(
            (delta.block<3, 3>(0, 0).trace() - 1.0) * 0.5, -1.0, 1.0);
    const double angle = std::acos(cosine) * 180.0 / kPi;
    const double translation = delta.block<3, 1>(0, 3).norm();
    return {angle, translation};
}

Metrics Evaluate(const std::string& stage,
                 const Dataset& data,
                 const Eigen::Matrix4d& transformation) {
    const auto result = open3d::pipelines::registration::EvaluateRegistration(
            data.source, data.target, kEvaluationDistance, transformation);
    const auto error = PoseError(transformation, data.ground_truth);
    return {stage, result.fitness_, result.inlier_rmse_,
            static_cast<int>(result.correspondence_set_.size()), error.first,
            error.second};
}

std::vector<Metrics> EvaluateStages(
        const Dataset& data, const std::vector<Stage>& stages) {
    std::vector<Metrics> metrics;
    for (const Stage& stage : stages) {
        metrics.push_back(Evaluate(stage.name, data, stage.transformation));
    }
    return metrics;
}

void WriteOutputs(const std::filesystem::path& output_dir,
                  const Dataset& data,
                  const std::vector<Stage>& stages,
                  const std::vector<Metrics>& metrics) {
    std::filesystem::create_directories(output_dir);
    open3d::io::WritePointCloud((output_dir / "2_nube_destino.ply").string(),
                                data.target, true);
    for (const Stage& stage : stages) {
        open3d::geometry::PointCloud aligned = data.source;
        aligned.Transform(stage.transformation);
        open3d::io::WritePointCloud(
                (output_dir / ("2_origen_" + stage.name + ".ply")).string(),
                aligned, true);
    }

    std::ofstream metrics_file(output_dir / "2_metricas_registro.csv");
    metrics_file << "etapa,fitness,inlier_rmse_m,correspondencias,"
                    "error_rotacion_deg,error_traslacion_m\n"
                 << std::fixed << std::setprecision(6);
    for (const Metrics& row : metrics) {
        metrics_file << row.stage << ',' << row.fitness << ','
                     << row.inlier_rmse << ',' << row.correspondences << ','
                     << row.rotation_error_deg << ','
                     << row.translation_error_m << '\n';
    }

    std::ofstream transformations_file(output_dir / "2_transformaciones.csv");
    transformations_file << "etapa,fila,m00,m01,m02,m03\n"
                         << std::fixed << std::setprecision(8);
    for (const Stage& stage : stages) {
        for (int row = 0; row < 4; ++row) {
            transformations_file << stage.name << ',' << row;
            for (int column = 0; column < 4; ++column) {
                transformations_file << ',' << stage.transformation(row, column);
            }
            transformations_file << '\n';
        }
    }
}

void PrintMetric(const Metrics& metric) {
    std::cout << metric.stage << ": fitness=" << std::fixed
              << std::setprecision(3) << metric.fitness << "; RMSE="
              << std::setprecision(5) << metric.inlier_rmse
              << " m; correspondencias=" << metric.correspondences
              << "; error pose=" << std::setprecision(3)
              << metric.rotation_error_deg << " deg / "
              << std::setprecision(5) << metric.translation_error_m << " m\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output_dir = "salidas-registro-cpp";
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--salida" && index + 1 < argc) {
                output_dir = argv[++index];
            } else if (argument == "--ayuda" || argument == "--help") {
                std::cout << "Uso: 2_registrar_nubes_ransac_icp "
                             "[--salida DIRECTORIO]\n";
                return 0;
            } else {
                throw std::invalid_argument("Argumento no reconocido: " +
                                            argument);
            }
        }

        Dataset data = CreateScene();
        auto source_coarse = data.source.VoxelDownSample(kVoxelSize);
        auto target_coarse = data.target.VoxelDownSample(kVoxelSize);
        const Eigen::Vector3d source_direction(0.0, 0.0, 1.0);
        const Eigen::Vector3d target_direction =
                data.ground_truth.block<3, 3>(0, 0) * source_direction;
        EstimateNormals(*source_coarse, kVoxelSize * 2.0, 40,
                        source_direction);
        EstimateNormals(*target_coarse, kVoxelSize * 2.0, 40,
                        target_direction);
        const auto source_feature =
                open3d::pipelines::registration::ComputeFPFHFeature(
                        *source_coarse,
                        open3d::geometry::KDTreeSearchParamHybrid(
                                kVoxelSize * 5.0, 100));
        const auto target_feature =
                open3d::pipelines::registration::ComputeFPFHFeature(
                        *target_coarse,
                        open3d::geometry::KDTreeSearchParamHybrid(
                                kVoxelSize * 5.0, 100));

        open3d::utility::random::Seed(kRandomSeed);
        registration::CorrespondenceCheckerBasedOnEdgeLength edge_checker(0.9);
        registration::CorrespondenceCheckerBasedOnDistance distance_checker(
                kGlobalDistance);
        const std::vector<std::reference_wrapper<const registration::CorrespondenceChecker>>
                checkers = {edge_checker, distance_checker};
        const auto global_result =
                registration::RegistrationRANSACBasedOnFeatureMatching(
                        *source_coarse, *target_coarse, *source_feature,
                        *target_feature, true, kGlobalDistance,
                        registration::TransformationEstimationPointToPoint(false),
                        3, checkers,
                        registration::RANSACConvergenceCriteria(
                                kRansacMaxIterations, 1.0));

        const Eigen::Matrix4d initial = Eigen::Matrix4d::Identity();
        const registration::ICPConvergenceCriteria criteria(
                1e-6, 1e-6, kMaxIterations);
        const auto bad_icp = registration::RegistrationICP(
                data.source, data.target, kEvaluationDistance, initial,
                registration::TransformationEstimationPointToPoint(), criteria);
        const auto p2p_coarse = registration::RegistrationICP(
                *source_coarse, *target_coarse, kCoarseIcpDistance,
                global_result.transformation_,
                registration::TransformationEstimationPointToPoint(), criteria);
        const auto p2p_fine = registration::RegistrationICP(
                data.source, data.target, kFineIcpDistance,
                p2p_coarse.transformation_,
                registration::TransformationEstimationPointToPoint(), criteria);

        EstimateNormals(data.target, kNormalRadius, 30, target_direction);
        const auto plane_coarse = registration::RegistrationICP(
                *source_coarse, *target_coarse, kCoarseIcpDistance,
                global_result.transformation_,
                registration::TransformationEstimationPointToPlane(), criteria);
        const auto plane_fine = registration::RegistrationICP(
                data.source, data.target, kFineIcpDistance,
                plane_coarse.transformation_,
                registration::TransformationEstimationPointToPlane(), criteria);

        const std::vector<Stage> stages = {
                {"inicial", initial},
                {"icp_mala_inicial", bad_icp.transformation_},
                {"ransac_global", global_result.transformation_},
                {"icp_p2p_grueso", p2p_coarse.transformation_},
                {"icp_p2p_fino", p2p_fine.transformation_},
                {"icp_plane_grueso", plane_coarse.transformation_},
                {"icp_plane_fino", plane_fine.transformation_}};
        const std::vector<Metrics> metrics = EvaluateStages(data, stages);
        WriteOutputs(output_dir, data, stages, metrics);
        for (const Metrics& metric : metrics) PrintMetric(metric);
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
