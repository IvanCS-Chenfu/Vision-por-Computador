#include <open3d/Open3D.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

Eigen::Matrix4d MakeRigidTransform(const Eigen::Vector3d& axis,
                                   double angle_radians,
                                   const Eigen::Vector3d& translation) {
    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    transform.block<3, 3>(0, 0) =
            Eigen::AngleAxisd(angle_radians, axis.normalized()).toRotationMatrix();
    transform.block<3, 1>(0, 3) = translation;
    return transform;
}

open3d::geometry::PointCloud MakeCloud(
        const std::vector<Eigen::Vector3d>& points) {
    open3d::geometry::PointCloud cloud;
    cloud.points_ = points;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const double index = static_cast<double>(i);
        cloud.colors_.emplace_back(0.15 + 0.14 * index, 0.25 + 0.08 * index,
                                   0.85 - 0.12 * index);
    }
    return cloud;
}

double MaxPointError(const std::vector<Eigen::Vector3d>& expected,
                     const std::vector<Eigen::Vector3d>& actual) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("La cantidad de puntos no coincide");
    }
    double maximum = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        maximum = std::max(maximum, (expected[i] - actual[i]).norm());
    }
    return maximum;
}

Eigen::Vector3d TransformPoint(const Eigen::Matrix4d& transform,
                              const Eigen::Vector3d& point) {
    return (transform * Eigen::Vector4d(point.x(), point.y(), point.z(), 1.0))
            .head<3>();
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
                        "Uso: transformaciones_marcos [--salida CARPETA] "
                        "[--visualizar]");
            }
        }
        std::filesystem::create_directories(output_dir);

        // Convención: mano derecha, metros y vectores columna. T_AB lleva B a A.
        const Eigen::Matrix4d transform_ab = MakeRigidTransform(
                Eigen::Vector3d::UnitX(), -kPi / 2.0,
                Eigen::Vector3d(1.0, 0.5, 0.2));
        const Eigen::Matrix4d transform_bc = MakeRigidTransform(
                Eigen::Vector3d::UnitZ(), kPi / 2.0,
                Eigen::Vector3d(0.4, 0.1, 0.2));
        const Eigen::Matrix4d transform_ac = transform_ab * transform_bc;

        const std::vector<Eigen::Vector3d> points_c = {
                {0.20, 0.10, 0.30}, {0.80, 0.10, 0.30}, {0.20, 0.55, 0.30},
                {0.20, 0.10, 0.85}, {0.72, 0.38, 0.62}};
        auto cloud_local = MakeCloud(points_c);
        auto cloud_sequential = MakeCloud(points_c);
        cloud_sequential.Transform(transform_bc);
        cloud_sequential.Transform(transform_ab);
        auto cloud_composed = MakeCloud(points_c);
        cloud_composed.Transform(transform_ac);

        const double composition_error =
                MaxPointError(cloud_sequential.points_, cloud_composed.points_);
        auto cloud_recovered = MakeCloud(cloud_composed.points_);
        cloud_recovered.Transform(transform_ac.inverse());
        const double inverse_error =
                MaxPointError(points_c, cloud_recovered.points_);
        const Eigen::Matrix4d wrong_order = transform_bc * transform_ab;
        std::vector<Eigen::Vector3d> wrong_order_points;
        wrong_order_points.reserve(points_c.size());
        for (const auto& point : points_c) {
            wrong_order_points.push_back(TransformPoint(wrong_order, point));
        }
        const double order_difference =
                MaxPointError(cloud_composed.points_, wrong_order_points);
        const Eigen::Matrix3d rotation = transform_ac.topLeftCorner<3, 3>();
        if (!(rotation.transpose() * rotation)
                     .isApprox(Eigen::Matrix3d::Identity(), 1e-12) ||
            std::abs(rotation.determinant() - 1.0) > 1e-12) {
            throw std::runtime_error(
                    "La parte rotacional no conserva longitudes y orientación");
        }
        if (composition_error > 1e-12 || inverse_error > 1e-12) {
            throw std::runtime_error(
                    "La composición o la inversión no recuperó los puntos");
        }
        if (order_difference < 0.1) {
            throw std::runtime_error(
                    "El ejemplo no distingue el orden de composición");
        }

        const Eigen::Vector3d point_c = points_c.front();
        const Eigen::Vector3d point_b = TransformPoint(transform_bc, point_c);
        const Eigen::Vector3d point_a = TransformPoint(transform_ab, point_b);
        std::cout << std::setprecision(9)
                  << "Convención: mano derecha, metros, vectores columna\n"
                  << "T_AB: convierte coordenadas B -> A\n"
                  << transform_ab << "\nT_BC: convierte coordenadas C -> B\n"
                  << transform_bc << "\nT_AC = T_AB * T_BC: convierte C -> A\n"
                  << transform_ac << "\np_C=" << point_c.transpose()
                  << ", p_B=" << point_b.transpose()
                  << ", p_A=" << point_a.transpose() << '\n'
                  << "Error máximo composición/secuencia: " << composition_error
                  << " m\nError máximo al aplicar la inversa: " << inverse_error
                  << " m\nDiferencia al invertir el orden: " << order_difference
                  << " m\n";

        const auto local_path = output_dir / "2_nube_marco_C.ply";
        const auto global_path = output_dir / "2_nube_marco_A.ply";
        const auto matrix_path = output_dir / "2_transformacion_T_AC.txt";
        if (!open3d::io::WritePointCloud(local_path.string(), cloud_local, true) ||
            !open3d::io::WritePointCloud(global_path.string(), cloud_composed, true)) {
            throw std::runtime_error("No se pudo escribir una nube PLY");
        }
        std::ofstream matrix_file(matrix_path);
        if (!matrix_file) {
            throw std::runtime_error("No se pudo escribir la matriz T_AC");
        }
        matrix_file << std::fixed << std::setprecision(12) << transform_ac << '\n';
        std::cout << "Nube en C: " << std::filesystem::absolute(local_path)
                  << "\nNube transformada a A: "
                  << std::filesystem::absolute(global_path)
                  << "\nMatriz T_AC: " << std::filesystem::absolute(matrix_path)
                  << '\n';

        if (visualize) {
            auto frame_a = open3d::geometry::TriangleMesh::CreateCoordinateFrame(
                    0.35);
            auto frame_c_in_a =
                    open3d::geometry::TriangleMesh::CreateCoordinateFrame(0.30);
            frame_c_in_a->Transform(transform_ac);
            open3d::visualization::DrawGeometries(
                    {std::make_shared<open3d::geometry::PointCloud>(cloud_composed),
                     frame_a, frame_c_in_a},
                    "Nube expresada en A y marco C transformado a A");
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
