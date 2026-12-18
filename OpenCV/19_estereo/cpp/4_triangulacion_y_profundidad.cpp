#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 400;
constexpr int kHeight = 240;
constexpr double kFx = 320.0;
constexpr double kFy = 320.0;
constexpr double kBaseline = 0.12;
constexpr double kCx = (kWidth - 1) / 2.0;
constexpr double kCy = (kHeight - 1) / 2.0;

struct Rig {
    cv::Mat k;
    cv::Mat rotation;
    cv::Mat translation;
    cv::Mat p1;
    cv::Mat p2;
    cv::Mat q;
};

struct Summary {
    std::string label;
    int validCount = 0;
    double coverage = 0.0;
    double mae = 0.0;
    double rmse = 0.0;
    double p90 = 0.0;
    double relativeMean = 0.0;
};

struct SparseRow {
    int point = 0;
    cv::Point2d left;
    cv::Point2d right;
    cv::Vec3d truth;
    cv::Vec3d estimate;
    double error3d = 0.0;
    double reprojectionRms = 0.0;
};

Rig makeRig(double focalScale = 1.0, double baselineScale = 1.0) {
    Rig rig;
    rig.k = (cv::Mat_<double>(3, 3) << kFx * focalScale, 0.0, kCx,
              0.0, kFy * focalScale, kCy, 0.0, 0.0, 1.0);
    rig.rotation = cv::Mat::eye(3, 3, CV_64F);
    rig.translation = (cv::Mat_<double>(3, 1) << -kBaseline * baselineScale, 0.0, 0.0);
    cv::Mat d = cv::Mat::zeros(5, 1, CV_64F);
    cv::Mat r1, r2;
    cv::stereoRectify(rig.k, d, rig.k, d, cv::Size(kWidth, kHeight),
                      rig.rotation, rig.translation, r1, r2,
                      rig.p1, rig.p2, rig.q, cv::CALIB_ZERO_DISPARITY, 0.0,
                      cv::Size(kWidth, kHeight));
    return rig;
}

void makeReference(cv::Mat& depth, cv::Mat& disparity, cv::Mat& valid) {
    depth = cv::Mat(kHeight, kWidth, CV_32F, cv::Scalar(4.8F));
    depth(cv::Rect(48, 38, 109, 128)).setTo(3.2F);
    depth(cv::Rect(222, 82, 83, 123)).setTo(1.92F);
    for (int y = 25; y < 72; ++y)
        for (int x = 275; x < 365; ++x)
            depth.at<float>(y, x) = 2.55F + 0.003F * static_cast<float>(x - 275);

    disparity = cv::Mat(kHeight, kWidth, CV_32F);
    valid = cv::Mat(kHeight, kWidth, CV_8U, cv::Scalar(255));
    for (int y = 0; y < kHeight; ++y) {
        auto* z = depth.ptr<float>(y);
        auto* d = disparity.ptr<float>(y);
        auto* mask = valid.ptr<uint8_t>(y);
        for (int x = 0; x < kWidth; ++x) {
            d[x] = static_cast<float>(kFx * kBaseline / z[x]);
            if (x < 18 || x >= kWidth - 18 || y < 12 || y >= kHeight - 12 ||
                (x >= 190 && x < 196 && y >= 50 && y < 200))
                mask[x] = 0;
        }
    }
}

cv::Mat makeNoise(float amplitude) {
    cv::Mat noise(kHeight, kWidth, CV_32F);
    for (int y = 0; y < kHeight; ++y) {
        auto* row = noise.ptr<float>(y);
        for (int x = 0; x < kWidth; ++x) {
            const double pattern = std::sin(x * 0.071 + y * 0.037) *
                                   std::cos(y * 0.053 - x * 0.019);
            row[x] = amplitude * static_cast<float>(pattern);
        }
    }
    return noise;
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::ceil(fraction * values.size())) - 1;
    return values[std::min(index, values.size() - 1)];
}

Summary summarize(const std::string& label, const cv::Mat& disparity,
                  const Rig& rig, const cv::Mat& trueDepth, const cv::Mat& valid) {
    cv::Mat points;
    cv::reprojectImageTo3D(disparity, points, rig.q, false, CV_32F);
    std::vector<double> errors, relative;
    int referenceCount = 0;
    for (int y = 0; y < kHeight; ++y) {
        const auto* zTrue = trueDepth.ptr<float>(y);
        const auto* mask = valid.ptr<uint8_t>(y);
        const auto* xyz = points.ptr<cv::Vec3f>(y);
        for (int x = 0; x < kWidth; ++x) {
            if (!mask[x]) continue;
            ++referenceCount;
            const double z = xyz[x][2];
            if (!std::isfinite(z) || z <= 0.0) continue;
            const double error = std::abs(z - zTrue[x]);
            errors.push_back(error);
            relative.push_back(100.0 * error / zTrue[x]);
        }
    }
    Summary summary;
    summary.label = label;
    summary.validCount = static_cast<int>(errors.size());
    summary.coverage = 100.0 * errors.size() / referenceCount;
    double squared = 0.0;
    for (const double error : errors) {
        summary.mae += error;
        squared += error * error;
    }
    summary.mae /= errors.size();
    summary.rmse = std::sqrt(squared / errors.size());
    summary.p90 = percentile(errors, 0.90);
    for (const double error : relative) summary.relativeMean += error;
    summary.relativeMean /= relative.size();
    return summary;
}

std::vector<SparseRow> triangulateSamples(const Rig& rig) {
    const std::vector<cv::Vec3d> truth{
        { (180.0 - kCx) * 4.8 / kFx, (30.0 - kCy) * 4.8 / kFy, 4.8 },
        { (112.0 - kCx) * 3.2 / kFx, (138.0 - kCy) * 3.2 / kFy, 3.2 },
        { (258.0 - kCx) * 1.92 / kFx, (140.0 - kCy) * 1.92 / kFy, 1.92 },
        { (327.0 - kCx) * 2.706 / kFx, (50.0 - kCy) * 2.706 / kFy, 2.706 },
        { (184.0 - kCx) * 4.8 / kFx, (190.0 - kCy) * 4.8 / kFy, 4.8 },
        { (340.0 - kCx) * 4.8 / kFx, (185.0 - kCy) * 4.8 / kFy, 4.8 }};
    std::vector<cv::Point2d> left, right;
    for (const auto& p : truth) {
        left.emplace_back(kFx * p[0] / p[2] + kCx, kFy * p[1] / p[2] + kCy);
        right.emplace_back(kFx * (p[0] - kBaseline) / p[2] + kCx,
                           kFy * p[1] / p[2] + kCy);
    }
    cv::Mat pointsLeft(2, static_cast<int>(left.size()), CV_64F);
    cv::Mat pointsRight(2, static_cast<int>(right.size()), CV_64F);
    for (size_t i = 0; i < left.size(); ++i) {
        pointsLeft.at<double>(0, static_cast<int>(i)) = left[i].x;
        pointsLeft.at<double>(1, static_cast<int>(i)) = left[i].y;
        pointsRight.at<double>(0, static_cast<int>(i)) = right[i].x;
        pointsRight.at<double>(1, static_cast<int>(i)) = right[i].y;
    }
    cv::Mat homogeneous;
    cv::triangulatePoints(rig.p1, rig.p2, pointsLeft, pointsRight, homogeneous);
    std::vector<SparseRow> rows;
    for (size_t i = 0; i < left.size(); ++i) {
        const double w = homogeneous.at<double>(3, static_cast<int>(i));
        const cv::Vec3d estimate(homogeneous.at<double>(0, static_cast<int>(i)) / w,
                                 homogeneous.at<double>(1, static_cast<int>(i)) / w,
                                 homogeneous.at<double>(2, static_cast<int>(i)) / w);
        auto project = [](const cv::Mat& p, const cv::Vec3d& xyz) {
            const cv::Matx<double, 4, 1> h(xyz[0], xyz[1], xyz[2], 1.0);
            cv::Mat result = p * cv::Mat(h);
            return cv::Point2d(result.at<double>(0) / result.at<double>(2),
                               result.at<double>(1) / result.at<double>(2));
        };
        const cv::Point2d reprojLeft = project(rig.p1, estimate);
        const cv::Point2d reprojRight = project(rig.p2, estimate);
        const double squared = cv::norm(reprojLeft - left[i]) * cv::norm(reprojLeft - left[i]) +
                               cv::norm(reprojRight - right[i]) * cv::norm(reprojRight - right[i]);
        const double error = cv::norm(estimate - truth[i]);
        rows.push_back({static_cast<int>(i + 1), left[i], right[i], truth[i], estimate,
                        error, std::sqrt(squared / 4.0)});
    }
    return rows;
}

void writeSummaryCsv(const fs::path& path, const std::vector<Summary>& rows) {
    std::ofstream file(path);
    file.imbue(std::locale::classic());
    file << "caso,muestras_validas,cobertura_pct,error_profundidad_medio_m,"
            "error_profundidad_rmse_m,error_profundidad_p90_m,error_relativo_medio_pct,ancho_px,alto_px\n";
    for (const auto& row : rows)
        file << row.label << ',' << row.validCount << ',' << std::fixed << std::setprecision(6)
             << row.coverage << ',' << row.mae << ',' << row.rmse << ',' << row.p90 << ','
             << row.relativeMean << ',' << kWidth << ',' << kHeight << '\n';
}

void writeSparseCsv(const fs::path& path, const std::vector<SparseRow>& rows) {
    std::ofstream file(path);
    file.imbue(std::locale::classic());
    file << "punto,u_izquierda_px,v_izquierda_px,u_derecha_px,v_derecha_px,"
            "x_real_m,y_real_m,z_real_m,x_estimado_m,y_estimado_m,z_estimado_m,"
            "error_3d_m,error_reproyeccion_rms_px\n";
    for (const auto& row : rows)
        file << row.point << ',' << std::fixed << std::setprecision(8)
             << row.left.x << ',' << row.left.y << ',' << row.right.x << ',' << row.right.y << ','
             << row.truth[0] << ',' << row.truth[1] << ',' << row.truth[2] << ','
             << row.estimate[0] << ',' << row.estimate[1] << ',' << row.estimate[2] << ','
             << row.error3d << ',' << row.reprojectionRms << '\n';
}

int writePly(const fs::path& path, const cv::Mat& points, const cv::Mat& valid) {
    int count = 0;
    for (int y = 0; y < kHeight; y += 2)
        for (int x = 0; x < kWidth; x += 2) {
            const auto xyz = points.at<cv::Vec3f>(y, x);
            if (valid.at<uint8_t>(y, x) && std::isfinite(xyz[2]) && xyz[2] > 0) ++count;
        }
    std::ofstream file(path);
    file.imbue(std::locale::classic());
    file << "ply\nformat ascii 1.0\nelement vertex " << count
         << "\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    for (int y = 0; y < kHeight; y += 2)
        for (int x = 0; x < kWidth; x += 2) {
            const auto xyz = points.at<cv::Vec3f>(y, x);
            if (!valid.at<uint8_t>(y, x) || !std::isfinite(xyz[2]) || xyz[2] <= 0) continue;
            const double t = std::clamp((xyz[2] - 1.8) / 3.0, 0.0, 1.0);
            const int red = static_cast<int>(30 + 210 * t);
            const int green = static_cast<int>(225 - 150 * t);
            const int blue = static_cast<int>(245 - 205 * t);
            file << std::fixed << std::setprecision(7) << xyz[0] << ' ' << xyz[1] << ' '
                 << xyz[2] << ' ' << red << ' ' << green << ' ' << blue << '\n';
        }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    std::locale::global(std::locale::classic());
    const fs::path output = argc > 1 ? argv[1] : fs::current_path();
    fs::create_directories(output);
    cv::Mat trueDepth, disparity, valid;
    makeReference(trueDepth, disparity, valid);
    const Rig rig = makeRig();
    int referenceCount = cv::countNonZero(valid);
    std::vector<Summary> summaries;
    summaries.push_back(summarize("ideal", disparity, rig, trueDepth, valid));
    for (const float amount : {0.25F, 0.5F, 1.0F}) {
        cv::Mat measured = disparity + makeNoise(amount);
        summaries.push_back(summarize("ruido_disparidad_" + cv::format("%.2f", amount) + "px",
                                      measured, rig, trueDepth, valid));
    }
    summaries.push_back(summarize("calibracion_focal_mas_1pct", disparity,
                                  makeRig(1.01, 1.0), trueDepth, valid));
    summaries.push_back(summarize("calibracion_baseline_menos_1pct", disparity,
                                  makeRig(1.0, 0.99), trueDepth, valid));
    summaries.push_back(summarize("calibracion_f_y_B_mas_1pct", disparity,
                                  makeRig(1.01, 1.01), trueDepth, valid));
    writeSummaryCsv(output / "4_metricas_profundidad_cpp.csv", summaries);

    cv::Mat points;
    cv::reprojectImageTo3D(disparity, points, rig.q, false, CV_32F);
    const int cloudCount = writePly(output / "4_nube_inicial_cpp.ply", points, valid);
    const auto sparse = triangulateSamples(rig);
    writeSparseCsv(output / "4_puntos_triangulados_cpp.csv", sparse);
    double denseError = 0.0, maxSparseError = 0.0, maxReprojection = 0.0;
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
            if (valid.at<uint8_t>(y, x))
                denseError += std::abs(points.at<cv::Vec3f>(y, x)[2] - trueDepth.at<float>(y, x));
    denseError /= referenceCount;
    for (const auto& row : sparse) {
        maxSparseError = std::max(maxSparseError, row.error3d);
        maxReprojection = std::max(maxReprojection, row.reprojectionRms);
    }
    std::cout << "OpenCV " << CV_VERSION << "; f=" << kFx << " px; B=" << kBaseline
              << " m; referencias válidas=" << referenceCount << '\n';
    std::cout << "reprojectImageTo3D/Q: error Z ideal medio=" << std::scientific << denseError
              << " m; nube PLY=" << cloudCount << " puntos\n";
    std::cout << "triangulatePoints: error 3D máximo=" << maxSparseError
              << " m; reproyección RMS máxima=" << maxReprojection << " px\n";
    for (const auto& row : summaries)
        std::cout << row.label << ": MAE Z=" << std::fixed << std::setprecision(5)
                  << row.mae << " m; RMSE Z=" << row.rmse << " m; error relativo="
                  << row.relativeMean << "%\n";
    std::cout << "Resultados: " << output << '\n';
    return 0;
}
