#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 640;
constexpr int kHeight = 480;
const cv::Matx33d kK(720.0, 0.0, kWidth / 2.0,
                    0.0, 720.0, kHeight / 2.0,
                    0.0, 0.0, 1.0);
const cv::Vec3d kRvec(0.015, -0.035, 0.008);
const cv::Vec3d kTranslation(-0.35, 0.01, 0.03);

struct Correspondences {
    std::vector<cv::Point2d> first;
    std::vector<cv::Point2d> second;
    std::vector<unsigned char> trueMatch;
};

cv::Matx33d skew(const cv::Vec3d& v) {
    return {0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0};
}

cv::Matx33d normalizeMatrix(const cv::Matx33d& matrix) {
    return matrix * (1.0 / cv::norm(cv::Mat(matrix)));
}

std::vector<cv::Point3d> volumePoints(int count, std::uint64_t seed) {
    cv::RNG rng(seed);
    std::vector<cv::Point3d> points;
    points.reserve(count);
    for (int i = 0; i < count; ++i) {
        points.emplace_back(rng.uniform(-2.1, 2.1), rng.uniform(-1.45, 1.45),
                            rng.uniform(4.5, 9.0));
    }
    return points;
}

std::vector<cv::Point2d> project(const std::vector<cv::Point3d>& points,
                                 bool secondCamera) {
    const cv::Matx33d k = kK;
    std::vector<cv::Point2d> pixels;
    cv::projectPoints(points, secondCamera ? kRvec : cv::Vec3d::all(0),
                      secondCamera ? kTranslation : cv::Vec3d::all(0), k,
                      cv::noArray(), pixels);
    return pixels;
}

Correspondences addNoiseAndOutliers(const std::vector<cv::Point3d>& points,
                                    std::uint64_t seed, double outlierFraction) {
    cv::RNG rng(seed);
    Correspondences result{project(points, false), project(points, true),
                           std::vector<unsigned char>(points.size(), 1)};
    for (std::size_t i = 0; i < result.first.size(); ++i) {
        result.first[i].x += rng.gaussian(.35);
        result.first[i].y += rng.gaussian(.35);
        result.second[i].x += rng.gaussian(.35);
        result.second[i].y += rng.gaussian(.35);
    }
    std::vector<int> indices(points.size());
    std::iota(indices.begin(), indices.end(), 0);
    cv::randShuffle(indices, 1.0, &rng);
    const int outlierCount = static_cast<int>(std::lround(outlierFraction * points.size()));
    for (int i = 0; i < outlierCount; ++i) {
        const int index = indices[i];
        result.second[index] = cv::Point2d(rng.uniform(0.0, static_cast<double>(kWidth)),
                                           rng.uniform(0.0, static_cast<double>(kHeight)));
        result.trueMatch[index] = 0;
    }
    return result;
}

double sampsonDistance(const cv::Matx33d& f, const cv::Point2d& p1,
                       const cv::Point2d& p2) {
    const cv::Vec3d x1(p1.x, p1.y, 1.0), x2(p2.x, p2.y, 1.0);
    const cv::Vec3d fx1 = f * x1, ftx2 = f.t() * x2;
    const double numerator = x2.dot(fx1);
    const double denominator = fx1[0] * fx1[0] + fx1[1] * fx1[1] +
                               ftx2[0] * ftx2[0] + ftx2[1] * ftx2[1];
    return numerator * numerator / std::max(denominator, 1e-12);
}

std::vector<double> sampsonValues(const cv::Matx33d& f,
                                  const std::vector<cv::Point2d>& p1,
                                  const std::vector<cv::Point2d>& p2,
                                  const std::vector<unsigned char>* mask = nullptr) {
    std::vector<double> values;
    for (std::size_t i = 0; i < p1.size(); ++i) {
        if (mask && !(*mask)[i]) continue;
        values.push_back(sampsonDistance(f, p1[i], p2[i]));
    }
    return values;
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double position = fraction * (values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(position));
    const auto hi = static_cast<std::size_t>(std::ceil(position));
    return values[lo] + (position - lo) * (values[hi] - values[lo]);
}

void writeRow(std::ofstream& csv, const std::string& scenario, const std::string& model,
              const std::string& threshold, std::size_t count, std::size_t inliers,
              const std::string& precision, const std::string& recall,
              const std::vector<double>& training, const std::string& units,
              const std::vector<double>& holdout = {}) {
    const double trainMedian = percentile(training, .5);
    const double trainP90 = percentile(training, .9);
    const double holdoutMedian = percentile(holdout, .5);
    const double holdoutP90 = percentile(holdout, .9);
    csv << scenario << ',' << model << ',' << threshold << ',' << count << ',' << inliers << ','
        << precision << ',' << recall << ',';
    if (!training.empty()) csv << std::fixed << std::setprecision(6) << trainMedian;
    csv << ',' << units << ',';
    if (!training.empty()) csv << std::fixed << std::setprecision(6) << trainP90;
    csv << ',';
    if (!holdout.empty()) csv << std::fixed << std::setprecision(6) << holdoutMedian;
    csv << ',';
    if (!holdout.empty()) csv << std::fixed << std::setprecision(6) << holdoutP90;
    csv << '\n';
}

void writeGeneralRows(std::ofstream& csv, const Correspondences& data) {
    for (const double threshold : {1.0, 2.0, 4.0}) {
        cv::setRNGSeed(8100 + static_cast<int>(threshold * 10));
        cv::Mat mask;
        const cv::Mat fMat = cv::findFundamentalMat(data.first, data.second, cv::FM_RANSAC,
                                                    threshold, .999, 3000, mask);
        if (fMat.empty() || fMat.rows != 3 || fMat.cols != 3)
            CV_Error(cv::Error::StsNoConv, "No se pudo estimar F con RANSAC");
        const cv::Matx33d f(fMat);
        std::vector<unsigned char> predicted(data.first.size(), 0);
        int inlierCount = 0, truePositive = 0, trueCount = 0;
        for (std::size_t i = 0; i < data.first.size(); ++i) {
            predicted[i] = mask.at<unsigned char>(static_cast<int>(i)) != 0;
            inlierCount += predicted[i];
            trueCount += data.trueMatch[i] != 0;
            truePositive += predicted[i] && data.trueMatch[i];
        }
        const double precision = 100.0 * truePositive / std::max(1, inlierCount);
        const double recall = 100.0 * truePositive / std::max(1, trueCount);
        auto values = sampsonValues(f, data.first, data.second, &predicted);
        writeRow(csv, "volumen_3d", "F_RANSAC", std::to_string(threshold),
                 data.first.size(), inlierCount, cv::format("%.2f", precision),
                 cv::format("%.2f", recall), values, "px2");
    }

    cv::setRNGSeed(8117);
    cv::Mat essentialMask;
    const cv::Mat e = cv::findEssentialMat(data.first, data.second, cv::Mat(kK),
                                            cv::RANSAC, .999, 1.5, 3000, essentialMask);
    if (e.empty()) CV_Error(cv::Error::StsNoConv, "No se pudo estimar E");
    cv::Mat e3 = e.rowRange(0, 3);
    const cv::Matx33d essential(e3);
    const cv::Matx33d kInv = kK.inv();
    const cv::Matx33d fFromE = kInv.t() * essential * kInv;
    std::vector<unsigned char> predicted(data.first.size(), 0);
    int inlierCount = 0, truePositive = 0, trueCount = 0;
    for (std::size_t i = 0; i < data.first.size(); ++i) {
        predicted[i] = essentialMask.at<unsigned char>(static_cast<int>(i)) != 0;
        inlierCount += predicted[i];
        trueCount += data.trueMatch[i] != 0;
        truePositive += predicted[i] && data.trueMatch[i];
    }
    const double precision = 100.0 * truePositive / std::max(1, inlierCount);
    const double recall = 100.0 * truePositive / std::max(1, trueCount);
    auto values = sampsonValues(fFromE, data.first, data.second, &predicted);
    writeRow(csv, "volumen_3d", "E_RANSAC_con_K", "1.5", data.first.size(),
             inlierCount, cv::format("%.2f", precision), cv::format("%.2f", recall),
             values, "px2");
}

void writePlanarRows(std::ofstream& csv) {
    const double planeZ = 6.0;
    const auto plane3d = volumePoints(120, 8201);
    auto planar3d = plane3d;
    cv::RNG rng(8201);
    for (auto& point : planar3d) point.z = planeZ;
    const auto holdout3d = volumePoints(100, 8202);
    auto p1 = project(planar3d, false), p2 = project(planar3d, true);
    auto h1 = project(holdout3d, false), h2 = project(holdout3d, true);
    for (auto& p : p1) { p.x += rng.gaussian(.2); p.y += rng.gaussian(.2); }
    for (auto& p : p2) { p.x += rng.gaussian(.2); p.y += rng.gaussian(.2); }
    for (auto& p : h1) { p.x += rng.gaussian(.2); p.y += rng.gaussian(.2); }
    for (auto& p : h2) { p.x += rng.gaussian(.2); p.y += rng.gaussian(.2); }

    cv::Mat rotationMat;
    cv::Rodrigues(kRvec, rotationMat);
    const cv::Matx33d rotation(rotationMat);
    const cv::Matx33d planeTransform = rotation +
        cv::Matx33d(kTranslation[0] * 0.0, kTranslation[0] * 0.0, kTranslation[0] / planeZ,
                    kTranslation[1] * 0.0, kTranslation[1] * 0.0, kTranslation[1] / planeZ,
                    kTranslation[2] * 0.0, kTranslation[2] * 0.0, kTranslation[2] / planeZ);
    const cv::Matx33d h = kK * planeTransform * kK.inv();
    const cv::Vec3d epipoles[] = {
        cv::Matx33d(kK) * kTranslation,
        cv::Vec3d(kWidth / 2.0, kHeight / 2.0, 1.0),
        cv::Vec3d(kWidth * 1.4, kHeight * .15, 1.0)};
    const char* names[] = {"epipolo_real", "epipolo_centro_imagen", "epipolo_borde"};
    for (int i = 0; i < 3; ++i) {
        const cv::Matx33d f = normalizeMatrix(skew(epipoles[i]) * h);
        const auto train = sampsonValues(f, p1, p2);
        const auto validation = sampsonValues(f, h1, h2);
        writeRow(csv, "plano_vs_puntos_3d_reservados", names[i], "", p1.size(), p1.size(),
                 "", "", train, "px2", validation);
    }
}

void writeMetrics(const fs::path& output, const Correspondences& data) {
    std::ofstream csv(output / "1_metricas_cpp.csv");
    csv.imbue(std::locale::classic());
    csv << "escenario,modelo,umbral_px,correspondencias,inliers,precision_inliers_pct,recall_inliers_pct,sampson_mediana,sampson_unidad,sampson_p90,holdout_sampson_mediana,holdout_sampson_p90\n";
    writeGeneralRows(csv, data);
    writePlanarRows(csv);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? argv[1] : fs::current_path();
        fs::create_directories(output);
        const auto data = addNoiseAndOutliers(volumePoints(180, 8101), 8102, .22);
        writeMetrics(output, data);
        std::cout << "Correspondencias 3D: " << data.first.size()
                  << " | CSV guardado en " << (output / "1_metricas_cpp.csv") << '\n';
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
