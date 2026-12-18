#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 400;
constexpr int kHeight = 240;
constexpr int kMinDisparity = 0;
constexpr int kNumDisparities = 32;
constexpr int kBlockSizes[] = {5, 11};

struct Scene {
    cv::Mat left;
    cv::Mat right;
    cv::Mat truth;
    cv::Mat evaluable;
};

struct Metrics {
    int referenceCount = 0;
    int validCount = 0;
    double coverage = 0.0;
    double meanError = 0.0;
    double p90Error = 0.0;
    double withinOnePercent = 0.0;
};

struct Result {
    std::string method;
    int blockSize;
    Metrics metrics;
};

uint32_t textureValue(int x, int y) {
    uint32_t value = static_cast<uint32_t>(x) * 747796405u
                   + static_cast<uint32_t>(y) * 2891336453u + 277803737u;
    value = ((value >> ((value >> 28u) + 4u)) ^ value) * 277803737u;
    value = (value >> 22u) ^ value;
    return 32u + value % 192u;
}

Scene makeScene() {
    Scene scene{cv::Mat(kHeight, kWidth, CV_8UC1),
                cv::Mat::zeros(kHeight, kWidth, CV_8UC1),
                cv::Mat(kHeight, kWidth, CV_16SC1, cv::Scalar(8)),
                cv::Mat::zeros(kHeight, kWidth, CV_8UC1)};
    for (int y = 0; y < kHeight; ++y) {
        auto* left = scene.left.ptr<uint8_t>(y);
        auto* truth = scene.truth.ptr<int16_t>(y);
        for (int x = 0; x < kWidth; ++x) {
            int value = static_cast<int>(textureValue(x, y));
            if (x >= 35 && x < 125 && y >= 38 && y < 112) {
                value = 118;
            } else if (x >= 145 && x < 225 && y >= 38 && y < 112) {
                value = ((x / 6) % 2 == 0) ? 55 : 205;
            }
            if (x >= 235 && x < 307 && y >= 92 && y < 192) {
                value = static_cast<int>(textureValue(x + 97, y + 31));
                truth[x] = 16;
            }
            if (x >= 350 && x < 357 && y >= 62 && y < 218) {
                value = ((x + y) % 3 == 0) ? 70 : 238;
                truth[x] = 14;
            }
            left[x] = static_cast<uint8_t>(value);
        }
    }

    cv::Mat rightDisparity(kHeight, kWidth, CV_16SC1, cv::Scalar(-1));
    for (int y = 0; y < kHeight; ++y) {
        const auto* left = scene.left.ptr<uint8_t>(y);
        const auto* truth = scene.truth.ptr<int16_t>(y);
        auto* right = scene.right.ptr<uint8_t>(y);
        auto* z = rightDisparity.ptr<int16_t>(y);
        for (int x = 0; x < kWidth; ++x) {
            const int disparity = truth[x];
            const int xr = x - disparity;
            if (xr >= 0 && xr < kWidth && disparity >= z[xr]) {
                right[xr] = left[x];
                z[xr] = static_cast<int16_t>(disparity);
            }
        }
    }

    for (int y = 0; y < kHeight; ++y) {
        const auto* truth = scene.truth.ptr<int16_t>(y);
        const auto* z = rightDisparity.ptr<int16_t>(y);
        auto* mask = scene.evaluable.ptr<uint8_t>(y);
        for (int x = 0; x < kWidth; ++x) {
            const int xr = x - truth[x];
            const bool inside = x >= 20 && x < kWidth - 20
                             && xr >= 20 && xr < kWidth - 20;
            mask[x] = inside && z[xr] == truth[x] ? 255 : 0;
        }
    }
    return scene;
}

Metrics evaluate(const cv::Mat& raw, const Scene& scene) {
    Metrics metrics;
    std::vector<double> errors;
    int withinOne = 0;
    for (int y = 0; y < kHeight; ++y) {
        const auto* rawRow = raw.ptr<int16_t>(y);
        const auto* truth = scene.truth.ptr<int16_t>(y);
        const auto* mask = scene.evaluable.ptr<uint8_t>(y);
        for (int x = 0; x < kWidth; ++x) {
            if (!mask[x]) continue;
            ++metrics.referenceCount;
            const double disparity = static_cast<double>(rawRow[x]) / 16.0;
            const bool valid = rawRow[x] > (kMinDisparity - 1) * 16
                            && disparity >= kMinDisparity
                            && disparity < kMinDisparity + kNumDisparities;
            if (!valid) continue;
            ++metrics.validCount;
            const double error = std::abs(disparity - truth[x]);
            errors.push_back(error);
            if (error <= 1.0) ++withinOne;
        }
    }
    if (metrics.referenceCount == 0 || errors.empty()) return metrics;
    metrics.coverage = 100.0 * metrics.validCount / metrics.referenceCount;
    double sum = 0.0;
    for (const double error : errors) sum += error;
    metrics.meanError = sum / errors.size();
    std::sort(errors.begin(), errors.end());
    const size_t p90Index = static_cast<size_t>(std::ceil(0.90 * errors.size())) - 1;
    metrics.p90Error = errors[p90Index];
    metrics.withinOnePercent = 100.0 * withinOne / metrics.referenceCount;
    return metrics;
}

void addRow(std::ofstream& csv, std::vector<Result>& results,
            const std::string& method, int blockSize,
            const cv::Ptr<cv::StereoMatcher>& matcher, const Scene& scene) {
    cv::Mat raw;
    matcher->compute(scene.left, scene.right, raw);
    const Metrics metrics = evaluate(raw, scene);
    results.push_back({method, blockSize, metrics});
    csv << method << ',' << blockSize << ',' << kMinDisparity << ".."
        << (kMinDisparity + kNumDisparities - 1) << ',' << metrics.referenceCount << ','
        << std::fixed << std::setprecision(6) << metrics.coverage << ','
        << metrics.meanError << ',' << metrics.p90Error << ','
        << metrics.withinOnePercent << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    std::locale::global(std::locale::classic());
    const fs::path output = argc > 1 ? fs::path(argv[1]) : fs::current_path();
    fs::create_directories(output);
    const Scene scene = makeScene();
    std::ofstream csv(output / "3_metricas_disparidad_cpp.csv");
    if (!csv) {
        std::cerr << "No se pudo crear el CSV en " << output << '\n';
        return 1;
    }
    csv << "metodo,tamano_ventana_px,rango_disparidad_px,muestras_referencia,"
           "cobertura_pct,error_medio_px,error_p90_px,acierto_1px_pct_referencia\n";

    std::vector<Result> results;
    for (const int blockSize : kBlockSizes) {
        auto bm = cv::StereoBM::create(kNumDisparities, blockSize);
        bm->setMinDisparity(kMinDisparity);
        bm->setPreFilterSize(9);
        bm->setPreFilterCap(31);
        bm->setTextureThreshold(0);
        bm->setUniquenessRatio(10);
        bm->setSpeckleWindowSize(0);
        bm->setDisp12MaxDiff(1);
        addRow(csv, results, "StereoBM", blockSize, bm, scene);

        auto sgbm = cv::StereoSGBM::create(
            kMinDisparity, kNumDisparities, blockSize,
            8 * blockSize * blockSize, 32 * blockSize * blockSize,
            1, 31, 10, 0, 2, cv::StereoSGBM::MODE_SGBM);
        addRow(csv, results, "StereoSGBM", blockSize, sgbm, scene);
    }
    csv.close();

    std::cout << "OpenCV " << CV_VERSION << "; referencia evaluable: "
              << results.front().metrics.referenceCount << " px\n";
    for (const auto& result : results) {
        std::cout << result.method << " ventana=" << result.blockSize
                  << ": cobertura=" << std::fixed << std::setprecision(2)
                  << result.metrics.coverage << "%, MAE=" << std::setprecision(3)
                  << result.metrics.meanError << " px, p90=" << result.metrics.p90Error
                  << " px\n";
    }
    std::cout << "CSV: " << (output / "3_metricas_disparidad_cpp.csv") << '\n';
    return 0;
}
