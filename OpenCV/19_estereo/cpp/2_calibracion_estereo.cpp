#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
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
constexpr int kBoardX = 7;
constexpr int kBoardY = 6;
constexpr int kViewCount = 18;
constexpr int kSampleView = 6;
constexpr double kSquareMeters = 0.026;
const cv::Matx33d kK1(710.0, 0.0, 319.5, 0.0, 715.0, 239.5, 0.0, 0.0, 1.0);
const cv::Matx33d kK2(728.0, 0.0, 321.0, 0.0, 722.0, 238.0, 0.0, 0.0, 1.0);
const cv::Vec3d kStereoRvec(0.006, -0.018, 0.025);
const cv::Vec3d kStereoT(-0.120, 0.004, 0.002);
const cv::Size kImageSize(kWidth, kHeight);
const cv::Size kPatternSize(kBoardX, kBoardY);

struct Dataset {
    std::vector<cv::Mat> leftImages;
    std::vector<cv::Mat> rightImages;
    std::vector<std::vector<cv::Point3f>> objectPoints;
    std::vector<std::vector<cv::Point2f>> leftPoints;
    std::vector<std::vector<cv::Point2f>> rightPoints;
};

struct Pose {
    cv::Matx33d rotation;
    cv::Vec3d translation;
};

Pose boardPose(int index) {
    const double i = static_cast<double>(index);
    const cv::Vec3d rvec(0.28 * std::sin(0.55 * i),
                         0.30 * std::sin(0.81 * i + 0.4),
                         0.12 * std::cos(0.47 * i));
    cv::Mat rotationMat;
    cv::Rodrigues(rvec, rotationMat);
    const cv::Matx33d rotation(rotationMat);
    const cv::Vec3d translation(-0.100 + 0.025 * (index % 9),
                                -0.060 + 0.030 * (index % 5),
                                0.68 + 0.055 * (index % 6));
    return {rotation, translation};
}

std::vector<cv::Point3f> boardPoints() {
    std::vector<cv::Point3f> points;
    points.reserve(kBoardX * kBoardY);
    for (int row = 0; row < kBoardY; ++row)
        for (int col = 0; col < kBoardX; ++col)
            points.emplace_back(static_cast<float>(col * kSquareMeters),
                                static_cast<float>(row * kSquareMeters), 0.0F);
    return points;
}

cv::Mat renderBoard(const cv::Matx33d& cameraMatrix,
                   const cv::Matx33d& rotation,
                   const cv::Vec3d& translation) {
    constexpr int squarePixels = 32;
    const int squaresX = kBoardX + 1, squaresY = kBoardY + 1;
    cv::Mat board(squaresY * squarePixels, squaresX * squarePixels, CV_8U,
                  cv::Scalar(245));
    for (int row = 0; row < squaresY; ++row) {
        for (int col = 0; col < squaresX; ++col) {
            if ((row + col) % 2 == 0)
                cv::rectangle(board, cv::Rect(col * squarePixels, row * squarePixels,
                                              squarePixels, squarePixels),
                              cv::Scalar(18), cv::FILLED);
        }
    }

    const double left = -kSquareMeters;
    const double top = -kSquareMeters;
    const double right = kBoardX * kSquareMeters;
    const double bottom = kBoardY * kSquareMeters;
    std::vector<cv::Point3d> outer{{left, top, 0.0}, {right, top, 0.0},
                                   {right, bottom, 0.0}, {left, bottom, 0.0}};
    cv::Mat rvec;
    cv::Rodrigues(rotation, rvec);
    std::vector<cv::Point2d> projected;
    cv::projectPoints(outer, rvec, translation, cv::Mat(cameraMatrix), cv::noArray(), projected);
    const std::vector<cv::Point2f> source{
        {0.0F, 0.0F}, {static_cast<float>(board.cols - 1), 0.0F},
        {static_cast<float>(board.cols - 1), static_cast<float>(board.rows - 1)},
        {0.0F, static_cast<float>(board.rows - 1)}};
    std::vector<cv::Point2f> destination;
    for (const auto& point : projected)
        destination.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    const cv::Mat transform = cv::getPerspectiveTransform(source, destination);
    cv::Mat image(kImageSize, CV_8U, cv::Scalar(185));
    cv::Mat warped, mask;
    cv::warpPerspective(board, warped, transform, kImageSize, cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat sourceMask(board.size(), CV_8U, cv::Scalar(255));
    cv::warpPerspective(sourceMask, mask, transform, kImageSize, cv::INTER_NEAREST,
                        cv::BORDER_CONSTANT, cv::Scalar(0));
    warped.copyTo(image, mask);
    return image;
}

Dataset makeDataset() {
    Dataset data;
    const auto templatePoints = boardPoints();
    for (int index = 0; index < kViewCount; ++index) {
        const Pose board = boardPose(index);
        const cv::Matx33d stereoRotation = [&] {
            cv::Mat matrix;
            cv::Rodrigues(kStereoRvec, matrix);
            return cv::Matx33d(matrix);
        }();
        const cv::Vec3d rightTranslation = stereoRotation * board.translation + kStereoT;
        const cv::Matx33d rightRotation = stereoRotation * board.rotation;
        cv::Mat leftImage = renderBoard(kK1, board.rotation, board.translation);
        cv::Mat rightImage = renderBoard(kK2, rightRotation, rightTranslation);
        std::vector<cv::Point2f> leftCorners, rightCorners;
        const int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
        const bool foundLeft = cv::findChessboardCorners(leftImage, kPatternSize, leftCorners, flags);
        const bool foundRight = cv::findChessboardCorners(rightImage, kPatternSize, rightCorners, flags);
        if (!foundLeft || !foundRight)
            CV_Error(cv::Error::StsNoConv, "No se detectó una pose de tablero en ambas cámaras");
        const cv::TermCriteria subpixel(cv::TermCriteria::EPS | cv::TermCriteria::COUNT,
                                        40, 1e-4);
        cv::cornerSubPix(leftImage, leftCorners, cv::Size(5, 5), cv::Size(-1, -1), subpixel);
        cv::cornerSubPix(rightImage, rightCorners, cv::Size(5, 5), cv::Size(-1, -1), subpixel);
        data.leftImages.push_back(leftImage);
        data.rightImages.push_back(rightImage);
        data.objectPoints.push_back(templatePoints);
        data.leftPoints.push_back(leftCorners);
        data.rightPoints.push_back(rightCorners);
    }
    return data;
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const double position = fraction * (values.size() - 1);
    const auto low = static_cast<std::size_t>(std::floor(position));
    const auto high = static_cast<std::size_t>(std::ceil(position));
    return values[low] + (position - low) * (values[high] - values[low]);
}

std::vector<double> verticalResiduals(
    const std::vector<std::vector<cv::Point2f>>& left,
    const std::vector<std::vector<cv::Point2f>>& right,
    const cv::Mat& k1, const cv::Mat& d1, const cv::Mat& k2, const cv::Mat& d2,
    const cv::Mat& r1, const cv::Mat& r2, const cv::Mat& p1, const cv::Mat& p2,
    int offset = 0) {
    std::vector<double> values;
    for (std::size_t view = 0; view < left.size(); ++view) {
        const std::size_t other = (view + static_cast<std::size_t>(offset)) % right.size();
        std::vector<cv::Point2f> rectLeft, rectRight;
        cv::undistortPoints(left[view], rectLeft, k1, d1, r1, p1);
        cv::undistortPoints(right[other], rectRight, k2, d2, r2, p2);
        for (std::size_t i = 0; i < rectLeft.size(); ++i)
            values.push_back(std::abs(rectLeft[i].y - rectRight[i].y));
    }
    return values;
}

std::vector<double> rawVerticalResiduals(const Dataset& data) {
    std::vector<double> values;
    for (std::size_t view = 0; view < data.leftPoints.size(); ++view)
        for (std::size_t i = 0; i < data.leftPoints[view].size(); ++i)
            values.push_back(std::abs(data.leftPoints[view][i].y - data.rightPoints[view][i].y));
    return values;
}

double commonRoiPercent(const cv::Rect& first, const cv::Rect& second) {
    return 100.0 * (first & second).area() / static_cast<double>(kWidth * kHeight);
}

void drawRoi(cv::Mat& image, const cv::Rect& roi, int xOffset) {
    cv::rectangle(image, cv::Point(roi.x + xOffset, roi.y),
                  cv::Point(roi.x + xOffset + roi.width, roi.y + roi.height),
                  cv::Scalar(40, 170, 65), 2);
}

cv::Mat pairPanel(const cv::Mat& left, const cv::Mat& right,
                  const std::vector<cv::Point2f>& pointsLeft,
                  const std::vector<cv::Point2f>& pointsRight,
                  const std::string& title,
                  const cv::Rect* roiLeft = nullptr, const cv::Rect* roiRight = nullptr) {
    cv::Mat leftColor, rightColor, panel;
    cv::cvtColor(left, leftColor, cv::COLOR_GRAY2BGR);
    cv::cvtColor(right, rightColor, cv::COLOR_GRAY2BGR);
    cv::hconcat(leftColor, rightColor, panel);
    cv::rectangle(panel, cv::Rect(0, 0, 2 * kWidth, 43), cv::Scalar(250, 250, 250), cv::FILLED);
    cv::putText(panel, title, cv::Point(16, 25), cv::FONT_HERSHEY_SIMPLEX,
                .7, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
    for (int y = 60; y < kHeight; y += 60)
        cv::line(panel, cv::Point(0, y), cv::Point(2 * kWidth - 1, y),
                 cv::Scalar(185, 185, 185), 1);
    for (int index = 0; index < 12; ++index) {
        const auto point = static_cast<std::size_t>(index * (pointsLeft.size() - 1) / 11);
        const cv::Point first(cvRound(pointsLeft[point].x), cvRound(pointsLeft[point].y));
        const cv::Point second(kWidth + cvRound(pointsRight[point].x),
                               cvRound(pointsRight[point].y));
        cv::line(panel, first, second, cv::Scalar(25, 115, 220), 1, cv::LINE_AA);
        cv::circle(panel, first, 4, cv::Scalar(45, 80, 225), cv::FILLED, cv::LINE_AA);
        cv::circle(panel, second, 4, cv::Scalar(45, 80, 225), cv::FILLED, cv::LINE_AA);
    }
    if (roiLeft && roiRight) {
        drawRoi(panel, *roiLeft, 0);
        drawRoi(panel, *roiRight, kWidth);
    }
    return panel;
}

void drawBars(cv::Mat& chart, const std::vector<double>& values, int center,
              double maximum, const cv::Scalar& medianColor) {
    constexpr int top = 35, height = 165;
    const double metrics[] = {percentile(values, .5), percentile(values, .9)};
    const cv::Scalar colors[] = {medianColor, cv::Scalar(30, 55, 215)};
    for (int i = 0; i < 2; ++i) {
        const int barHeight = static_cast<int>(std::min(metrics[i], maximum) / maximum * height);
        cv::rectangle(chart, cv::Point(center + (i == 0 ? -18 : 18) - 10,
                                      top + height - barHeight),
                      cv::Point(center + (i == 0 ? -18 : 18) + 10, top + height),
                      colors[i], cv::FILLED);
    }
}

cv::Mat metricChart(const std::vector<double>& raw, const std::vector<double>& rectified,
                    const std::vector<double>& asynchronous) {
    cv::Mat chart(250, 2 * kWidth, CV_8UC3, cv::Scalar(250, 250, 250));
    constexpr int left = 75, top = 35, width = 760, height = 165;
    const double maximum = std::max(5.0, percentile(raw, .9) * 1.15);
    cv::putText(chart, "Residuo vertical de esquinas sincronizadas |y1-y2| (px)",
                cv::Point(18, 24), cv::FONT_HERSHEY_SIMPLEX, .58,
                cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
    cv::line(chart, cv::Point(left, top), cv::Point(left, top + height),
             cv::Scalar(50, 50, 50), 1);
    cv::line(chart, cv::Point(left, top + height), cv::Point(left + width, top + height),
             cv::Scalar(50, 50, 50), 1);
    for (int tick = 0; tick <= static_cast<int>(std::ceil(maximum)); ++tick) {
        const int y = top + height - static_cast<int>(tick / maximum * height);
        cv::line(chart, cv::Point(left, y), cv::Point(left + width, y),
                 cv::Scalar(215, 215, 215), 1);
        cv::putText(chart, std::to_string(tick), cv::Point(40, y + 4),
                    cv::FONT_HERSHEY_SIMPLEX, .38, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    }
    drawBars(chart, raw, left + 180, maximum, cv::Scalar(130, 130, 130));
    drawBars(chart, rectified, left + 490, maximum, cv::Scalar(70, 155, 65));
    cv::putText(chart, "Antes de rectificar", cv::Point(left + 90, top + height + 22),
                cv::FONT_HERSHEY_SIMPLEX, .43, cv::Scalar(25, 25, 25), 1, cv::LINE_AA);
    cv::putText(chart, "Despues de rectificar", cv::Point(left + 390, top + height + 22),
                cv::FONT_HERSHEY_SIMPLEX, .43, cv::Scalar(25, 25, 25), 1, cv::LINE_AA);
    cv::rectangle(chart, cv::Rect(left + 680, top + 47, 14, 14), cv::Scalar(70, 155, 65), cv::FILLED);
    cv::putText(chart, "mediana", cv::Point(left + 700, top + 60), cv::FONT_HERSHEY_SIMPLEX,
                .45, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    cv::rectangle(chart, cv::Rect(left + 680, top + 79, 14, 14), cv::Scalar(30, 55, 215), cv::FILLED);
    cv::putText(chart, "p90", cv::Point(left + 700, top + 92), cv::FONT_HERSHEY_SIMPLEX,
                .45, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    cv::putText(chart, "Desfase de una pose: p90=" + cv::format("%.1f", percentile(asynchronous, .9)) + " px",
                cv::Point(left + 700, top + 135), cv::FONT_HERSHEY_SIMPLEX,
                .48, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    return chart;
}

void writeMetrics(const fs::path& path, const std::vector<std::vector<double>>& samples,
                  double baselineReal, double baselineEstimated, double roiPercent,
                  double rms1, double rms2, double stereoRms) {
    std::ofstream csv(path);
    csv.imbue(std::locale::classic());
    csv << "medicion,pares_de_esquinas,baseline_real_mm,baseline_estimado_mm,roi_comun_pct_imagen,"
           "rms_mono_camara_1_px,rms_mono_camara_2_px,rms_estereo_px,"
           "residuo_vertical_mediana_px,residuo_vertical_p90_px\n";
    const char* names[] = {"sincro_sin_rectificar_descriptivo", "sincro_rectificado",
                           "desfase_una_pose_rectificado"};
    for (int i = 0; i < 3; ++i) {
        const auto& values = samples[i];
        csv << names[i] << ',' << values.size() << ',' << std::fixed << std::setprecision(4)
            << baselineReal << ',' << baselineEstimated << ',' << roiPercent << ','
            << std::setprecision(6) << rms1 << ',' << rms2 << ',' << stereoRms << ','
            << percentile(values, .5) << ',' << percentile(values, .9) << '\n';
    }
}

void run(const fs::path& output) {
    fs::create_directories(output);
    const Dataset data = makeDataset();
    const int fixedZeroDistortion = cv::CALIB_ZERO_TANGENT_DIST | cv::CALIB_FIX_K1 |
        cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_FIX_K4 |
        cv::CALIB_FIX_K5 | cv::CALIB_FIX_K6;
    const cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT,
                                    100, 1e-8);
    cv::Mat camera1, camera2, dist1 = cv::Mat::zeros(5, 1, CV_64F);
    cv::Mat dist2 = cv::Mat::zeros(5, 1, CV_64F);
    std::vector<cv::Mat> rvecs1, tvecs1, rvecs2, tvecs2;
    const double rms1 = cv::calibrateCamera(data.objectPoints, data.leftPoints, kImageSize,
                                            camera1, dist1, rvecs1, tvecs1,
                                            fixedZeroDistortion, criteria);
    const double rms2 = cv::calibrateCamera(data.objectPoints, data.rightPoints, kImageSize,
                                            camera2, dist2, rvecs2, tvecs2,
                                            fixedZeroDistortion, criteria);
    cv::Mat rotation, translation, essential, fundamental;
    const double stereoRms = cv::stereoCalibrate(
        data.objectPoints, data.leftPoints, data.rightPoints, camera1, dist1, camera2, dist2,
        kImageSize, rotation, translation, essential, fundamental,
        cv::CALIB_FIX_INTRINSIC, criteria);

    cv::Mat rect1, rect2, projection1, projection2, q;
    cv::Rect roi1, roi2;
    cv::stereoRectify(camera1, dist1, camera2, dist2, kImageSize, rotation, translation,
                      rect1, rect2, projection1, projection2, q, cv::CALIB_ZERO_DISPARITY,
                      1.0, kImageSize, &roi1, &roi2);
    cv::Mat map1x, map1y, map2x, map2y;
    cv::initUndistortRectifyMap(camera1, dist1, rect1, projection1, kImageSize,
                                CV_32FC1, map1x, map1y);
    cv::initUndistortRectifyMap(camera2, dist2, rect2, projection2, kImageSize,
                                CV_32FC1, map2x, map2y);
    cv::Mat rectifiedLeft, rectifiedRight;
    cv::remap(data.leftImages[kSampleView], rectifiedLeft, map1x, map1y, cv::INTER_LINEAR);
    cv::remap(data.rightImages[kSampleView], rectifiedRight, map2x, map2y, cv::INTER_LINEAR);
    std::vector<cv::Point2f> rectifiedPointsLeft, rectifiedPointsRight;
    cv::undistortPoints(data.leftPoints[kSampleView], rectifiedPointsLeft, camera1, dist1, rect1, projection1);
    cv::undistortPoints(data.rightPoints[kSampleView], rectifiedPointsRight, camera2, dist2, rect2, projection2);

    auto raw = rawVerticalResiduals(data);
    auto synchronous = verticalResiduals(data.leftPoints, data.rightPoints, camera1, dist1,
                                         camera2, dist2, rect1, rect2, projection1, projection2);
    auto asynchronous = verticalResiduals(data.leftPoints, data.rightPoints, camera1, dist1,
                                          camera2, dist2, rect1, rect2, projection1, projection2, 1);
    const double roiPercent = commonRoiPercent(roi1, roi2);
    const double baselineReal = cv::norm(kStereoT) * 1000.0;
    const double baselineEstimated = cv::norm(translation) * 1000.0;
    writeMetrics(output / "2_metricas_calibracion_estereo_cpp.csv",
                 {raw, synchronous, asynchronous}, baselineReal, baselineEstimated,
                 roiPercent, rms1, rms2, stereoRms);

    cv::Mat rawPanel = pairPanel(data.leftImages[5], data.rightImages[5],
                                 data.leftPoints[kSampleView], data.rightPoints[kSampleView],
                                 "Sin rectificar: C1 a la izquierda, C2 a la derecha");
    cv::Mat rectifiedPanel = pairPanel(rectifiedLeft, rectifiedRight,
                                       rectifiedPointsLeft, rectifiedPointsRight,
                                       "Rectificado: C1 a la izquierda, C2 a la derecha; ROI valida en verde",
                                       &roi1, &roi2);
    cv::Mat chart = metricChart(raw, synchronous, asynchronous), figure;
    std::vector<cv::Mat> panels{rawPanel, rectifiedPanel, chart};
    cv::vconcat(panels, figure);
    cv::imwrite((output / "2_calibracion_rectificacion.png").string(), figure);

    std::cout << "Poses: " << kViewCount << " | esquinas por pose: " << kBoardX * kBoardY << '\n'
              << "RMS mono: " << rms1 << '/' << rms2 << " px | RMS estéreo: " << stereoRms << " px\n"
              << "Baseline real/estimada: " << baselineReal << '/' << baselineEstimated
              << " mm | ROI común: " << roiPercent << " %\n"
              << "Residuo vertical síncrono p90: " << percentile(synchronous, .9)
              << " px | desfase p90: " << percentile(asynchronous, .9) << " px\n"
              << "Resultados guardados en " << output << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? argv[1] : fs::current_path();
        run(output);
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
