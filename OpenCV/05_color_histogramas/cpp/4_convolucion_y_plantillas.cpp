#include <opencv2/opencv.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

cv::Mat manualFilter(const cv::Mat& source, const cv::Mat& kernel, int borderType,
                     bool convolution) {
    if (kernel.rows % 2 == 0 || kernel.cols % 2 == 0 || kernel.channels() != 1) {
        throw std::invalid_argument("Se requiere un kernel 2D impar y de un canal");
    }
    const int ry = kernel.rows / 2;
    const int rx = kernel.cols / 2;
    cv::Mat padded;
    cv::copyMakeBorder(source, padded, ry, ry, rx, rx, borderType, cv::Scalar(0));
    cv::Mat output(source.size(), CV_32F);

    for (int y = 0; y < source.rows; ++y) {
        for (int x = 0; x < source.cols; ++x) {
            double sum = 0.0;
            for (int ky = 0; ky < kernel.rows; ++ky) {
                for (int kx = 0; kx < kernel.cols; ++kx) {
                    const int kernelY = convolution ? kernel.rows - 1 - ky : ky;
                    const int kernelX = convolution ? kernel.cols - 1 - kx : kx;
                    sum += padded.at<float>(y + ky, x + kx) *
                           kernel.at<float>(kernelY, kernelX);
                }
            }
            output.at<float>(y, x) = static_cast<float>(sum);
        }
    }
    return output;
}

double maxAbsDifference(const cv::Mat& first, const cv::Mat& second) {
    cv::Mat difference;
    cv::absdiff(first, second, difference);
    double maximum = 0.0;
    cv::minMaxLoc(difference, nullptr, &maximum);
    return maximum;
}

cv::Mat makeTemplate() {
    constexpr int size = 67;
    cv::Mat templ(size, size, CV_8U, cv::Scalar(72));
    cv::rectangle(templ, cv::Point(5, 5), cv::Point(size - 6, size - 6), cv::Scalar(190), 3);
    cv::circle(templ, cv::Point(22, 23), 10, cv::Scalar(235), -1);
    cv::line(templ, cv::Point(42, 14), cv::Point(42, 47), cv::Scalar(28), 5);
    cv::line(templ, cv::Point(33, 47), cv::Point(52, 47), cv::Scalar(28), 5);
    cv::rectangle(templ, cv::Point(14, 43), cv::Point(25, 53), cv::Scalar(130), -1);
    return templ;
}

cv::Mat makeScene(const cv::Mat& templ, cv::Point target = cv::Point(150, 100),
                  bool insertTemplate = true) {
    constexpr int width = 360;
    constexpr int height = 250;
    cv::Mat scene(height, width, CV_8U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            scene.at<unsigned char>(y, x) = static_cast<unsigned char>(62 + 0.035 * x + 0.025 * y);
        }
    }
    cv::rectangle(scene, cv::Point(32, 35), cv::Point(86, 93), cv::Scalar(112), 2);
    cv::circle(scene, cv::Point(310, 57), 20, cv::Scalar(100), 2);
    if (insertTemplate) {
        templ.copyTo(scene(cv::Rect(target.x, target.y, templ.cols, templ.rows)));
    }
    return scene;
}

cv::Point bestMatch(const cv::Mat& image, const cv::Mat& templ, double& score) {
    cv::Mat response;
    cv::matchTemplate(image, templ, response, cv::TM_CCOEFF_NORMED);
    cv::Point location;
    cv::minMaxLoc(response, nullptr, &score, nullptr, &location);
    return location;
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        cv::Mat image(7, 8, CV_32F);
        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                image.at<float>(y, x) = static_cast<float>(10 * y + x);
            }
        }
        const cv::Mat asymmetric = (cv::Mat_<float>(3, 3) << 1, 0, -1, 1, 0, -1, 1, 0, -1);
        const int border = cv::BORDER_REFLECT_101;
        const cv::Mat manualCorrelation = manualFilter(image, asymmetric, border, false);
        const cv::Mat manualConvolution = manualFilter(image, asymmetric, border, true);
        cv::Mat opencvCorrelation;
        cv::Mat opencvConvolution;
        cv::filter2D(image, opencvCorrelation, CV_32F, asymmetric, cv::Point(-1, -1), 0, border);
        cv::Mat flipped;
        cv::flip(asymmetric, flipped, -1);
        cv::filter2D(image, opencvConvolution, CV_32F, flipped, cv::Point(-1, -1), 0, border);
        const double corrError = maxAbsDifference(manualCorrelation, opencvCorrelation);
        const double convError = maxAbsDifference(manualConvolution, opencvConvolution);
        require(corrError < 1e-5, "La correlación manual no coincide con filter2D");
        require(convError < 1e-5, "La convolución manual no coincide con filter2D y kernel invertido");
        require(maxAbsDifference(manualCorrelation, manualConvolution) > 1.0,
                "El kernel asimétrico debería distinguir ambas respuestas");

        const cv::Mat gaussian1D = cv::getGaussianKernel(7, 1.2, CV_32F);
        const cv::Mat gaussian2D = gaussian1D * gaussian1D.t();
        cv::Mat directGaussian;
        cv::Mat separableGaussian;
        cv::filter2D(image, directGaussian, CV_32F, gaussian2D, cv::Point(-1, -1), 0, border);
        cv::sepFilter2D(image, separableGaussian, CV_32F, gaussian1D, gaussian1D,
                        cv::Point(-1, -1), 0, border);
        const double gaussianError = maxAbsDifference(directGaussian, separableGaussian);
        require(gaussianError < 2e-4, "Las respuestas gaussiana directa y separable difieren demasiado");

        const cv::Mat templ = makeTemplate();
        const cv::Mat scene = makeScene(templ);
        double exactScore = 0.0;
        const cv::Point exactLocation = bestMatch(scene, templ, exactScore);
        require(exactLocation == cv::Point(150, 100), "No se localizó la plantilla original");
        require(exactScore > 0.99, "La coincidencia exacta debería producir una respuesta alta");

        const cv::Point movedTarget(250, 165);
        const cv::Mat movedScene = makeScene(templ, movedTarget);
        double movedScore = 0.0;
        const cv::Point movedLocation = bestMatch(movedScene, templ, movedScore);
        require(movedLocation == movedTarget, "El mapa no siguió la plantilla al cambiar de posición");
        require(movedScore > 0.99, "La plantilla desplazada debería conservar su puntuación alta");

        cv::Mat brightScene;
        scene.convertTo(brightScene, CV_8U, 0.72, 38.0);
        double brightScore = 0.0;
        const cv::Point brightLocation = bestMatch(brightScene, templ, brightScore);
        require(brightLocation == exactLocation, "El cambio global de brillo desplazó el máximo");
        require(brightScore > 0.98, "La correlación centrada debería tolerar este cambio afín de brillo");

        cv::Mat rotatedScaled;
        constexpr int transformedSize = 90;
        const cv::Mat affine = cv::getRotationMatrix2D(
            cv::Point2f(templ.cols / 2.0F, templ.rows / 2.0F), 24.0, 1.22);
        cv::Mat translated = affine.clone();
        translated.at<double>(0, 2) += (transformedSize - templ.cols) / 2.0;
        translated.at<double>(1, 2) += (transformedSize - templ.rows) / 2.0;
        cv::warpAffine(templ, rotatedScaled, translated, cv::Size(transformedSize, transformedSize), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(72));
        cv::Mat alteredScene = makeScene(templ, cv::Point(150, 100), false);
        rotatedScaled.copyTo(alteredScene(cv::Rect(140, 90, transformedSize, transformedSize)));
        double alteredScore = 0.0;
        bestMatch(alteredScene, templ, alteredScore);
        require(alteredScore < exactScore - 0.08,
                "La rotación y escala controladas deberían reducir la respuesta máxima");

        std::cout << "OK: filter2D coincide con correlación manual; error=" << corrError << '\n';
        std::cout << "OK: kernel invertido coincide con convolución; error=" << convError << '\n';
        std::cout << "OK: gaussiano directo/separable; error máximo=" << gaussianError << '\n';
        std::cout << "OK: plantilla exacta en (" << exactLocation.x << ',' << exactLocation.y
                  << "), CCOEFF_NORMED=" << exactScore << '\n';
        std::cout << "OK: plantilla desplazada a (" << movedLocation.x << ',' << movedLocation.y
                  << "), CCOEFF_NORMED=" << movedScore << '\n';
        std::cout << "OK: cambio global de brillo en (" << brightLocation.x << ',' << brightLocation.y
                  << "), CCOEFF_NORMED=" << brightScore << '\n';
        std::cout << "OK: giro/escala reducen el máximo a " << alteredScore << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
