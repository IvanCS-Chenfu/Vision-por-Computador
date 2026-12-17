#include <opencv2/opencv.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 640;
constexpr int kHeight = 360;

cv::Mat texturedImage() {
    cv::Mat image(kHeight, kWidth, CV_8UC1, cv::Scalar(226));
    for (int y = 24; y < kHeight; y += 48) {
        for (int x = 24; x < kWidth; x += 48) {
            const int code = (x / 48 + 3 * (y / 48)) % 8;
            cv::circle(image, {x, y}, 5 + code % 5, cv::Scalar(25 + code * 27), -1);
            cv::line(image, {x - 10, y + 12}, {x + 12, y - 10},
                     cv::Scalar(code % 2 ? 18 : 248), 2);
            cv::rectangle(image, {x + 5, y + 5}, {x + 12, y + 12},
                          cv::Scalar(code % 2 ? 245 : 30), -1);
        }
    }
    return image;
}

void writeCsv(const fs::path& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("No se pudo crear " + path.string());
    out << "escenario,u_px,v_px,textura_informativa,constancia_brillo,lectura\n"
        << "traslacion_texturada,12,0,alta,si,caso ideal de brillo constante\n"
        << "expansion_radial,variable,variable,alta,si,campo dependiente de la posición\n"
        << "objeto_y_occlusion,por regiones,por regiones,parcial,no,movimiento relativo y zonas sin correspondencia\n"
        << "region_sin_textura,indeterminado,indeterminado,nula,si,sin gradiente no hay restricción local\n"
        << "borde_vertical_apertura,observable,ambiguo,unidimensional,si,se observa la componente normal al borde\n"
        << "cambio_iluminacion,0,0,alta,no,la intensidad cambia aunque no haya movimiento\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? argv[1] : fs::current_path();
        fs::create_directories(output);
        const cv::Mat frame0 = texturedImage();
        cv::Mat frame1;
        cv::warpAffine(frame0, frame1, cv::Matx23f(1, 0, 12, 0, 1, 0), frame0.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(226));

        cv::Mat pair;
        cv::hconcat(frame0, frame1, pair);
        cv::putText(pair, "t", {270, 28}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(10), 2);
        cv::putText(pair, "t + dt", {910, 28}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(10), 2);
        cv::putText(pair, "Traslacion sintetica conocida: +12 px en u, 0 px en v",
                    {30, 345}, cv::FONT_HERSHEY_SIMPLEX, .58, cv::Scalar(10), 1);
        if (!cv::imwrite((output / "1_pareja_traslacion.png").string(), pair))
            throw std::runtime_error("No se pudo guardar la pareja de cuadros");
        writeCsv(output / "1_escenarios.csv");
        std::cout << "Pareja sintetica y tabla conceptual guardadas en " << output << '\n'
                  << "Este programa no calcula un estimador de flujo optico.\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
