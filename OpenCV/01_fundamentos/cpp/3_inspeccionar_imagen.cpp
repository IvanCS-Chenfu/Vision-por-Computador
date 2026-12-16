#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>

#include <iomanip>
#include <iostream>
#include <string>

namespace {

std::string nombreProfundidad(int profundidad) {
    switch (profundidad) {
        case CV_8U: return "uint8";
        case CV_8S: return "int8";
        case CV_16U: return "uint16";
        case CV_16S: return "int16";
        case CV_32S: return "int32";
        case CV_32F: return "float32";
        case CV_64F: return "float64";
        default: return "desconocido";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Uso: " << argv[0] << " entrada salida_8bit.png\n";
        return 2;
    }

    const cv::Mat imagen = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    if (imagen.empty()) {
        std::cerr << "No se pudo leer la imagen: " << argv[1] << '\n';
        return 1;
    }

    const cv::Mat valores = imagen.reshape(1);
    double minimo = 0.0;
    double maximo = 0.0;
    cv::minMaxLoc(valores, &minimo, &maximo);

    std::cout << "Dimensiones: " << imagen.cols << " × " << imagen.rows << " px\n"
              << "Canales: " << imagen.channels() << '\n'
              << "Tipo: " << nombreProfundidad(imagen.depth()) << '\n'
              << std::setprecision(8)
              << "Rango observado: [" << minimo << ", " << maximo << "]\n";

    if (imagen.depth() != CV_8U && imagen.depth() != CV_16U) {
        std::cerr << "La conversión didáctica admite imágenes uint8 o uint16.\n";
        return 1;
    }

    cv::Mat conversion;
    if (maximo == minimo) {
        conversion = cv::Mat::zeros(
            imagen.size(), CV_MAKETYPE(CV_8U, imagen.channels()));
        std::cout << "Rango constante: la salida se guarda con ceros.\n";
    } else {
        const double escala = 255.0 / (maximo - minimo);
        const double desplazamiento = -minimo * escala;
        imagen.convertTo(
            conversion,
            CV_MAKETYPE(CV_8U, imagen.channels()),
            escala,
            desplazamiento);
        std::cout << "Conversión lineal: x_8 = (x - " << minimo
                  << ") × " << escala << '\n';
    }

    if (!cv::imwrite(argv[2], conversion)) {
        std::cerr << "No se pudo guardar la imagen: " << argv[2] << '\n';
        return 1;
    }
    double minimoSalida = 0.0;
    double maximoSalida = 0.0;
    cv::minMaxLoc(conversion.reshape(1), &minimoSalida, &maximoSalida);
    std::cout << "Conversión guardada en: " << argv[2] << '\n'
              << "Salida: " << nombreProfundidad(conversion.depth())
              << ", rango [" << minimoSalida << ", " << maximoSalida << "]\n"
              << "La escala depende de esta imagen y es solo para visualizarla.\n";
    return 0;
}
