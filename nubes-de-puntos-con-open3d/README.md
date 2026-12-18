# Entorno de Nubes de puntos con Open3D

## Python

El entorno virtual local se guarda en `.venv/` y no se versiona. Desde esta carpeta:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Open3D 0.19 requiere un wheel compatible con la versión de Python y la plataforma. El archivo de requisitos usa la distribución CPU oficial.

## C++

Los wheels Python no instalan los encabezados ni el paquete CMake de C++. Para Ubuntu x86-64 se puede usar el paquete de desarrollo oficial de Open3D 0.19 dentro de `.deps/`:

```bash
mkdir -p .deps
curl -fL -o /tmp/open3d-devel-linux-x86_64-cxx11-abi-0.19.0.tar.xz \
  https://github.com/isl-org/Open3D/releases/download/v0.19.0/open3d-devel-linux-x86_64-cxx11-abi-0.19.0.tar.xz
tar -xJf /tmp/open3d-devel-linux-x86_64-cxx11-abi-0.19.0.tar.xz -C .deps
```

El paquete incluye la biblioteca compartida, los encabezados y `Open3DConfig.cmake`. En Ubuntu 24.04 x86-64, esta distribución también necesita el runtime de `libc++` para enlazar y ejecutar los ejemplos C++. Se puede mantener en `.deps/` sin instalar paquetes en el sistema:

```bash
mkdir -p .deps/libcxx-debs .deps/libcxx-runtime
cd .deps/libcxx-debs
apt-get download libc++1 libc++1-18 libc++abi1 libc++abi1-18 libunwind-18 \
  libc++-18-dev libc++abi-18-dev libunwind-18-dev
for paquete in ./*.deb; do
  dpkg-deb -x "$paquete" ../libcxx-runtime
done
cd ../..
```

Consulta el [README del apartado 1](ejercicios/01-representacion-y-operaciones-basicas/README.md) para compilar y ejecutar el ejemplo usando esas bibliotecas locales. `.deps/` contiene dependencias locales y permanece fuera de Git.
