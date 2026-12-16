# Entorno de trabajo de OpenCV

## Python

El entorno virtual local se crea en `.venv/` y no se versiona. Desde la raíz de este directorio:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Los paquetes Python y NumPy están fijados en `requirements.txt`. El `.gitignore` de la raíz del repositorio excluye `.venv/` y `__pycache__/`.

## C++

Los ejemplos C++ usan la instalación de desarrollo de OpenCV del sistema y se compilan mediante CMake o `pkg-config opencv4`; el entorno virtual Python no contiene bibliotecas C++.
