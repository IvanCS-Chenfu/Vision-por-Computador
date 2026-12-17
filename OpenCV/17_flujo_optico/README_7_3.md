# Flujo óptico denso y Farnebäck (7.3)

El ejercicio compara el campo denso de Farnebäck con tracks dispersos Lucas–Kanade en dos parejas sintéticas reproducibles: una traslación uniforme conocida y un objeto texturizado que se desplaza sobre un fondo fijo. La máscara de evaluación excluye los píxeles sin correspondencia visible por oclusión o aparición en el borde.

## Ejecutar Python

Desde la raíz de `repo/vision-2d-y-reconstruccion-geometrica`:

```bash
.venv/bin/python Ejercicios/7_Movimiento_En_Secuencias_2D/3_flujo_optico_denso.py
```

El programa evalúa Farnebäck con ventanas de 9, 21 y 35 px, y genera una comparación HSV, mapa de error, flechas densas y tracks dispersos. La escala HSV queda fijada en 0–32 px por pareja para que ambas escenas sean comparables.

## Ejecutar C++17

```bash
cmake -S Ejercicios/7_Movimiento_En_Secuencias_2D/cpp -B /tmp/cv-7-3
cmake --build /tmp/cv-7-3 --target flujo_optico_denso
/tmp/cv-7-3/flujo_optico_denso /tmp/cv-7-3-cpp
```

Ambas implementaciones escriben `3_metricas_flujo_denso.csv` con el método, el tamaño de ventana, el número de muestras válidas, la cobertura de imagen y los errores endpoint medio, mediano y percentil 90. Python produce además las figuras PNG. Las escenas son deterministas dentro de cada implementación, pero Python y C++ usan generadores de textura distintos y pueden compilarse con versiones diferentes de OpenCV; por ello sus valores se informan por separado.

## Salidas Python

- `3_Entrada_Y_Flujo_Denso.png`: cuadros de entrada, campo HSV, error sobre la referencia y comparación de flechas Farnebäck con tracks Lucas–Kanade.
- `3_Error_Por_Ventana.png`: error endpoint medio de las tres ventanas Farnebäck en cada escena.
- `3_metricas_flujo_denso.png`: comparación compacta de cobertura y errores de Farnebäck (`winsize=21`) y Lucas–Kanade.
- `3_metricas_flujo_denso.csv`: métricas completas por método y ventana.
- `3_metricas_flujo_denso_cpp.csv`: métricas de la ejecución C++17/OpenCV 4.6 incluida con los recursos.

El error endpoint se mide solo donde hay una correspondencia visible conocida. Una cobertura alta no certifica que el campo sea correcto; por eso se presentan cobertura, errores agregados y mapa espacial juntos. El escenario por capas tampoco representa una distribución de vídeo real: sirve para observar el efecto de un borde móvil y píxeles ocultos.
