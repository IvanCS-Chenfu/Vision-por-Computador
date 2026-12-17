# Apartado 5 — Geometría de cámara y transformaciones

## Subapartado 5.1 — Coordenadas y transformaciones de imagen

`1_transformaciones_coordenadas.py` y `cpp/1_transformaciones_coordenadas.cpp` usan una cuadrícula sintética con una tarjeta plana y seis puntos marcados. Calculan una transformación afín a partir de tres pares de puntos y una homografía a partir de cuatro esquinas; mapean los puntos, recortan la salida proyectiva, actualizan las coordenadas del recorte y aplican una escala de 1,2. El CSV registra coordenadas en cada etapa y el error entre aplicar las matrices secuencialmente y componerlas.

Python genera una figura con entrada, salida afín/proyectiva y recorte/escala, además de otra que compara remuestreo por vecino cercano y bilineal:

```bash
.venv/bin/python Ejercicios/5_Geometria_De_Camara_Y_Transformaciones/1_transformaciones_coordenadas.py
```

Para elegir otra carpeta de salida:

```bash
.venv/bin/python Ejercicios/5_Geometria_De_Camara_Y_Transformaciones/1_transformaciones_coordenadas.py --output-dir /tmp/figuras-5-1
```

C++17 calcula las mismas coordenadas y escribe el CSV:

```bash
cmake -S Ejercicios/5_Geometria_De_Camara_Y_Transformaciones/cpp -B /tmp/cv-5-1
cmake --build /tmp/cv-5-1 --target transformaciones_coordenadas
/tmp/cv-5-1/transformaciones_coordenadas
```

La homografía describe el mapeo de un plano bajo una cámara proyectiva; el ejemplo no modela profundidad ni paralaje de una escena 3D.
