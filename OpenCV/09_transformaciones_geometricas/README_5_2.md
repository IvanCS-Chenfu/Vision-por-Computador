# Apartado 5 — Geometría de cámara y transformaciones

## Subapartado 5.2 — Formación de imagen y modelo de cámara

`2_modelo_camara.py` y `cpp/2_modelo_camara.cpp` usan la convención OpenCV de ejes de cámara y una cámara pinhole ideal. Transforman `P_w` mediante una rotación y traslación mundo→cámara, aplican la proyección perspectiva y convierten coordenadas normalizadas a píxeles con `K`. La comparación manual frente a `projectPoints` comprueba la implementación. Luego retroproyectan ese píxel y construyen dos puntos a distinta profundidad que conservan la misma proyección ideal.

Python genera `2_Proyeccion_Camara.svg` y `2_Ambiguedad_Profundidad.png`; las dos implementaciones generan `2_proyeccion_puntos.csv`, con las coordenadas del mundo, cámara, píxel y error numérico.

```bash
python3 09_transformaciones_geometricas/python/2_modelo_camara.py
```

Para compilar y ejecutar C++17:

```bash
cmake -S 09_transformaciones_geometricas/cpp -B /tmp/cv-5-2
cmake --build /tmp/cv-5-2 --target modelo_camara
/tmp/cv-5-2/modelo_camara
```

El ejemplo supone que los parámetros intrínsecos y extrínsecos son conocidos, ignora la distorsión y comprueba únicamente la proyección geométrica. No puede recuperar profundidad a partir de un píxel aislado.
