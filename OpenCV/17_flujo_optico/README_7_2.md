# Flujo óptico disperso y Lucas–Kanade (7.2)

El ejercicio genera una secuencia determinista de 36 cuadros con movimiento suave, un tramo rápido y una oclusión breve. Detecta esquinas, las sigue con Lucas–Kanade piramidal, comprueba consistencia forward–backward y redetecta puntos cuando quedan pocos. Los identificadores representan tracks locales creados por el ejemplo; no son identidades de objetos.

## Ejecutar Python

Desde la raíz de `repo/vision-2d-y-reconstruccion-geometrica`:

```bash
.venv/bin/python Ejercicios/7_Movimiento_En_Secuencias_2D/2_seguimiento_lucas_kanade.py
```

Python guarda resultados en `Figuras/7_Movimiento_En_Secuencias_2D/`. Para usar una carpeta temporal:

```bash
.venv/bin/python Ejercicios/7_Movimiento_En_Secuencias_2D/2_seguimiento_lucas_kanade.py --output-dir /tmp/cv-7-2-python
```

## Ejecutar C++17

```bash
cmake -S Ejercicios/7_Movimiento_En_Secuencias_2D/cpp -B /tmp/cv-7-2
cmake --build /tmp/cv-7-2 --target seguimiento_lucas_kanade
/tmp/cv-7-2/seguimiento_lucas_kanade /tmp/cv-7-2-cpp
```

Ambas versiones producen la secuencia, las figuras de trayectorias/recuentos y dos CSV. Los recuentos pueden diferir entre versiones/builds de OpenCV. `status` indica si la API encontró flujo; la tabla de eventos distingue seguimiento válido, causas de descarte y nuevas detecciones. La comprobación forward–backward aporta un filtro adicional con un umbral de demostración, no una garantía.

## Salidas

- `2_trayectorias_lucas_kanade.png`: muestras de tracks en los tramos suave y rápido, durante la oclusión y tras la recuperación.
- `2_estado_tracks.png`: puntos activos, detecciones nuevas y pérdidas acumuladas por cuadro.
- `2_resumen_tracks.csv`: parámetros conocidos de la secuencia y resumen por cuadro, incluida la media del error forward–backward para los tracks aceptados.
- `2_eventos_tracks.csv`: estado por track y cuadro (`detectado`, `seguido` o causa de descarte) y error forward–backward cuando está definido.

Los valores de error no son probabilidades de confianza. Una redetección inicia un track nuevo y no restablece una identidad a través de la oclusión.

## Vídeo

El [guion de grabación](2_guion_video.md) describe una narración breve apoyada en las figuras. El vídeo queda pendiente de grabación por el usuario.
