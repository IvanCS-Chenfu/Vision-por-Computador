# Guion de grabación — 7.2 Lucas–Kanade

**Duración orientativa:** 60–90 s.

**Objetivo:** mostrar qué sigue Lucas–Kanade, qué ocurre cuando falla un track y por qué las esquinas nuevas no recuperan automáticamente la identidad anterior.

## Preparación

Ejecuta el programa Python y abre `2_trayectorias_lucas_kanade.png` y `2_estado_tracks.png`. Mantén visible el [apartado 7.2](https://github.com/IvanCS-Chenfu/Vision-por-Computador/wiki/Vision-2D-movimiento-y-estereo#72-flujo-optico-disperso-y-lucas-kanade) para poder señalar `status`, el filtrado y la redetección.

## Secuencia sugerida

1. **Presentación (10 s):** explica que Lucas–Kanade calcula desplazamientos de esquinas seleccionadas, no un vector para cada píxel.
2. **Movimiento suave y rápido (20 s):** compara los cuadros 6 y 14. Señala las trayectorias; explica que la pirámide ayuda con el tramo rápido, pero no garantiza el seguimiento.
3. **Oclusión (20 s):** muestra el cuadro 23 y la caída/aumento de tracks en la gráfica. Distingue los puntos descartados de las nuevas detecciones.
4. **Cierre (15 s):** recalca que el `status` es un resultado del estimador, que forward–backward es una comprobación adicional y que un track local no equivale a identidad semántica.

## Comprobación antes de publicar el vídeo

- Los números del gráfico corresponden al CSV de esa ejecución.
- Se identifican claramente las fases suave, rápida y de oclusión.
- No se afirma que la redetección recupere el identificador de un punto perdido.
- Se indica que los parámetros y recuentos son de una secuencia sintética y pueden variar con el build de OpenCV.
