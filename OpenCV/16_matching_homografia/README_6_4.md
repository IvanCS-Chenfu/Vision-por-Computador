# RANSAC y homografía entre imágenes (6.4)

El ejemplo parte de los candidatos KNN/ratio de 6.3 y estima una homografía mediante RANSAC para SIFT y ORB. Compara dos parejas sintéticas: una transformación proyectiva global sobre un plano y una escena compuesta por un fondo y una tarjeta cercana que siguen transformaciones diferentes. En el segundo caso, los matches del primer plano pueden ser correctos para la tarjeta y aun así quedar fuera del consenso que representa el fondo.

La transformación de cada superficie se conoce porque la escena se genera por código; se usa solo para etiquetar la evaluación, mientras que la homografía RANSAC se estima a partir de los matches. El programa barre umbrales de 2, 4 y 8 px. Son valores experimentales de esta escena, no valores universales.

## Ejecutar

Desde la raíz de `repo/vision-2d-y-reconstruccion-geometrica`:

```bash
python3 Ejercicios/6_Caracteristicas_Locales_Y_Correspondencias/4_ransac_homografia.py
cmake -S Ejercicios/6_Caracteristicas_Locales_Y_Correspondencias/cpp -B /tmp/cv-6-4
cmake --build /tmp/cv-6-4 --target ransac_homografia
/tmp/cv-6-4/ransac_homografia /tmp/cv-6-4-cpp
```

Python genera las figuras y el CSV; C++17 genera las cuatro imágenes de entrada y métricas equivalentes. Ambos aceptan una salida explícita (Python con `--output-dir`, C++ como primer argumento). Las salidas C++ deben guardarse en `/tmp/cv-6-4-cpp` para conservar junto a las figuras el CSV Python de OpenCV 4.14. Sin ruta, se usa `Figuras/6_Caracteristicas_Locales_Y_Correspondencias/` o `OpenCV/assets/16_matching_homografia/` en el layout público.

## Salidas

- `4_plano_A.png`, `4_plano_B.png`, `4_paralaje_A.png`, `4_paralaje_B.png`: entradas sintéticas de cada caso.
- `4_Parejas_Entrada.png`: composición para comparar las dos parejas.
- `4_Matches_RANSAC_SIFT.png` y `4_Matches_RANSAC_ORB.png`: candidatos antes del ajuste y clasificación RANSAC. Se dibujan hasta 45 parejas; gris es candidato antes de clasificar, verde es inlier y rojo es outlier respecto a la homografía estimada.
- `4_Rectificacion_Planar_Y_Paralaje.png`: alinea B a A con la inversa de la H estimada; el fondo se registra y el objeto cercano muestra residuo por paralaje.
- `4_Flujo_RANSAC.svg`: muestra muestreo, hipótesis, error de transferencia, consenso y refinamiento.
- `4_metricas_ransac.csv`: candidatos, inliers, precisión frente a las transformaciones generadoras, matches válidos rechazados, cobertura espacial, residuo RANSAC y residuo de ajuste directo.

Con Python 3.12/OpenCV 4.14, el umbral de 4 px retuvo 467/649 matches SIFT y 185/415 ORB en el par plano; en el par con paralaje retuvo 436/649 y 234/539. En este último caso el conjunto de referencia identifica 464 matches SIFT y 317 ORB válidos para sus superficies; RANSAC rechazó 29 y 83 de ellos porque no seguían la H dominante del fondo. La precisión de los inliers y los recuentos pueden variar ligeramente entre versiones de OpenCV; el CSV registra los valores de cada ejecución.

Los datos son sintéticos y aislados para enseñar consenso geométrico. En escenas reales, verificar inliers no basta: deben revisarse modelo, umbral, residuos, cobertura y presencia de planos o profundidades diferentes.
