"""Entrada breve para el ejemplo 6.2."""

from pathlib import Path
import runpy

runpy.run_path(Path(__file__).with_name("2_descriptores_locales.py"), run_name="__main__")
