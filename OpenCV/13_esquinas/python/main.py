#!/usr/bin/env python3
"""Entrada compatible para ejecutar la comparativa del apartado 6.1."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("1_detectores_puntos.py")), run_name="__main__")
