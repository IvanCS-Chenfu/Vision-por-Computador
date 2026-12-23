#!/usr/bin/env bash
# Cargar con: source activar.sh, desde la raíz de este workspace.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Usa: source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

_GAZEBO_WS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${_GAZEBO_WS}/../../Comun/activar.sh" || return 1

export AMENT_PREFIX_PATH="${_GAZEBO_WS}/install/orbslam3_ros2${AMENT_PREFIX_PATH:+:${AMENT_PREFIX_PATH}}"
export CMAKE_PREFIX_PATH="${_GAZEBO_WS}/install/orbslam3_ros2${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export LD_LIBRARY_PATH="${_GAZEBO_WS}/install/orbslam3_ros2/lib/orbslam3_ros2${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export GZ_SIM_RESOURCE_PATH="${_GAZEBO_WS}/install/orbslam3_ros2/share/orbslam3_ros2/models${GZ_SIM_RESOURCE_PATH:+:${GZ_SIM_RESOURCE_PATH}}"

_GZ_REAL="$(readlink -f -- "${GZ_ROOT}")"
_COLCON_LOCAL="$(dirname -- "${_GZ_REAL}")/herramientas/venv/bin/colcon"
if [[ -x "${_COLCON_LOCAL}" ]]; then
  export COLCON_EXECUTABLE="${_COLCON_LOCAL}"
else
  export COLCON_EXECUTABLE="$(command -v colcon)"
fi

unset _GAZEBO_WS _GZ_REAL _COLCON_LOCAL
