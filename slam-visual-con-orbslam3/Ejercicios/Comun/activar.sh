#!/usr/bin/env bash
# Cargar con: source Ejercicios/Comun/activar.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Usa: source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

_ORB_COMMON_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_ROS_BASE="${ROS_BASE:-/home/chenfu/Instalaciones Realizadas/ROS2Jazzy/ros2-linux/ros2-linux}"
_ROS_WS="${ROS_WS:-/home/chenfu/Instalaciones Realizadas/ROS2Jazzy/ws/install}"
_GZ_ROOT="${GZ_ROOT:-${_ORB_COMMON_DIR}/.deps/gazebo-install}"
if [[ ! -d "${_GZ_ROOT}" ]]; then
  _GZ_ROOT="/home/chenfu/Instalaciones Realizadas/GazeboHarmonic/install"
fi

if [[ ! -f "${_ROS_BASE}/local_setup.bash" ]]; then
  echo "No encuentro ROS 2 Jazzy en: ${_ROS_BASE}; define ROS_BASE" >&2
  unset _ORB_COMMON_DIR _ROS_BASE _ROS_WS _GZ_ROOT
  return 1
fi
source "${_ROS_BASE}/local_setup.bash"

export ORB_SLAM3_ROOT="${_ORB_COMMON_DIR}/.deps/orbslam3-src"
export PANGOLIN_ROOT="${_ORB_COMMON_DIR}/.deps/pangolin-install"
export CV_BRIDGE_PREFIX="${_ORB_COMMON_DIR}/.deps/cvbridge-install"
export ROS_GZ_PREFIX="${_ORB_COMMON_DIR}/.deps/ros_gz-install"
export ROS_BASE="${_ROS_BASE}"
export ROS_WS="${_ROS_WS}"
export GZ_ROOT="${_GZ_ROOT}"

export AMENT_PREFIX_PATH="${ROS_GZ_PREFIX}:${CV_BRIDGE_PREFIX}:${ROS_WS}:${_ROS_BASE}${AMENT_PREFIX_PATH:+:${AMENT_PREFIX_PATH}}"
export CMAKE_PREFIX_PATH="${ROS_GZ_PREFIX}:${CV_BRIDGE_PREFIX}:${PANGOLIN_ROOT}:${ROS_WS}:${_ROS_BASE}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
_PYTHON_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
export PYTHONPATH="${ROS_GZ_PREFIX}/lib/python${_PYTHON_VERSION}/site-packages:${CV_BRIDGE_PREFIX}/lib/python${_PYTHON_VERSION}/site-packages:${ROS_WS}/lib/python${_PYTHON_VERSION}/site-packages:${_ROS_BASE}/lib/python${_PYTHON_VERSION}/site-packages${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${ROS_GZ_PREFIX}/lib:${CV_BRIDGE_PREFIX}/lib:${ORB_SLAM3_ROOT}/lib:${PANGOLIN_ROOT}/lib:${_GZ_ROOT}/lib:${_GZ_ROOT}/lib/gz-sim-8/plugins:${ROS_WS}/lib:${_ROS_BASE}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${_GZ_ROOT}/bin:${PATH}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="${_GZ_ROOT}/lib/gz-sim-8/plugins${GZ_SIM_SYSTEM_PLUGIN_PATH:+:${GZ_SIM_SYSTEM_PLUGIN_PATH}}"

echo "ROS 2: ${_ROS_BASE}"
echo "ORB-SLAM3: ${ORB_SLAM3_ROOT}"
echo "Pangolin: ${PANGOLIN_ROOT}"
echo "cv_bridge: ${CV_BRIDGE_PREFIX}"
echo "ros_gz: ${ROS_GZ_PREFIX}"
echo "Gazebo: ${_GZ_ROOT}"

unset _ORB_COMMON_DIR _ROS_BASE _ROS_WS _GZ_ROOT _PYTHON_VERSION
