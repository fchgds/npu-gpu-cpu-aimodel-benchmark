"""
Hardware monitoring utilities for system benchmarking.
Provides temperature, power, and resource monitoring using LibreHardwareMonitor.
"""

import wmi
import psutil
try:
    import GPUtil
    GPU_UTIL_AVAILABLE = True
except ImportError:
    GPU_UTIL_AVAILABLE = False

def get_system_info():
    """
    Get system CPU usage, memory, temperature, and power information.
    Supports LibreHardwareMonitor for comprehensive monitoring.
    """
    info = {}

    # Get temperatures and power using LibreHardwareMonitor WMI
    temps = {}
    power = {}
    try:
        # Connect to LibreHardwareMonitor WMI namespace
        c = wmi.WMI(namespace="root\\LibreHardwareMonitor")
        sensors = c.Sensor()

        for sensor in sensors:
            if sensor.SensorType == "Temperature":
                temps[sensor.Name] = float(sensor.Value)
            elif sensor.SensorType == "Power":
                power[sensor.Name] = float(sensor.Value)

    except Exception as e:
        # Fallback: try OpenHardwareMonitor
        try:
            c = wmi.WMI(namespace="root\\OpenHardwareMonitor")
            sensors = c.Sensor()

            for sensor in sensors:
                if sensor.SensorType == "Temperature":
                    temps[sensor.Name] = float(sensor.Value)
                elif sensor.SensorType == "Power":
                    power[sensor.Name] = float(sensor.Value)
        except:
            pass

    info['temperatures'] = temps
    info['power'] = power

    # Get CPU usage
    info['cpu_usage'] = psutil.cpu_percent(interval=1)

    # Get GPU usage
    gpu_usage = 0.0
    if GPU_UTIL_AVAILABLE:
        try:
            gpus = GPUtil.getGPUs() # type: ignore
            if gpus:
                # Average GPU utilization across all GPUs
                gpu_usage = sum(gpu.load * 100 for gpu in gpus) / len(gpus)
        except:
            pass
    info['gpu_usage'] = gpu_usage

    # Get NPU usage (limited availability - using CPU proxy for now)
    # Note: Direct NPU usage monitoring is not widely available
    # This is a placeholder that could be enhanced with device-specific APIs
    npu_usage = 0.0
    # For Intel NPUs, we might get some indirect usage through system monitoring
    # For now, we'll use a basic heuristic or set to 0
    info['npu_usage'] = npu_usage

    # Get memory usage
    memory = psutil.virtual_memory()
    info['memory_usage'] = memory.percent

    return info