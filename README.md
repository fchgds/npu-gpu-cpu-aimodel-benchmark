# Intel Core Ultra NPU Benchmark Pr## Usage

1. Download the OpenVINO-compatible TensorFlow ResNet-50 model:
   ```bash
   python download_model.py
   ```
   This will download the model files to `models/public/resnet-50-tf/FP32/`.

2. Run the benchmark:
   ```bash
   python benchmark.py
   ```his project provides a simple benchmarking tool for the Intel Core Ultra Neural Processing Unit (NPU) using Intel's OpenVINO toolkit.

## Features

- Load and compile OpenVINO models for NPU inference
- Measure latency and throughput for AI workloads
- Compare performance across CPU, GPU, and NPU devices
- Monitor system resources (CPU usage, memory usage)
- Optional temperature monitoring (requires additional system tools)

## Files

- `benchmark.py`: Main benchmarking script for CPU, GPU, and NPU performance
- `monitoring.py`: Hardware monitoring utilities for temperature and power data
- `download_model.py`: Script to download OpenVINO models
- `requirements.txt`: Python dependencies
- `README.md`: This documentation

## Prerequisites

- Intel Core Ultra processor with NPU support
- Windows 10/11 (or compatible OS)
- Python 3.8 or higher
- Intel OpenVINO toolkit (installed via pip)

## Installation

1. Clone or download this repository.
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Download an OpenVINO-compatible model from the [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo).
   - For example, download a ResNet-50 model.
   - Place the `model.xml` and `model.bin` files in the project directory.

2. Run the benchmark:
   ```
   python benchmark.py
   ```

3. The script will output:
   - Average latency per inference
   - Throughput (inferences per second)

## Model Preparation

The project includes a download script that automatically downloads the TensorFlow ResNet-50 model converted for OpenVINO. Simply run:

```bash
python download_model.py
```

Alternatively, you can manually download using the OpenVINO Model Downloader:

```bash
omz_downloader --name resnet-50-tf
omz_converter --name resnet-50-tf
```

## System Monitoring

The benchmark includes monitoring of:
- CPU usage percentage
- Memory usage percentage
- Temperature sensors (requires LibreHardwareMonitor)
- Power consumption (CPU Package and GPU Power)

### Temperature and Power Monitoring Setup

To enable comprehensive monitoring:

1. Download and install [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/releases)
2. Run LibreHardwareMonitor as administrator
3. The benchmark will automatically detect and display:
   - Temperature readings for CPU cores, package, and GPU
   - Power consumption for CPU Package and GPU

**Note**: LibreHardwareMonitor provides real-time hardware sensor data via WMI, enabling detailed performance and efficiency analysis.

## Troubleshooting

- If you encounter device errors, verify NPU availability with `ov.Core().get_available_devices()`.
- Make sure OpenVINO is properly installed and configured.

## License

This project is for educational and benchmarking purposes.