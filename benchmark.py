import openvino as ov
import numpy as np
import time
from monitoring import get_system_info

def benchmark_devices(model_path='model.xml', devices=['CPU', 'GPU', 'NPU'], num_runs=1000):
    """
    Benchmark different devices (CPU, GPU, NPU) using OpenVINO.
    
    Args:
        model_path (str): Path to the OpenVINO model XML file.
        devices (list): List of devices to benchmark.
        num_runs (int): Number of inference runs for benchmarking.
    """
    # Initialize OpenVINO Core
    core = ov.Core()
    
    # Read the model
    model = core.read_model(model_path)
    
    # Get available devices
    available_devices = core.get_available_devices()
    print(f"Available devices: {available_devices}")
    
    results = {}
    
    for device in devices:
        if device not in available_devices:
            print(f"Device {device} not available, skipping.")
            continue
        
        print(f"\nBenchmarking on {device}...")
        
        # Get initial system info
        print("Getting initial system information...")
        initial_info = get_system_info()
        print(f"Initial CPU Package temp: {initial_info['temperatures'].get('CPU Package', 'N/A')}°C")
        print(f"Initial CPU usage: {initial_info['cpu_usage']}%")
        
        # Compile the model for the device
        compiled_model = core.compile_model(model, device)
        
        # Get input shape from the model
        input_layer = compiled_model.input(0)
        input_shape = input_layer.shape
        print(f"Model input shape: {input_shape}")
        
        # Prepare random input data
        input_data = np.random.randn(*input_shape).astype(np.float32)
        
        # Warm-up runs (10 runs)
        print("Performing warm-up runs...")
        for _ in range(10):
            _ = compiled_model(input_data)
        
        # Benchmark runs
        print(f"Running {num_runs} benchmark inferences...")
        times = []
        start_total = time.time()
        for i in range(num_runs):
            if i % 250 == 0 and i > 0:
                print(f"Completed {i}/{num_runs} inferences...")
            start_time = time.time()
            result = compiled_model(input_data)
            end_time = time.time()
            times.append(end_time - start_time)
        end_total = time.time()
        
        total_time = end_total - start_total
        
        # Calculate metrics
        avg_latency = np.mean(times)
        throughput = num_runs / total_time  # inferences per second
        
        print(f"Number of runs: {num_runs}")
        print(f"Total time: {total_time:.4f} seconds")
        print(f"Average latency: {avg_latency:.4f} seconds")
        print(f"Throughput: {throughput:.2f} inferences per second")
        
        # Get final system info
        print("Getting final system information...")
        final_info = get_system_info()
        print(f"Final CPU Package temp: {final_info['temperatures'].get('CPU Package', 'N/A')}°C")
        print(f"Final CPU usage: {final_info['cpu_usage']}%")
        
        results[device] = {
            'avg_latency': avg_latency,
            'throughput': throughput,
            'total_time': total_time,
            'initial_info': initial_info,
            'final_info': final_info
        }
    
    return results

if __name__ == "__main__":
    # Example usage
    # Make sure to have model.xml and model.bin in the current directory
    # You can download models from https://github.com/openvinotoolkit/open_model_zoo
    results = benchmark_devices('models/public/resnet-50-tf/FP32/resnet-50-tf.xml', ['CPU', 'GPU', 'NPU'], 1000)  # Increased to 1000 runs
    print("\nSummary:")
    for device, metrics in results.items():
        print(f"{device}: {metrics['throughput']:.2f} FPS, {metrics['avg_latency']*1000:.2f} ms avg latency")
        initial_temp = metrics['initial_info']['temperatures']
        final_temp = metrics['final_info']['temperatures']
        initial_power = metrics['initial_info']['power']
        final_power = metrics['final_info']['power']

        # Show CPU, GPU, and NPU usage
        print(f"  CPU usage: {metrics['final_info']['cpu_usage']:.1f}%")
        print(f"  GPU usage: {metrics['final_info']['gpu_usage']:.1f}%")
        print(f"  NPU usage: {metrics['final_info']['npu_usage']:.1f}%")

        # Show CPU Package temperature change
        initial_cpu_temp = initial_temp.get('CPU Package', initial_temp.get('CPU Core #1', 'N/A'))
        final_cpu_temp = final_temp.get('CPU Package', final_temp.get('CPU Core #1', 'N/A'))
        if initial_cpu_temp != 'N/A' and final_cpu_temp != 'N/A':
            print(f"  CPU Package temp: {final_cpu_temp}°C (final) vs {initial_cpu_temp}°C (initial)")
        
        # Show power consumption - always show both CPU Package and GPU Power for comparison
        cpu_power_keys = [k for k in final_power.keys() if 'CPU Package' in k or 'CPU Total' in k or 'Package' in k]
        gpu_power_keys = [k for k in final_power.keys() if 'GPU' in k.upper() or 'Graphics' in k]
        
        # CPU Package Power
        if cpu_power_keys:
            cpu_power_key = cpu_power_keys[0]
            initial_cpu_power = initial_power.get(cpu_power_key, 'N/A')
            final_cpu_power = final_power.get(cpu_power_key, 'N/A')
            if initial_cpu_power != 'N/A' and final_cpu_power != 'N/A':
                print(f"  CPU Package Power: {final_cpu_power:.1f}W (final) vs {initial_cpu_power:.1f}W (initial)")
        
        # GPU Power
        if gpu_power_keys:
            gpu_power_key = gpu_power_keys[0]
            initial_gpu_power = initial_power.get(gpu_power_key, 'N/A')
            final_gpu_power = final_power.get(gpu_power_key, 'N/A')
            if initial_gpu_power != 'N/A' and final_gpu_power != 'N/A':
                print(f"  GPU Power: {final_gpu_power:.1f}W (final) vs {initial_gpu_power:.1f}W (initial)")
            elif device == 'GPU' and (initial_gpu_power == 'N/A' or final_gpu_power == 'N/A'):
                print(f"  GPU Power: N/A")
        elif device != 'CPU':
            # If no GPU power sensor found but we're on GPU/NPU, still show it as N/A for consistency
            print(f"  GPU Power: N/A")
        
        # Calculate FPS/W efficiency metric
        throughput = metrics['throughput']
        efficiency_power = None
        
        if device == 'GPU' and gpu_power_keys:
            gpu_power_key = gpu_power_keys[0]
            final_gpu_power = final_power.get(gpu_power_key, 'N/A')
            if final_gpu_power != 'N/A' and final_gpu_power > 0:
                efficiency_power = final_gpu_power
        elif device in ['CPU', 'NPU'] and cpu_power_keys:
            cpu_power_key = cpu_power_keys[0]
            final_cpu_power = final_power.get(cpu_power_key, 'N/A')
            if final_cpu_power != 'N/A' and final_cpu_power > 0:
                efficiency_power = final_cpu_power
        
        if efficiency_power is not None:
            efficiency = throughput / efficiency_power
            print(f"  Efficiency: {efficiency:.2f} FPS/W")
        else:
            print(f"  Efficiency: N/A FPS/W")