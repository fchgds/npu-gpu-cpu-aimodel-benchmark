# download_model.py
# Script to download and convert a sample OpenVINO model using OpenVINO Model Zoo tools

import subprocess
import sys

def download_sample_model():
    """
    Download and convert a sample ResNet-50 TensorFlow model from OpenVINO Model Zoo.
    Uses omz_downloader and omz_converter for proper model handling.
    """
    model_name = "resnet-50-tf"
    
    print(f"Downloading {model_name} model...")
    try:
        # Download the model
        result = subprocess.run([
            "omz_downloader", 
            "--name", model_name,
            "--output_dir", "models"
        ], check=True, capture_output=True, text=True)
        print("Model downloaded successfully.")
        
        # Convert the model to OpenVINO format
        print(f"Converting {model_name} to OpenVINO format...")
        result = subprocess.run([
            "omz_converter", 
            "--name", model_name,
            "--download_dir", "models",
            "--output_dir", "models"
        ], check=True, capture_output=True, text=True)
        print("Model converted successfully.")
        
        print(f"Model files are available in models/public/{model_name}/FP32/")
        
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        print("Make sure OpenVINO Model Zoo tools are installed and available in PATH.")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: omz_downloader or omz_converter not found.")
        print("Please install OpenVINO and make sure the Model Zoo tools are in your PATH.")
        print("Installation: pip install openvino-dev[onnx,tensorflow2,pytorch]")
        sys.exit(1)

if __name__ == "__main__":
    download_sample_model()