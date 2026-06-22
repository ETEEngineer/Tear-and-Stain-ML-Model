import os
import platform
import ctypes
from importlib.util import find_spec

# =====================================================================
# 1. WINDOWS HARDWARE DLL INJECTION PATCH
# =====================================================================
# This forces Windows to hook directly into the isolated PyTorch binaries,
# bypassing the global system PATH conflict that triggers WinError 1114.
if platform.system() == "Windows":
    try:
        spec = find_spec("torch")
        if spec and spec.origin:
            torch_root = os.path.dirname(spec.origin)
            target_dll = os.path.join(torch_root, "lib", "c10.dll")
            if os.path.exists(target_dll):
                # Manually register the specific DLL inside the active memory space
                ctypes.CDLL(os.path.normpath(target_dll))
    except Exception as patch_error:
        print(f"[PATCH WARNING] Bypassing manual DLL mapping: {patch_error}")

# =====================================================================
# 2. CORE MACHINE LEARNING IMPORT
# =====================================================================
# Now safe to import - the backend C++ dependencies are already mapped
from ultralytics import YOLO

if __name__ == '__main__':
    # Instantiate the base YOLOv8 Nano model weights
    model = YOLO('yolov8n.pt')
    
    print("\n[SUCCESS] Environment Linked. Initializing Dataset Matrix...")
    
    # Fire the 50-epoch training script
    model.train(
        data='C:/TearInspectionProject/dataset/data.yaml',
        epochs=50,
        imgsz=640,
        device='cpu',
        workers=2
    )
    print("\n=== Pipeline Complete: best.pt generated successfully ===")