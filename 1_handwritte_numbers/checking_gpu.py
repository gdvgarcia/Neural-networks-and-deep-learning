
import sys
import importlib

try:
    import torch
except ImportError:
    torch = None

# Check if torch failed to import OR if it imported an empty namespace folder (__file__ is None)
if torch is None or getattr(torch, "__file__", None) is None:
    custom_path = r"C:\pypackages"
    if custom_path not in sys.path:
        # insert(0, ...) ensures Python checks C:\pypackages BEFORE standard folders
        sys.path.insert(0, custom_path)
    
    # Remove the broken/empty 'torch' reference from Python's cache if it exists
    if "torch" in sys.modules:
        del sys.modules["torch"]
        
    import torch

print(torch.__file__)

def pick_device():
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except ImportError:
        pass
    
    return torch.device("cpu")

print("Device Name:", pick_device())
print("Device Name:", torch.device("cpu"))

# print("XPU Available:", torch.xpu.is_available())
# if torch.xpu.is_available():
#     print("Device Name:", pick_device())