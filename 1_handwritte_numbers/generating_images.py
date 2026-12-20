import os
from tabnanny import verbose
import tempfile
from pathlib import Path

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

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import mnist_loader

import numpy as np
import random

import from_data_to_images 
import training_for_recognition as NN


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

# --------------------------------------------------
# 1. Inverse network: 10 -> 100 -> 784
# --------------------------------------------------

class InverseNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(10, 500),
            nn.Sigmoid(),
            nn.Linear(500, 784),
            nn.Sigmoid()
        )

    def forward(self, y):
        return self.net(y)


# --------------------------------------------------
# 2. Evaluation
# --------------------------------------------------

def evaluate(model, loader, device):

    model.eval()
    total_loss = 0.0
    criterion = nn.MSELoss()

    with torch.no_grad():
        for y, x in loader:
            y, x = y.to(device), x.to(device)

            reconstructed = model(y)
            loss = criterion(reconstructed, x)

            total_loss += loss.item() * y.size(0)

    return total_loss / len(loader.dataset)

def model_load(prefix="raw_gen"):
    suffix = "_model.pt"
    filename = f"{prefix}{suffix}"
    # Get the directory where this Python script is located
    script_dir = Path(__file__).resolve().parent
    # Join it with your file path
    file_path = script_dir / "Saved_models" / filename 

    # 1. Define the CPU device
    device = torch.device("cpu")

    # 2. Initialize your model architecture on the CPU
    model = InverseNetwork()
        
    # 3. Safely load the weights mapped to CPU
    state_dict = torch.load(
        file_path, 
        map_location=device, 
        weights_only=True
    )
    model.load_state_dict(state_dict)
    print("Model loaded from ", file_path)

    # 4. Ensure the model is on CPU and set to evaluation mode
    model.to(device)
    model.eval()

    # 5. Return the model so you can use it outside
    return model

def one_hot_encode(n, variability=0.4):
  if not 0 <= n <= 9:
    raise ValueError("Input must be an integer between 0 and 9.")
  
  return [random.uniform(1.0-(variability/2.0), 1) if i == n else random.uniform(0.0, variability) for i in range(10)]
  #return [1 if i == n else 0 for i in range(10)]

def one_hot_encode_no_similar(n, variability=0.4, similar_numbers=[]):
  if not 0 <= n <= 9:
    raise ValueError("Input must be an integer between 0 and 9.")
  
  return [random.uniform(1.0-(variability/1.5), 1) if i == n else (random.uniform(0.0, variability/10.0) if i in similar_numbers else random.uniform(0.0, variability)) for i in range(10)]
  #return [1 if i == n else 0 for i in range(10)]

def contrast(x, A=0.5, t=0.02, n=4):
    """Boost faint-but-present pixels; leave ~0 and ~1 alone."""
    x = np.clip(x, 0.0, 1.0)
    s = x**n / (x**n + t**n)          # soft gate: ~0 below t, ~1 above
    return x +  A * x**3 * (1.0 - x) * s

def generate_image(inverse_model, forward_model, number, variability=0.4, constrast=2.0, verbose=False):

    similar_numbers = [[6], [8], [3, 7, 8], [8], [7, 8, 9], [9], [5], [3], [2, 3, 9], [8]]

    if len(similar_numbers) > 0:
        y = torch.tensor(one_hot_encode_no_similar(number, variability, similar_numbers), dtype=torch.float32) 
    else:
        y = torch.tensor(one_hot_encode(number, variability), dtype=torch.float32)

    with torch.no_grad():
        x_reconstructed = inverse_model(y.unsqueeze(0)).squeeze(0)

    
    # from_data_to_images.figure_from_array(from_data_to_images.rotate_image(x_reconstructed.cpu().numpy(), theta_degrees=variability*(60.0/0.4)*random.uniform(-1.0, 1.0)), picture_name=f"{number}.png" 
    #     )

    image_data = from_data_to_images.rotate_image(contrast(x_reconstructed.cpu().numpy(), A=constrast, t=0.05, n=10), theta_degrees=np.power(variability,0.25)*(30.0/np.power(0.3,0.25))*random.uniform(-1.0, 1.0)) #power the variability to increase the rotation for smaller variability values

    if verbose:
        from_data_to_images.figure_from_array(image_data, picture_name=f"{number}.png")

    # print(image_data.shape)

    with torch.no_grad():
        # Original classifier to check if it is recognizible
        y = forward_model( torch.tensor(image_data, dtype=torch.float32).reshape(-1, 1, 28, 28))

    predictions = y.argmax(dim=1)

    if predictions == number:
        y = torch.softmax(y, dim=1)
        if (y.max(dim=1).values > 0.65).any():
            if verbose:
                print(f"Image of {number} is recognizible with high confidence: {y.max(dim=1).values.item():.4f}")
            return image_data

    print("Image generated is not recognizible with high confidence, regenerating with lower variability...")

    return generate_image(inverse_model, forward_model, number, variability=variability*0.9, constrast=2.0, verbose=False)



def generate_N_random_image(prefixV="raw_gen", which_modelV="conv", N=10, labels=False, picture_nameV="grid.png"):

    # Load the already-trained inverse classifier
    inverse_model = model_load(prefix=prefixV)
    inverse_model.eval()
    
    # Load the already-trained forward classifier
    forward_model = NN.model_load(which_model=which_modelV)
    forward_model.eval()

    numbers_to_plot = []
    images_to_plot = []

    for i in range(N):
        num = random.randint(0, 9)
        numbers_to_plot.append(num)
        if random.random() < 0.85:  # 85% chance to add a line crossing the number
            images_to_plot.append(from_data_to_images.add_line_to_image(generate_image(inverse_model, forward_model, num, variability=0.35, constrast=2.0, verbose=False), theta_degrees=random.uniform(10.0, 170.0), length_percent=random.uniform(33.0, 100.0), thickness_h= 2 if random.random() < 0.25 else 1, center= True if random.random() < 0.25 else False))  # You can adjust variability and contrast as needed
        else:
            images_to_plot.append(generate_image(inverse_model, forward_model, num, variability=0.35, constrast=2.0, verbose=False))  # You can adjust variability and contrast as needed

    from_data_to_images.figures_from_arrays(images_to_plot, picture_name=picture_nameV, nrows=N//5, ncols=5, titles=numbers_to_plot if labels else None)

    return numbers_to_plot



##### test

# # Load the already-trained inverse classifier
# inverse_model = model_load(prefix="raw_gen")
# inverse_model.eval()

# # Load the already-trained forward classifier
# # forward_model = NN.model_load(which_model="lin")
# forward_model = NN.model_load(which_model="conv")
# forward_model.eval()


# numbers_to_plot = []

# for num in range(10):
#     numbers_to_plot.append(generate_image(inverse_model, forward_model, num, variability=0.35, constrast=2.0, verbose=False))  # You can adjust variability and contrast as needed

# from_data_to_images.figures_from_arrays(numbers_to_plot, picture_name="grid.png", nrows=2, ncols=5, titles=list(range(10)))

# numbers_to_plot = []

# for num in range(10):
#     numbers_to_plot.append(generate_image(inverse_model, forward_model, num, variability=0.35, constrast=2.0, verbose=False))  # You can adjust variability and contrast as needed

# from_data_to_images.figures_from_arrays(numbers_to_plot, picture_name="grid.png", nrows=2, ncols=5, titles=list(range(10)))


# numbers_to_plot = []

# for num in range(18):
#     num = 0
#     numbers_to_plot.append(generate_image(inverse_model, forward_model, num, variability=0.35, constrast=2.0,  verbose=False))  # You can adjust variability and contrast as needed

# from_data_to_images.figures_from_arrays(numbers_to_plot, picture_name="grid.png", nrows=3, ncols=6)
 
 
# generate_N_random_image(N=10, labels=True)
# generate_N_random_image(N=5, labels=False)