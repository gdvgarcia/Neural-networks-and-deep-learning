## to improve... for each number take a gaussian standard deviation for the different neurons
## use this gaussian to generate realistic values for the one_hot 
## also train a better NN with more hidden neurons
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
import training_for_recognition as NN

import random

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


# --------------------------------------------------
# 3. Training
# --------------------------------------------------

def train(model, train_data, val_data,
          epochs=30, batch_size=100, lr=0.001, N_half=5, N_stop=15):

    device = pick_device()
    model.to(device)

    best_val = float("inf")
    no_improve = 0        # epochs since last improvement (for stopping)
    since_lr_cut = 0      # epochs since last improvement OR last LR cut (for halving)


    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True
    )

    val_loader = DataLoader(
        val_data, batch_size=batch_size
    )

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=1.0e-6)

    for epoch in range(epochs):

        model.train()

        for y, x in train_loader:

            y, x = y.to(device), x.to(device)

            optimizer.zero_grad()

            reconstructed = model(y)
            loss = criterion(reconstructed, x)

            loss.backward()
            optimizer.step()

        val_loss = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"- Validation MSE: {val_loss:.6f}"
        )

        if val_loss < best_val:
            best_val = val_loss 
            no_improve = 0
            since_lr_cut = 0
        else:
            no_improve += 1
            since_lr_cut += 1

            if since_lr_cut >= N_half:
                for g in optimizer.param_groups:
                    g["lr"] *= 0.5
                since_lr_cut = 0
                print(f"  -> halving lr to {optimizer.param_groups[0]['lr']:.2e}")

            if no_improve >= N_stop:
                print(f"  -> early stopping (no improvement in {N_stop} epochs)")
                break

    return model

import numpy as np

def one_hot_encode_random(x, num_classes=10):
    x = np.asarray(x)
    if np.any((x < 0) | (x >= num_classes)):
        raise ValueError(f"All inputs must be integers between 0 and {num_classes - 1}.")
    
    # 1. Fill the entire output shape with low random values [0.0, 0.1)
    out_shape = x.shape + (num_classes,)
    result = np.random.uniform(0.0, 0.1, size=out_shape)
    
    # 2. Overwrite the target positions with high random values [0.9, 1.0)
    if x.ndim == 0:
        result[x] = np.random.uniform(0.9, 1.0)
    else:
        rows = np.arange(x.size)
        result.reshape(-1, num_classes)[rows, x.ravel()] = np.random.uniform(0.9, 1.0, size=x.size)
        
    return result

def one_hot_encode_exact(x, num_classes=10):
    return np.eye(num_classes, dtype=int)[x]

# --------------------------------------------------
# 4. Prepare inverse training data
# --------------------------------------------------

training_data, validation_data, test_data = (
    mnist_loader.load_data_wrapper_linear()
)

training_data_conv, validation_data_conv, test_data_conv = (
    mnist_loader.load_data_wrapper_convolution()
)


# Load the already-trained forward classifier
# forward_model = NN.model_load(which_model="lin")
forward_model = NN.model_load(which_model="conv")
forward_model.eval()


with torch.no_grad():

    def make_inverse_dataset(dataset,dataset_conv):

        x, _ = dataset_conv.tensors

        # Original classifier output becomes inverse input
        y = forward_model(x)
        y = torch.softmax(y, dim=1) 

        # x, y = dataset.tensors
        # y = torch.as_tensor(one_hot_encode_exact(y), dtype=torch.float32)

        
        x, _ = dataset.tensors

        # print("Inverse dataset created with shape:", y.shape, x.shape)
        # print("Inverse dataset sample y:", y[0])

        # Original image becomes inverse target
        return TensorDataset(y, x)

    inverse_train = make_inverse_dataset(training_data, training_data_conv)
    inverse_val = make_inverse_dataset(validation_data, validation_data_conv)
    inverse_test = make_inverse_dataset(test_data, test_data_conv)


# --------------------------------------------------
# 5. Train inverse network
# --------------------------------------------------

inverse_model = InverseNetwork()

inverse_model = train(
    inverse_model,
    inverse_train,
    inverse_val,
    epochs=200,
    batch_size=50,
    lr=25.5,
    N_half=8,
    N_stop=30
)


# --------------------------------------------------
# 6. Test
# --------------------------------------------------

test_loader = DataLoader(inverse_test, batch_size=500)

test_mse = evaluate(
    inverse_model,
    test_loader,
    next(inverse_model.parameters()).device
)

print(f"\nFinal Test MSE: {test_mse:.6f}")

device = torch.device("cpu")
inverse_model.to(device)

# --------------------------------------------------
# 7. Generate an image from a test prediction
# --------------------------------------------------

import from_data_to_images

y = torch.tensor(one_hot_encode_random(7), dtype=torch.float32)

with torch.no_grad():
    x_reconstructed = inverse_model(y.unsqueeze(0)).squeeze(0)

from_data_to_images.figure_from_array(
    x_reconstructed.cpu().numpy(), picture_name="7.png"
)

# --------------------------------------------------
# 8. Saving the model safely
# --------------------------------------------------

import os
import tempfile
from pathlib import Path

def save_weights_model_cpu_safely(model, prefix="raw_gen"):
    # Construct file name
    suffix = "_model.pt"
    filename = f"{prefix}{suffix}"
    # Get the directory where this Python script is located
    script_dir = Path(__file__).resolve().parent
    # Join it with your file path
    file_path = script_dir / "Saved_models" / filename 

    # 1. Record original device so we can restore it if training continues
    original_device = next(model.parameters()).device
    
    # 2. Ensure the target directory exists
    target_dir = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(target_dir, exist_ok=True)
    
    tmp_path = None
    try:
        # 3. Move model to CPU before saving
        model.to("cpu")
        
        # 4. Create a temporary file in the SAME directory as the final file
        # (Required so os.replace() performs an instant, atomic rename)
        with tempfile.NamedTemporaryFile(dir=target_dir, delete=False, suffix=".tmp") as tmp_file:
            tmp_path = tmp_file.name
            torch.save(model.state_dict(), tmp_file)
            
            # Flush Python and OS buffers to ensure data is physically written to disk
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
            
        # 5. Atomically rename temp file to final destination (overwrites safely)
        os.replace(tmp_path, file_path)
        print("File save at ", file_path)
        
    except Exception as e:
        # Clean up the partial temp file if anything goes wrong
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e
        
    finally:
        # 6. Move the model back to its original GPU device
        model.to(original_device)    

save_weights_model_cpu_safely(inverse_model, prefix="raw_gen_conv")

print("Training linear is over.")

# y, x_original = inverse_test[0]

# print(y.shape)
 

# inverse_model.eval()

# with torch.no_grad():
#     x_reconstructed = inverse_model(y.unsqueeze(0)).squeeze(0)

# print("Reconstruction MSE:",
#       nn.functional.mse_loss(x_reconstructed, x_original).item())

# from_data_to_images.figure_from_array(
#     x_reconstructed.cpu().numpy()
# )

# from_data_to_images.figure_from_array(
#     x_original.cpu().numpy()
# )
