import generating_images
import training_for_recognition as NN

import sys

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

def return_most_similar_number(inverse_model, forward_model, number_to_analyze):

    # using the inverse model to create the most average image of the number_to_analyze
    initial_y = torch.tensor(generating_images.one_hot_encode(number_to_analyze, variability=0.0), dtype=torch.float32)
    with torch.no_grad():
        x_reconstructed = inverse_model(initial_y.unsqueeze(0)).squeeze(0)

    # using the forward model to give different probabilities to each number for the reconstructed image
    with torch.no_grad():
        # Original classifier output becomes inverse input
        y = forward_model(x_reconstructed.reshape(-1, 1, 28, 28))
        y = torch.softmax(y, dim=1) 

    # 0. Removing the maximum value from the tensor
    y_without_max = y.clone().detach().requires_grad_(False)[0]  # Create a copy to avoid modifying the original tensor
    y_without_max[torch.argmax(y)] = 0

    # 1. Index of the maximum value
    max_idx = torch.argmax(y_without_max)
    max_val = y_without_max[max_idx] 

    # 2. Order of magnitude of all elements
    # Note: 0 will result in -inf, which cleanly won't match non-zero orders
    orders = torch.floor(torch.log10(y_without_max))

    # 3. Order of magnitude of the maximum value
    max_order = orders[max_idx]

    # 4. All indices matching the max value's order of magnitude
    same_order_indices = torch.where(orders == max_order)[0]

    # print(f"Max value: {max_val.item()} at index {max_idx.item()}")
    # print(f"Max order of magnitude: 10^{int(max_order.item())}")
    # print(f"Indices with same order of magnitude: {same_order_indices.tolist()}")

    # print("probabilities of each number: ", y)
    # print("most similar number to ", torch.argmax(initial_y).item(), " is : ", torch.argmax(y - initial_y).item())
 
    return same_order_indices.tolist()


def return_most_similar_numbers(verbose=False):

    # Load the already-trained forward classifier
    inverse_model = generating_images.model_load(prefix="raw_gen")
    inverse_model.eval()

    # Load the already-trained forward classifier
    # forward_model = NN.model_load(which_model="lin")
    forward_model = NN.model_load(which_model="conv")
    forward_model.eval()

    number_to_analyze = 9  # Change this to the number you want to analyze

    # generating_images.plot_image_from_array(inverse_model, number_to_analyze, variability=0.0)  # You can adjust variability and contrast as needed

    list_of_similar_numbers = []

    for num in range(10):
        list_of_similar_numbers.append(return_most_similar_number(inverse_model, forward_model, num))

    if verbose:
        print("List of similar numbers for each digit (0-9):")
        for i, similar_numbers in enumerate(list_of_similar_numbers):
            print(f"Digit {i}: Similar numbers -> {similar_numbers}")

    return list_of_similar_numbers

## tests
return_most_similar_numbers(verbose=True)
print(return_most_similar_numbers(verbose=False))


