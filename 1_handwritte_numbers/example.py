###################################################################################
### A simple example of the main functions to generate images from the MNIST data 
# using the trained models and also to recognize numbers from the generated images 
# using the trained models
###################################################################################

import generating_images as GI

## The following function generates an image with N random numbers with or without their corresponding labels and return a list of the numbers generated. 
# The image is saved in a picture_nameV or if no name is provided, it will be saved as a grid.png file in the Generated_images folder.
# Some of the numbers will have a line crossing them, to make the recognition more challenging. 
GI.generate_N_random_image(N=10, labels=True)

print("Numbers generated:", GI.generate_N_random_image(N=5, labels=False))

#### you may also generate a single image of a specific number with the following function:
# GI.generate_image(inverse_model, forward_model, number=5, variability=0.35, constrast=2.0, verbose=True)  # You can adjust variability and contrast as needed
# I won't exaplain it in detail here as you will need to load the models first, which is done in the generating_images.py file as a test, so you can see it there.


#### to recognize a number from an image
# to do that, you can look at the code inside the GI.generate_image function, since there I use the recognition model to check that the images generated are recognizible with high confidence. You can use the same approach to recognize numbers from any image you have, by loading the trained model and using it to predict the number in the image.


# HAVE FUN!!!