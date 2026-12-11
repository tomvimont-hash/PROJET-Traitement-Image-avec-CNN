import cv2
import numpy as np

'''Même fichier que utils.py utilisé dans le TP Traitement d'image (escalier)'''

def num_to_image_path(num_image: int) -> str:
    return "smd_resistors/{}.jpg".format(num_image)

def load_image(path: str) -> np.ndarray:
    """Loads an image in memory from path."""
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # BGR -> RGB
    image = np.array(image)
    return image

def get_image_info(image: np.ndarray) -> str:
    return "shape: {0} ; type: {1}".format(image.shape, image.dtype)
