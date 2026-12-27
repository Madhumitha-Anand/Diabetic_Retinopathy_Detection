import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("best_model.keras")

IMG_SIZE = 224

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    class_names = ['DR', 'No_DR']
    predicted_class = class_names[np.argmax(prediction)]

    print("Prediction:", predicted_class)

# 🔥 Change this path to any image you want to test
predict_image("C:/Users/madhu/Desktop/projects/DR_Detection_Project/dataset/train/DR/0ac436400db4.png")