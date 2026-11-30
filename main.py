import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
import numpy as np
import io
import tensorflow as tf
import cv2

# Initialize FastAPI app
app = FastAPI(title="Image Classification API")

# Global variables for model and class names
model = None
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Define the path to your model file
MODEL_PATH = r'C:\Users\SANJANA\OneDrive\Desktop\CNN_prediction\CNN (1).h5' # Make sure this path is correct relative to main.py

@app.on_event("startup")
async def load_model():
    """Load the Keras model when the FastAPI application starts up."""
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not load model: {e}")

def preprocess_image(image_bytes: bytes):
    """Preprocesses the image for the model prediction."""
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # Reads in BGR format

    if img is None:
        raise ValueError("Could not decode image.")

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to model input size (32, 32)
    resized_image = cv2.resize(rgb_image, (32, 32))

    # Normalize pixel values to [0, 1]
    # normalized_image = resized_image / 255.0

    # Add batch dimension (model expects (1, 32, 32, 3))
    final_image = np.expand_dims(resized_image, axis=0)

    return final_image

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    """Predicts the class of an uploaded image."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Server startup failed?")

    # Read image content
    image_bytes = await file.read()

    try:
        # Preprocess the image
        processed_image = preprocess_image(image_bytes)

        # Make prediction
        predictions = model.predict(processed_image)
        predicted_probabilities = predictions[0].tolist()

        # Get the predicted class index and name
        predicted_index = np.argmax(predictions)
        predicted_class_name = class_names[predicted_index]

        # Create a dictionary of class probabilities
        prob_dict = {class_names[i]: float(predicted_probabilities[i]) for i in range(len(class_names))}

        return {
            "filename": file.filename,
            "predicted_class": predicted_class_name,
            "probabilities": prob_dict
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# To run the app directly from this script (for development/testing)
# This block will NOT run when using 'uvicorn main:app'
# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
