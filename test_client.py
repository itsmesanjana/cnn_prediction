import requests

# The URL of your FastAPI server
API_URL = "http://127.0.0.1:8000/predict/"

# The path to the image you want to send
IMAGE_PATH = r"C:\Users\SANJANA\OneDrive\Desktop\CNN_prediction\images (1).jpg" # Ensure this image file exists in the client's directory

def send_image_for_prediction(image_path):
    try:
        with open(image_path, "rb") as image_file:
            files = {"file": (image_path, image_file, "image/jpeg")}
            response = requests.post(API_URL, files=files)

        response.raise_for_status()  # Raise an exception for HTTP errors (4xx or 5xx)

        print("Prediction successful!")
        print(response.json())

    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to the API server at {API_URL}. Is the server running?")
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        if e.response is not None:
            print(f"Server response: {e.response.text}")
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    print(f"Sending image '{IMAGE_PATH}' for prediction...")
    send_image_for_prediction(IMAGE_PATH)
