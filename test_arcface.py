from deepface import DeepFace

# Path to a sample image
img_path = "test.jpg"  # replace with any image you have

# This will trigger model download and create .deepface folder
embedding = DeepFace.represent(img_path=img_path, model_name="ArcFace")

print("Embedding generated successfully!")
print(embedding)
