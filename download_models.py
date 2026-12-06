import os, urllib.request
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = [ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
         ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
         "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"]
os.makedirs("models", exist_ok=True)
for url in FILES:
    name = url.split("/")[-1]
    print("Downloading", name)
    urllib.request.urlretrieve(url, "models/" + name)
print("Done")
