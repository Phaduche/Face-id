import cv2
import numpy as np
from os import listdir
from os.path import isfile, join

data_path = "faces/"
onlyfiles = [f for f in listdir(data_path) if isfile(join(data_path, f))]
training_data, labels = [], []

for i, file_name in enumerate(onlyfiles):
    image_path = data_path + file_name
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        continue
    training_data.append(np.asarray(image, dtype=np.uint8))
    labels.append(i)

if not labels:
    print("No training data")
    raise SystemExit

labels = np.asarray(labels, dtype=np.int32)
model = cv2.face.LBPHFaceRecognizer_create()
model.train(np.asarray(training_data), labels)
print("Model Training Complete")
