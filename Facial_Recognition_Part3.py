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

face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


def face_detector(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return img, None
    roi = None
    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
        roi = cv2.resize(img[y : y + h, x : x + w], (200, 200))
    return img, roi


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image, face = face_detector(frame)
    if face is None:
        cv2.putText(image, "Face Not Found", (250, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 2)
    else:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        _, distance = model.predict(face)
        confidence = int(100 * (1 - distance / 300))
        cv2.putText(image, f"{confidence}% Confidence", (100, 120), cv2.FONT_HERSHEY_COMPLEX, 1, (250, 120, 255), 2)
        state = "Unlocked" if confidence > 75 else "Locked"
        color = (0, 255, 0) if confidence > 75 else (0, 0, 255)
        cv2.putText(image, state, (250, 450), cv2.FONT_HERSHEY_COMPLEX, 1, color, 2)
    cv2.imshow("Face Cropper", image)
    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()
