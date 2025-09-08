import cv2
import os


trainedfacemodel = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)


webcam = cv2.VideoCapture(0)

while True:
    correct, video = webcam.read()
    blacknwhite = cv2.cvtColor(video, cv2.COLOR_BGR2GRAY)

    facecordinates = trainedfacemodel.detectMultiScale(blacknwhite)
    for (x, y, w, h) in facecordinates:
        cv2.rectangle(video, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face Detection", video)

    key = cv2.waitKey(1)
    if key == 27:  
        break


