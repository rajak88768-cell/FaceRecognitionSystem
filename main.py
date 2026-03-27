import cv2
import os
import csv
import threading
from datetime import datetime
from deepface import DeepFace

cap = cv2.VideoCapture(0)
cap.set(3,640)
cap.set(4,480)

authorized_folder = "authorized_users"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

name_detected = "Scanning..."
processing = False
frame_count = 0
last_detected = {}

# create log file
if not os.path.exists("entry_log.csv"):
    with open("entry_log.csv","w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["Name","Time"])


def recognize_face(face_img):

    global name_detected, processing

    temp_img = "temp.jpg"
    cv2.imwrite(temp_img, face_img)

    best_match = "Unknown"
    min_distance = 1.0

    for img in os.listdir(authorized_folder):

        db_img = os.path.join(authorized_folder, img)

        try:
            result = DeepFace.verify(
                temp_img,
                db_img,
                enforce_detection=False,
                model_name="Facenet",
                distance_metric="cosine"
            )

            distance = result["distance"]

            if distance < min_distance:
                min_distance = distance
                best_match = img.split(".")[0]

        except:
            pass

    if min_distance < 0.35:
        name_detected = best_match
    else:
        name_detected = "Unknown"

    processing = False


while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:

        face_img = frame[y:y+h, x:x+w]

        color = (0,255,0) if name_detected!="Unknown" else (0,0,255)

        cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)

        cv2.putText(frame,name_detected,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2)

        if frame_count % 20 == 0 and not processing:

            processing = True

            threading.Thread(
                target=recognize_face,
                args=(face_img,)
            ).start()


    if name_detected == "Unknown":

        cv2.putText(frame,"ACCESS DENIED",(50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    elif name_detected != "Scanning...":

        cv2.putText(frame,"ACCESS GRANTED",(50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        current_time = datetime.now()

        if name_detected not in last_detected or \
        (current_time-last_detected[name_detected]).seconds > 10:

            with open("entry_log.csv","a",newline="") as f:
                writer=csv.writer(f)
                writer.writerow([name_detected,
                                 current_time.strftime("%H:%M:%S")])

            last_detected[name_detected] = current_time

            print("Access granted. Closing camera...")

            cv2.imshow("Face Recognition Entry System",frame)
            cv2.waitKey(2000)
            break


    cv2.imshow("Face Recognition Entry System",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()