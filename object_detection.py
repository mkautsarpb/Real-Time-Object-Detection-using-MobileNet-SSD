import numpy as np
import cv2

min_confidence = 0.6
classes = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
           'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
           'horse', 'motorbike', 'person', 'pottedplant', 'sheep',
           'sofa', 'train', 'tvmonitor']
colors = np.random.uniform(0, 255, size=(len(classes), 3))

# Load model
net = cv2.dnn.readNetFromCaffe(
    'models/MobileNetSSD_deploy.prototxt.txt',
    'models/MobileNetSSD_deploy.caffemodel'
)

# Gunakan webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]

    # Preprocessing
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detected_objects = net.forward()

    # Loop hasil deteksi
    for i in range(detected_objects.shape[2]):
        confidence = detected_objects[0, 0, i, 2]

        if confidence > min_confidence:
            class_id = int(detected_objects[0, 0, i, 1])
            prediction_text = f"{classes[class_id]}: {confidence:.2f}"

            # Hitung bounding box
            box = detected_objects[0, 0, i, 3:7] * np.array([width, height, width, height])
            (start_x, start_y, end_x, end_y) = box.astype("int")

            # Gambar bounding box
            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), colors[class_id], 2)

            # Tentukan posisi label
            if start_y > 30:
                y = start_y - 15
            else:
                y = start_y + 15

            # Tulis label
            cv2.putText(frame, prediction_text, (start_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[class_id], 2)

    # Tampilkan hasil
    cv2.imshow("Frame", frame)

    # Tekan "q" untuk keluar
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
