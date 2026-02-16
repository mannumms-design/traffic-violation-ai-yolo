import cv2
import os
from datetime import datetime

# Define vehicle classes from COCO dataset
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

# Define red light zone (simulate traffic signal area)
RED_LIGHT_ZONE_Y = 300  # horizontal line position


def check_red_light_violation(frame, detections, model_names):
    violations = []

    for box in detections:
        cls_id = int(box.cls[0])
        class_name = model_names[cls_id]

        if class_name in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # If vehicle crosses red light line
            if y2 > RED_LIGHT_ZONE_Y:
                violations.append((class_name, x1, y1, x2, y2))

                # Save snapshot
                save_violation_image(frame, class_name)

    return violations


def save_violation_image(frame, class_name):
    if not os.path.exists("output"):
        os.makedirs("output")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"output/{class_name}_violation_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
