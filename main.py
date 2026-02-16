import cv2
from ultralytics import YOLO
from violation_logic import check_red_light_violation, RED_LIGHT_ZONE_Y

# Load pre-trained YOLO11 model
model = YOLO("yolo11n.pt")

# Open video file (replace with your video path)
cap = cv2.VideoCapture("traffic.MOV")

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    detections = results[0].boxes
    names = model.names

    # Check violation
    violations = check_red_light_violation(frame, detections, names)

    # Draw red light line
    cv2.line(frame, (0, RED_LIGHT_ZONE_Y),
             (frame.shape[1], RED_LIGHT_ZONE_Y),
             (0, 0, 255), 2)

    # Draw bounding boxes
    for box in detections:
        cls_id = int(box.cls[0])
        class_name = names[cls_id]
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if class_name in ["car", "motorcycle", "bus", "truck"]:
            color = (0, 255, 0)

            # Highlight violation
            if y2 > RED_LIGHT_ZONE_Y:
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame,
                        f"{class_name} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2)

    cv2.imshow("Traffic Violation Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
