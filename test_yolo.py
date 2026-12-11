from ultralytics import YOLO
from time import perf_counter

# Load the pretrained object detection model
model = YOLO("yolo11n.pt")

# Record the starting time
start = perf_counter()

# Run object detection on a sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device="cpu",
    imgsz=640,
    conf=0.25,
    save=True
)

# Calculate elapsed time
elapsed = perf_counter() - start

# Examine the detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = box.conf.item()
        coordinates = box.xyxy[0].tolist()

        print({
            "class": model.names[class_id],
            "confidence": round(confidence, 3),
            "bounding_box": coordinates
        })

print(f"Total elapsed time: {elapsed:.2f} seconds")
