import json
import sys

from ultralytics import YOLO


def _find_cup_center(model, image_path):
    results = model(image_path, verbose=False)
    cup_boxes = []
    for result in results:
        for box in result.boxes:
            if model.names[int(box.cls)] == "cup":
                cup_boxes.append(box.xyxy[0].cpu().numpy())

    if not cup_boxes:
        return None

    largest_box = max(cup_boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    center = [
        int((largest_box[0] + largest_box[2]) / 2),
        int((largest_box[1] + largest_box[3]) / 2),
    ]
    return center


def main(request_path, result_path):
    with open(request_path, "r", encoding="utf-8") as request_file:
        candidate_image_paths = json.load(request_file)["candidate_image_paths"]

    model = YOLO("yolo26s.pt", verbose=False)
    detections = []
    for image_paths in candidate_image_paths:
        detection = None
        for candidate_index, image_path in enumerate(image_paths):
            center = _find_cup_center(model, image_path)
            if center is not None:
                detection = {"candidate_index": candidate_index, "center": center}
                break
        detections.append(detection)

    with open(result_path, "w", encoding="utf-8") as result_file:
        json.dump(detections, result_file)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
