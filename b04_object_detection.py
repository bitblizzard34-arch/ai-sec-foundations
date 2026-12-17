"""使用 torchvision 的 COCO Faster R-CNN 对自备图片做目标检测。"""

import argparse
import json


def filter_predictions(prediction, threshold=0.5):
    return [
        {"label_id": int(label), "score": float(score), "box": box.tolist()}
        for box, label, score in zip(
            prediction["boxes"], prediction["labels"], prediction["scores"]
        )
        if float(score) + 1e-6 >= threshold
    ]


def detect_file(path, threshold=0.5, device="cpu"):
    import torch
    from PIL import Image
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
    with Image.open(path) as image:
        tensor = weights.transforms()(image.convert("RGB")).to(device)
    with torch.inference_mode():
        prediction = model([tensor])[0]
    detections = filter_predictions(prediction, threshold)
    for row in detections:
        row["category"] = weights.meta["categories"][row["label_id"]]
    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(detect_file(args.image, args.threshold, args.device), indent=2))
