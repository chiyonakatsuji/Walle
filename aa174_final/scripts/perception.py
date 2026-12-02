#!/usr/bin/env python3
"""Perception node: one camera, three detectors.

Same network as the course's detector.py (SSDLite320 + MobileNetV3, pretrained on COCO),
but instead of looking for one class it looks for three things at once and publishes
one Bool topic for each:
    /detector/stop_sign   COCO "stop sign"
    /detector/person      COCO "person"       (the pedestrian)
    /detector/reindeer    COCO "teddy bear"   (Rudolph is a stuffed toy; change
                                               ``reindeer_classes`` if he is detected as
                                               something else, e.g. "dog", "sheep", "horse")
A detection only counts if
  * the score is above that class's threshold, and
  * the box is big enough (fraction of the image area). This is how we make the robot
    react only when the object is CLOSE, e.g. stop AT the stop sign, not 3 m before it.
It also republishes the camera image with boxes drawn on /detector_image for RViz.
"""
import time
import typing as T

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool

import torch
from torchvision import transforms
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.utils import draw_bounding_boxes

COCO_LABELS = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def load_model():
    try:  # newer torchvision
        return ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    except TypeError:  # older torchvision (the one in the course VM)
        return ssdlite320_mobilenet_v3_large(pretrained=True)


class Perception(Node):
    def __init__(self) -> None:
        super().__init__("aa174_perception")
        p = self.declare_parameter
        p("stop_sign_threshold", 0.5)
        p("person_threshold", 0.5)
        p("reindeer_threshold", 0.4)
        p("reindeer_classes", ["teddy bear"])
        p("stop_sign_min_area", 0.02)   # box area / image area; bigger = must be closer
        p("person_min_area", 0.01)
        p("reindeer_min_area", 0.0)
        p("max_rate_hz", 5.0)           # don't run the network faster than this
        p("use_compressed", False)      # subscribe to /image/compressed instead of /image
        p("republish_img", True)
        p("show_all_classes", False)    # debug: also draw (gray) and log every other COCO object
        p("show_all_threshold", 0.3)    #   with at least this score, to see what label Rudolph gets

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model().to(self.device).eval()
        self.preprocess = transforms.Compose([transforms.ToTensor()])
        self.bridge = CvBridge()
        self.last_run = 0.0

        self.pubs = {k: self.create_publisher(Bool, f"/detector/{k}", 10)
                     for k in ("stop_sign", "person", "reindeer")}
        self.viz_pub = self.create_publisher(Image, "/detector_image", 10)
        if self.get_parameter("use_compressed").value:
            self.create_subscription(CompressedImage, "/image/compressed", self.compressed_cb, 1)
        else:
            self.create_subscription(Image, "/image", self.image_cb, 1)
        self.get_logger().info(f"Perception ready on {self.device}")

    def gp(self, name: str):
        return self.get_parameter(name).value

    def class_to_key(self, label: str) -> T.Optional[str]:
        if label == "stop sign":
            return "stop_sign"
        if label == "person":
            return "person"
        if label in self.gp("reindeer_classes"):
            return "reindeer"
        return None

    def compressed_cb(self, msg: CompressedImage) -> None:
        self.process(self.bridge.compressed_imgmsg_to_cv2(msg, "rgb8"))

    def image_cb(self, msg: Image) -> None:
        self.process(self.bridge.imgmsg_to_cv2(msg, "rgb8"))

    def process(self, img: np.ndarray) -> None:
        t0 = time.perf_counter()
        if t0 - self.last_run < 1.0 / max(self.gp("max_rate_hz"), 0.1):
            return
        self.last_run = t0

        with torch.no_grad():
            out = self.model(self.preprocess(img).unsqueeze(0).to(self.device))[0]
        boxes = out["boxes"].cpu()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        img_area = float(img.shape[0] * img.shape[1])

        found = {k: False for k in self.pubs}
        keep, texts, colors = [], [], []
        for i in range(len(scores)):
            label = COCO_LABELS[int(labels[i])]
            key = self.class_to_key(label)
            if key is None:
                if self.gp("show_all_classes") and scores[i] >= self.gp("show_all_threshold"):
                    keep.append(i)
                    texts.append(f"{label} p={scores[i]:.2f} (not used)")
                    colors.append((160, 160, 160))
                    self.get_logger().info(f"saw {label} p={scores[i]:.2f}", throttle_duration_sec=1.0)
                continue
            if scores[i] < self.gp(f"{key}_threshold"):
                continue
            x0, y0, x1, y1 = boxes[i].tolist()
            area = (x1 - x0) * (y1 - y0) / img_area
            close = area >= self.gp(f"{key}_min_area")
            found[key] |= close
            keep.append(i)
            texts.append(f"{label} p={scores[i]:.2f} a={area:.3f}{'' if close else ' (far)'}")
            colors.append((0, 255, 0) if close else (255, 165, 0))

        for key, pub in self.pubs.items():
            pub.publish(Bool(data=bool(found[key])))

        if self.gp("republish_img"):
            viz = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
            if keep:
                viz = draw_bounding_boxes(viz, boxes[keep], texts, colors)
            msg = self.bridge.cv2_to_imgmsg(
                np.ascontiguousarray(viz.numpy().transpose(1, 2, 0)), encoding="rgb8")
            self.viz_pub.publish(msg)
        dt_ms = 1e3 * (time.perf_counter() - t0)
        self.get_logger().debug(f"inference {dt_ms:.0f} ms, found {found}")


def main() -> None:
    rclpy.init()
    node = Perception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
