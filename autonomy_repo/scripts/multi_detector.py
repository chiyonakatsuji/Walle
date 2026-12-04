#!/usr/bin/env python3
"""
One detector for all classes: runs the SSDLite320 MobileNetV3 COCO model (the same
model, preprocessing and labels as asl_tb3_driver's detector.py) ONCE per camera frame
and publishes a True/False topic per class from that single result.

  /image/compressed (sensor_msgs/CompressedImage)  -- JPEG from the robot, small over wifi
      (or /image (sensor_msgs/Image) with compressed:=false)
  --> /stop_sign_bool, /person_bool, /reindeer_bool (std_msgs/Bool)
  --> /detections_image (sensor_msgs/Image): the frame with every box and label, for RViz

Newest frame only: the image callback just stores the latest frame (replacing any
frame not yet processed), and a separate thread runs the model on whatever is newest
when it is free. If the model is slower than the camera, old frames are dropped instead
of queuing up, so detections are never about where the robot used to be.

Each class has its own COCO label and threshold (parameters `<name>_class` and
`<name>_threshold`); a class is detected if any box with that label scores above
its threshold.
"""

import threading
import time

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool
from torchvision import transforms
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.utils import draw_bounding_boxes

# Same list (and order) as asl_tb3_driver's detector.py: the model's label i is COCO_LABELS[i].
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

# (topic name, default COCO label, default threshold). Publishes /<name>_bool.
DEFAULT_CLASSES = [
    ("stop_sign", "stop sign", 0.5),
    ("person", "person", 0.8),
    ("reindeer", "teddy bear", 0.5),
]

GREEN, RED = (0, 255, 0), (255, 0, 0)   # RGB: our classes, other boxes


def load_model():
    """The pretrained COCO SSDLite model, as detector.py loads it. Newer torchvision
    names the pretrained weights with `weights=`; older ones use `pretrained=True`."""
    try:
        return ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    except TypeError:
        return ssdlite320_mobilenet_v3_large(pretrained=True)


class MultiDetector(Node):
    def __init__(self):
        super().__init__("multi_detector")

        self.declare_parameter("compressed", True)                 # JPEG frames (small over wifi)
        self.declare_parameter("image_topic", "/image/compressed")
        self.declare_parameter("republish_img", True)              # publish /detections_image
        self.declare_parameter("viz_threshold", 0.5)               # draw other COCO boxes above this
        self.classes = []                                          # (name, label, publisher)
        for name, label, threshold in DEFAULT_CLASSES:
            self.declare_parameter(f"{name}_class", label)
            self.declare_parameter(f"{name}_threshold", threshold)
            self.classes.append((name, self.create_publisher(Bool, f"/{name}_bool", 10)))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model().to(self.device).eval()
        self.preprocess = transforms.Compose([transforms.ToTensor()])
        self.bridge = CvBridge()

        self.image_pub = self.create_publisher(Image, "/detections_image", 1)

        # Keep only the newest frame, both in the subscription queue and here.
        self.lock = threading.Lock()
        self.latest = None              # newest frame not yet processed
        self.new_frame = threading.Event()
        self.received = self.processed = 0
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        compressed = bool(self.get_parameter("compressed").value)
        topic = str(self.get_parameter("image_topic").value)
        self.create_subscription(CompressedImage if compressed else Image, topic,
                                 self.image_callback, qos)

        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()
        self.create_timer(10.0, self.report_rate)
        self.get_logger().info(
            f"Detecting {', '.join(f'{n}={self.label(n)!r}>{self.threshold(n)}' for n, _ in self.classes)} "
            f"on {topic} ({self.device}), newest frame only.")

    def label(self, name):
        return str(self.get_parameter(f"{name}_class").value)

    def threshold(self, name):
        return float(self.get_parameter(f"{name}_threshold").value)

    # ------------------------------------------------------------------ #
    def image_callback(self, msg):
        """Just keep the newest frame; the worker thread does the inference."""
        with self.lock:
            self.latest = msg
            self.received += 1
            self.new_frame.set()

    def run(self):
        while rclpy.ok():
            if not self.new_frame.wait(timeout=0.5):
                continue
            with self.lock:
                msg, self.latest = self.latest, None
                self.new_frame.clear()
            if msg is None:
                continue
            try:
                self.process(msg)
            except Exception as e:   # keep the thread alive on one bad frame
                self.get_logger().error(f"Detection failed on a frame: {e!r}",
                                        throttle_duration_sec=5.0)

    def report_rate(self):
        with self.lock:
            received, processed = self.received, self.processed
            self.received = self.processed = 0
        if received:
            self.get_logger().info(
                f"Frames in last 10 s: {received} received, {processed} processed "
                f"({received - processed} skipped as stale).")
        else:
            self.get_logger().warn(
                f"No camera frames on {self.get_parameter('image_topic').value} in the last 10 s.")

    # ------------------------------------------------------------------ #
    def to_rgb(self, msg):
        if isinstance(msg, CompressedImage):
            bgr = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"could not decode a {msg.format!r} image")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.bridge.imgmsg_to_cv2(msg, "rgb8")

    def process(self, msg):
        img = self.to_rgb(msg)

        start = time.perf_counter()
        with torch.no_grad():
            output = self.model(self.preprocess(img).unsqueeze(0).to(self.device))[0]
        inference_ms = 1e3 * (time.perf_counter() - start)

        scores = output["scores"].cpu().numpy()
        labels = [COCO_LABELS[i] for i in output["labels"].cpu().numpy()]

        # One result, one Bool per class.
        targets = {self.label(n): self.threshold(n) for n, _ in self.classes}
        for name, pub in self.classes:
            label, thresh = self.label(name), self.threshold(name)
            pub.publish(Bool(data=any(l == label and s > thresh for l, s in zip(labels, scores))))

        with self.lock:
            self.processed += 1

        if not self.get_parameter("republish_img").value:
            return
        viz = float(self.get_parameter("viz_threshold").value)
        keep, texts, colors = [], [], []
        for i, (l, s) in enumerate(zip(labels, scores)):
            if l in targets and s > targets[l]:
                keep.append(i); texts.append(f"{l} [p={s:.3f}]"); colors.append(GREEN)
            elif s > viz:
                keep.append(i); texts.append(f"{l} [p={s:.3f}]"); colors.append(RED)
        out = img
        if keep:
            out = draw_bounding_boxes(torch.from_numpy(img.transpose(2, 0, 1)).contiguous(),
                                      output["boxes"][keep].cpu(), texts, colors)
            out = np.ascontiguousarray(out.numpy().transpose(1, 2, 0))
        else:
            out = img.copy()
        cv2.putText(out, f"[{inference_ms:.0f} ms]", (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN)
        img_msg = self.bridge.cv2_to_imgmsg(out, encoding="rgb8")
        img_msg.header = msg.header
        self.image_pub.publish(img_msg)


def main():
    rclpy.init()
    node = MultiDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
