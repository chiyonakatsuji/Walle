"""Checks perception.py's decision logic with a FAKE network (no torch needed).

The real network can only be tested on a machine with torch + a camera (course VM / robot).
Here we fake the network output and check: class -> topic mapping, score thresholds,
the "box must be big enough" rule, and that all three topics are published every frame.
Run:  python3 test/test_perception_logic.py
"""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_ros as F  # noqa: E402

F.install()


class FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self): return self
    def numpy(self): return self.a
    def tolist(self): return self.a.tolist()
    def __len__(self): return len(self.a)
    def __getitem__(self, i): return FakeTensor(self.a[i])
    def unsqueeze(self, _): return self
    def to(self, _): return self
    def transpose(self, *a): return self


NEXT_OUTPUT = {}


class FakeModel:
    def to(self, _): return self
    def eval(self): return self

    def __call__(self, _x):
        return [{k: FakeTensor(v) for k, v in NEXT_OUTPUT.items()}]


class NoGrad:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


mod("torch", cuda=types.SimpleNamespace(is_available=lambda: False), no_grad=NoGrad,
    from_numpy=lambda a: FakeTensor(a))
mod("torchvision")
mod("torchvision.transforms", Compose=lambda fs: (lambda img: FakeTensor(img)), ToTensor=lambda: None)
sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
mod("torchvision.models"); mod("torchvision.models.detection",
                               ssdlite320_mobilenet_v3_large=lambda **k: FakeModel())
mod("torchvision.utils", draw_bounding_boxes=lambda img, boxes, texts, colors: img)
mod("cv_bridge", CvBridge=lambda: types.SimpleNamespace(
    imgmsg_to_cv2=lambda m, enc: m.img, compressed_imgmsg_to_cv2=lambda m, enc: m.img,
    cv2_to_imgmsg=lambda a, encoding: F.Image()))

perc = F.load_script("perception")
P = perc.Perception()
got = {}
for k in ("stop_sign", "person", "reindeer"):
    F.WORLD.subs.setdefault(f"/detector/{k}", []).append(lambda m, k=k: got.__setitem__(k, m.data))

IMG = np.zeros((240, 320, 3))          # area 76800 px
STOP, PERSON, TEDDY, DOG = 13, 1, 88, 18
assert perc.COCO_LABELS[STOP] == "stop sign" and perc.COCO_LABELS[TEDDY] == "teddy bear"


def frame(dets, t):
    """dets: list of (label, score, box_w, box_h)"""
    NEXT_OUTPUT.clear()
    NEXT_OUTPUT["labels"] = [d[0] for d in dets]
    NEXT_OUTPUT["scores"] = [d[1] for d in dets]
    NEXT_OUTPUT["boxes"] = [[0, 0, d[2], d[3]] for d in dets] or np.zeros((0, 4))
    perc.time.perf_counter = lambda: t
    got.clear()
    P.image_cb(types.SimpleNamespace(img=IMG))
    return dict(got)


r = frame([(STOP, 0.9, 60, 60)], 10.0)            # close stop sign (4.7% of image)
assert r == {"stop_sign": True, "person": False, "reindeer": False}, r
r = frame([(STOP, 0.9, 20, 20)], 11.0)            # far stop sign (0.5%): ignored
assert r["stop_sign"] is False, r
r = frame([(STOP, 0.3, 60, 60)], 12.0)            # low score: ignored
assert r["stop_sign"] is False, r
r = frame([(PERSON, 0.8, 40, 100), (TEDDY, 0.5, 30, 30)], 13.0)
assert r == {"stop_sign": False, "person": True, "reindeer": True}, r
r = frame([(DOG, 0.9, 80, 80)], 14.0)             # dog is not Rudolph by default
assert r["reindeer"] is False, r
P._params["reindeer_classes"].value = ["teddy bear", "dog"]
r = frame([(DOG, 0.9, 80, 80)], 15.0)             # ...unless we say so
assert r["reindeer"] is True, r
r = frame([(STOP, 0.9, 60, 60)], 15.05)           # faster than max_rate_hz: frame skipped
assert r == {}, r
r = frame([], 16.0)                                # nothing seen: all False, still published
assert r == {"stop_sign": False, "person": False, "reindeer": False}, r
P._params["reindeer_classes"].value = ["teddy bear"]
P._params["show_all_classes"].value = True         # debug mode: other labels are shown, not used
r = frame([(DOG, 0.9, 80, 80)], 17.0)
assert r["reindeer"] is False, r
assert any("saw dog" in line for line in F.WORLD.logs), F.WORLD.logs[-3:]
print("perception logic: 9 checks passed")
