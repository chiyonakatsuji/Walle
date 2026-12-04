#!/usr/bin/env python3
"""Fake camera for the Gazebo test (Gazebo world has no camera): publishes /detector/* Bools
from the robot pose (/state, map frame) and object positions given in the map frame.
usage: fake_camera.py '{"stop_signs": [[x,y]], "person": [x,y,leave_after], "reindeer": [x,y]}'"""
import json, math, sys
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from asl_tb3_msgs.msg import TurtleBotState

class Cam(Node):
    def __init__(self, sc):
        super().__init__("fake_camera")
        self.sc, self.s, self.first = sc, None, None
        self.create_subscription(TurtleBotState, "/state", lambda m: setattr(self, "s", m), 10)
        self.pubs = {k: self.create_publisher(Bool, f"/detector/{k}", 10) for k in ("stop_sign", "person", "reindeer")}
        self.create_timer(0.2, self.tick)
    def vis(self, xy, rng):
        dx, dy = xy[0] - self.s.x, xy[1] - self.s.y
        if math.hypot(dx, dy) > rng: return False
        b = math.atan2(dy, dx) - self.s.theta
        return abs(math.atan2(math.sin(b), math.cos(b))) < math.radians(31)
    def tick(self):
        if self.s is None: return
        now = self.get_clock().now().nanoseconds * 1e-9
        sign = any(self.vis(p, 0.6) for p in self.sc.get("stop_signs", []))
        person = False
        if "person" in self.sc:
            x, y, leave = self.sc["person"]
            gone = self.first is not None and now > self.first + leave
            if not gone and self.vis((x, y), 1.0):
                person = True
                if self.first is None: self.first = now
        rd = "reindeer" in self.sc and self.vis(self.sc["reindeer"], 0.8)
        for k, v in (("stop_sign", sign), ("person", person), ("reindeer", rd)):
            self.pubs[k].publish(Bool(data=v))

rclpy.init(); n = Cam(json.loads(sys.argv[1])); rclpy.spin(n)
