"""Control laws used by the navigator (no ROS imports).

1. Heading controller: turn in place toward a target angle (proportional control).
2. Trajectory tracking: differential-flatness controller for the unicycle model
   (same idea as the course's HW: treat (x, y) as flat outputs, compute the
   acceleration we want, then invert the unicycle model to get v and omega).
"""
import math
import typing as T

import numpy as np
from scipy.interpolate import splev


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def heading_control(theta: float, theta_goal: float, kp: float = 2.0) -> float:
    """omega = kp * (heading error), with the error wrapped to [-pi, pi]."""
    return kp * wrap_angle(theta_goal - theta)


class TrajectoryTracker:
    """Differential-flatness trajectory tracker.

    Robot model: x' = v cos(th), y' = v sin(th), th' = omega.
    Differentiating once more:
        [x'']   [cos th  -v sin th] [a    ]
        [y''] = [sin th   v cos th] [omega]
    We pick x'', y'' as "desired acceleration + PD correction", solve for (a, omega),
    then integrate a to get the velocity command v.
    """

    V_MIN = 1e-3  # avoid the singularity at v = 0 (matrix not invertible)

    def __init__(self, kpx: float = 2.0, kpy: float = 2.0, kdx: float = 2.0, kdy: float = 2.0,
                 v_max: float = 0.2) -> None:
        self.kpx, self.kpy, self.kdx, self.kdy = kpx, kpy, kdx, kdy
        self.v_max = v_max  # same limit the robot applies; stops the integrator winding up
        self.reset()

    def reset(self) -> None:
        self.v_prev = 0.0
        self.t_prev = None

    def compute(self, x: float, y: float, th: float, t: float,
                x_spline, y_spline) -> T.Tuple[float, float]:
        dt = 0.1 if self.t_prev is None else max(t - self.t_prev, 1e-3)

        x_d = float(splev(t, x_spline, der=0))
        y_d = float(splev(t, y_spline, der=0))
        xd_d = float(splev(t, x_spline, der=1))
        yd_d = float(splev(t, y_spline, der=1))
        xdd_d = float(splev(t, x_spline, der=2))
        ydd_d = float(splev(t, y_spline, der=2))

        v = max(self.v_prev, self.V_MIN)
        xd = v * math.cos(th)
        yd = v * math.sin(th)

        u1 = xdd_d + self.kpx * (x_d - x) + self.kdx * (xd_d - xd)
        u2 = ydd_d + self.kpy * (y_d - y) + self.kdy * (yd_d - yd)

        J = np.array([[math.cos(th), -v * math.sin(th)],
                      [math.sin(th), v * math.cos(th)]])
        a, om = np.linalg.solve(J, np.array([u1, u2]))

        v_cmd = float(np.clip(v + a * dt, -self.v_max, self.v_max))
        self.v_prev = v_cmd
        self.t_prev = t
        return float(v_cmd), float(om)
