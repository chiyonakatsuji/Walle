"""A tiny stand-in for ROS2 so the real nodes can run on a computer without ROS.

It installs fake ``rclpy``, message packages and ``asl_tb3_lib.tf_utils`` into
``sys.modules``. Topics are delivered instantly, timers run on a simulated clock.
Only the pieces our nodes and the course's BaseNavigator use are implemented.
This is for offline testing only; it is NOT used on the robot.
"""
import os
import sys
import types
import typing as T

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ASL_LIB = os.environ.get("ASL_TB3_LIB", "/tmp/src/asl-tb3-utils/asl_tb3_lib")


# ---------------------------------------------------------------- generic message
class Msg:
    _fields: T.Dict[str, T.Any] = {}

    def __init__(self, **kw):
        for k, v in self._fields.items():
            setattr(self, k, v() if callable(v) else v)
        for k, v in kw.items():
            setattr(self, k, v)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={getattr(self, k)!r}' for k in self._fields)})"


def msg_type(name, **fields):
    return type(name, (Msg,), {"_fields": fields})


Bool = msg_type("Bool", data=False)
String = msg_type("String", data="")
Vector3 = msg_type("Vector3", x=0.0, y=0.0, z=0.0)
Twist = msg_type("Twist", linear=Vector3, angular=Vector3)
Point = msg_type("Point", x=0.0, y=0.0, z=0.0)
Quaternion = msg_type("Quaternion", x=0.0, y=0.0, z=0.0, w=1.0)
Pose = msg_type("Pose", position=Point, orientation=Quaternion)
Header = msg_type("Header", frame_id="")
PoseStamped = msg_type("PoseStamped", header=Header, pose=Pose)
Path = msg_type("Path", header=Header, poses=list)
MapMetaData = msg_type("MapMetaData", resolution=0.05, width=0, height=0, origin=Pose)
OccupancyGrid = msg_type("OccupancyGrid", header=Header, info=MapMetaData, data=list)
TurtleBotState = msg_type("TurtleBotState", x=0.0, y=0.0, theta=0.0)
TurtleBotControl = msg_type("TurtleBotControl", v=0.0, omega=0.0)
Image = msg_type("Image")
CompressedImage = msg_type("CompressedImage")


# ---------------------------------------------------------------- time
class Duration:
    def __init__(self, seconds: float = 0.0, nanoseconds: int = 0):
        self.nanoseconds = int(nanoseconds + seconds * 1e9)

    def __lt__(self, o): return self.nanoseconds < o.nanoseconds
    def __gt__(self, o): return self.nanoseconds > o.nanoseconds
    def __le__(self, o): return self.nanoseconds <= o.nanoseconds
    def __ge__(self, o): return self.nanoseconds >= o.nanoseconds


class Time:
    def __init__(self, nanoseconds: int = 0):
        self.nanoseconds = int(nanoseconds)

    def __sub__(self, o):
        if isinstance(o, Time):
            return Duration(nanoseconds=self.nanoseconds - o.nanoseconds)
        return Time(self.nanoseconds - o.nanoseconds)


class World:
    """Global bus + clock shared by every fake node."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = 0.0
        self.subs: T.Dict[str, list] = {}
        self.timers: T.List["Timer"] = []
        self.logs: T.List[str] = []
        self.param_overrides: T.Dict[str, dict] = {}

    def publish(self, topic, msg):
        for cb in list(self.subs.get(topic, [])):
            cb(msg)

    def advance(self, dt):
        """Move the clock forward by dt and fire every timer that is due."""
        t_end = self.t + dt
        while True:
            due = [tm for tm in self.timers if tm.next <= t_end + 1e-9]
            if not due:
                break
            tm = min(due, key=lambda x: x.next)
            self.t = max(self.t, tm.next)
            tm.next += tm.period
            tm.cb()
        self.t = t_end


WORLD = World()


class Timer:
    def __init__(self, period, cb):
        self.period, self.cb, self.next = period, cb, WORLD.t + period


class Clock:
    def now(self):
        return Time(round(WORLD.t * 1e9))


class Param:
    def __init__(self, value):
        self.value = value


class Logger:
    def __init__(self, name):
        self.name = name

    def _log(self, lvl, msg):
        WORLD.logs.append(f"[{WORLD.t:7.2f}] [{lvl}] [{self.name}] {msg}")

    def info(self, m, **kw): self._log("INFO", m)
    def warn(self, m, **kw): self._log("WARN", m)
    warning = warn
    def error(self, m): self._log("ERROR", m)
    def debug(self, m): pass


class Publisher:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        WORLD.publish(self.topic, msg)


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self._logger = Logger(name)
        self._clock = Clock()

    def get_name(self): return self._name
    def get_logger(self): return self._logger
    def get_clock(self): return self._clock

    def declare_parameter(self, name, value=None):
        value = WORLD.param_overrides.get(self._name, {}).get(name, value)
        self._params[name] = Param(value)
        return self._params[name]

    def get_parameter(self, name):
        return self._params[name]

    def create_subscription(self, _type, topic, cb, _qos):
        WORLD.subs.setdefault(topic, []).append(cb)

    def create_publisher(self, _type, topic, _qos):
        return Publisher(topic)

    def create_timer(self, period, cb):
        tm = Timer(period, cb)
        WORLD.timers.append(tm)
        return tm

    def destroy_node(self):
        pass


def install():
    """Put the fakes into sys.modules and make our package + the course lib importable."""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    mod("rclpy", init=lambda *a, **k: None, shutdown=lambda *a, **k: None, spin=lambda n: None)
    mod("rclpy.node", Node=Node)
    mod("rclpy.duration", Duration=Duration)
    mod("rclpy.time", Time=Time)
    mod("std_msgs"); mod("std_msgs.msg", Bool=Bool, String=String, Header=Header)
    mod("geometry_msgs"); mod("geometry_msgs.msg", Twist=Twist, PoseStamped=PoseStamped,
                              Pose=Pose, Point=Point)
    mod("nav_msgs"); mod("nav_msgs.msg", OccupancyGrid=OccupancyGrid, Path=Path)
    mod("sensor_msgs"); mod("sensor_msgs.msg", Image=Image, CompressedImage=CompressedImage)
    mod("asl_tb3_msgs"); mod("asl_tb3_msgs.msg", TurtleBotState=TurtleBotState,
                             TurtleBotControl=TurtleBotControl)
    # tf_utils imports tf2 stuff we don't have; BaseController only imports one name from it
    mod("asl_tb3_lib.tf_utils", transform_to_state=lambda *a, **k: None)
    for p in (PKG, ASL_LIB):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_script(name):
    """Import scripts/<name>.py as a module."""
    import importlib.util
    path = os.path.join(PKG, "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
