"""Mission logic for "Saving Christmas" (no ROS imports, time is passed in).

States
  EXPLORE        drive to frontiers (traffic rules apply)
  SEARCH         map is complete but Rudolph not seen yet: visit places the camera has not
                 been close to (lidar sees much farther than the camera can recognise him)
  LOOK           at a search waypoint: turn in place once so the camera sees all around
  STOP_SIGN      stopped at a stop sign; stays at least ``stop_time`` seconds
  PEDESTRIAN     stopped until no person has been seen for ``pedestrian_clear_time`` s
  CELEBRATE      Rudolph found: print a banner and spin in place once
  RETURN_HOME    extra feature: drive Rudolph back to the start (traffic rules apply)
  DONE           mission over, robot stopped
  NO_TARGET      map explored and searched but Rudolph never seen, robot stopped

Priorities: reindeer > pedestrian > stop sign.
After a stop sign, signs are ignored for ``sign_cooldown`` seconds so the robot can
drive past the same sign instead of stopping again forever.

``update`` returns the command for the navigator: "go", "stop" or "spin".
"""
import math
import typing as T

EXPLORE = "EXPLORE"
SEARCH = "SEARCH"
LOOK = "LOOK"
STOP_SIGN = "STOP_SIGN"
PEDESTRIAN = "PEDESTRIAN"
CELEBRATE = "CELEBRATE"
RETURN_HOME = "RETURN_HOME"
DONE = "DONE"
NO_TARGET = "NO_TARGET"

MOVING_STATES = (EXPLORE, SEARCH, RETURN_HOME)

BANNER = (
    "\n"
    "**************************************************\n"
    "*   RUDOLPH FOUND!  Christmas is saved!          *\n"
    "**************************************************"
)


class Mission:
    def __init__(self,
                 stop_time: float = 6.0,
                 sign_cooldown: float = 10.0,
                 pedestrian_clear_time: float = 2.0,
                 spin_speed: float = 0.4,
                 spin_turns: float = 1.0,
                 return_home: bool = True,
                 search: bool = True) -> None:
        self.stop_time = stop_time
        self.sign_cooldown = sign_cooldown
        self.pedestrian_clear_time = pedestrian_clear_time
        self.celebrate_time = spin_turns * 2 * math.pi / max(spin_speed, 1e-3)
        self.return_home = return_home
        self.search = search
        self.found = False               # Rudolph already found?

        self.state = EXPLORE
        self.resume_state = EXPLORE      # where to go back to after a stop
        self.state_since = 0.0
        self.sign_ignored_until = -math.inf
        self.person_last_seen = -math.inf
        self.stop_count = 0
        self.log: T.List[str] = []       # human-readable events, newest last

    # ---- helpers ---------------------------------------------------------
    def _switch(self, new_state: str, now: float, msg: str) -> None:
        self.log.append(f"[t={now:7.1f}s] {self.state} -> {new_state}: {msg}")
        self.state = new_state
        self.state_since = now

    @property
    def moving(self) -> bool:
        return self.state in MOVING_STATES

    @property
    def finished(self) -> bool:
        return self.state in (DONE, NO_TARGET)

    # ---- events from the explorer -------------------------------------------
    def exploration_finished(self, now: float) -> None:
        if self.state == EXPLORE:
            if self.search:
                self._switch(SEARCH, now, "Finished exploring, Rudolph not seen yet: searching")
            else:
                self._switch(NO_TARGET, now, "Finished exploring, Rudolph not seen")

    def search_finished(self, now: float) -> None:
        if self.state == SEARCH:
            self._switch(NO_TARGET, now, "Searched everywhere, Rudolph not seen")

    def start_look(self, now: float) -> None:
        """Explorer reached a search waypoint: turn around once."""
        if self.state == SEARCH:
            self._switch(LOOK, now, "Looking around")

    def home_reached(self, now: float) -> None:
        if self.state == RETURN_HOME:
            self._switch(DONE, now, "Rudolph delivered back to the start. Mission complete!")

    def home_unreachable(self, now: float) -> None:
        """The planner keeps failing to find a way home (e.g. SLAM jumped and drew a wall
        across the street): stop here instead of retrying forever. Rudolph was already found."""
        if self.state == RETURN_HOME:
            self._switch(DONE, now, "No path home found, stopping here. Rudolph was found: mission complete!")

    # ---- main update ---------------------------------------------------------
    def update(self, now: float, stop_sign: bool, person: bool, reindeer: bool) -> str:
        if person:
            self.person_last_seen = now

        # 1) Rudolph (only matters while we are still looking for him)
        if reindeer and not self.found and not self.finished:
            self.found = True
            self._switch(CELEBRATE, now, BANNER)
            return "spin"

        if self.state == LOOK:
            if now - self.state_since >= self.celebrate_time:
                self._switch(SEARCH, now, "Done looking around")
                return "go"
            return "spin"

        if self.state == CELEBRATE:
            if now - self.state_since >= self.celebrate_time:
                if self.return_home:
                    self._switch(RETURN_HOME, now, "Bringing Rudolph back to the start")
                    self.resume_state = RETURN_HOME
                else:
                    self._switch(DONE, now, "Mission complete!")
                return self.update(now, stop_sign, False, False) if self.moving else "stop"
            return "spin"

        if self.finished:
            return "stop"

        # 2) pedestrian: wait until nobody has been seen for a while
        person_recent = (now - self.person_last_seen) < self.pedestrian_clear_time
        if self.state == PEDESTRIAN:
            if person_recent:
                return "stop"
            self._switch(self.resume_state, now, "Pedestrian has left, continuing")
            return "go"

        if self.state == STOP_SIGN:
            if now - self.state_since < self.stop_time:
                return "stop"
            # done stopping: ignore signs for a while so we can drive past this one
            self.sign_ignored_until = now + self.sign_cooldown
            if person_recent:
                self._switch(PEDESTRIAN, now, "Stop finished but a pedestrian is on the course")
                return "stop"
            self._switch(self.resume_state, now, f"Stopped {now - self.state_since:.1f}s, continuing")
            return "go"

        # moving states
        if person:
            self.resume_state = self.state
            self._switch(PEDESTRIAN, now, "Pedestrian detected, waiting")
            return "stop"
        if stop_sign and now >= self.sign_ignored_until:
            self.resume_state = self.state
            self.stop_count += 1
            self._switch(STOP_SIGN, now, f"Stop sign #{self.stop_count} detected, stopping")
            return "stop"
        return "go"
