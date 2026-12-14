"""Goalie_Bot_TT_V5: Tim Thomas after Sparring v1 (s1b, 3,734,114,316 steps): the first brain that SEES the opponent,
in the real game through RLBotGUI (v4).

What it does each game tick (120/s):
  * every 8 ticks (like training: one decision lasts 8 ticks) it builds the training observation (tt_obs.py),
    asks the trained network for one of the 90 moves (tt_policy.py) and holds that move for the next 8 ticks;
  * Sparring brains (92 inputs) also get the opponent's 20 numbers (position, facing, speed, spin, boost...): the
    enemy closest to the ball. Older brains (72 inputs) still work: the bot builds whatever the brain was trained on;
  * kickoffs are scripted (training never had one): it drives back to its goal and stays there until the ball is
    touched. Fixed in V5: V4 counted its 6 s safety limit from the countdown, so if nobody touched the ball for a few
    seconds it handed over mid-kickoff and drove out of goal (4 of 26 restarts in Josh's V4 games);
  * it writes a match log (logs/match_<time>.jsonl, ~15 rows/s) with every goal against marked, and now the
    opponent's position too.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.utils.structures.game_data_struct import GameTickPacket

from tt_obs import JumpTracker, OpponentTracker, PadMapper, build_obs, pick_opponent, vec
from tt_policy import NumpyPolicy

HERE = Path(__file__).resolve().parent
POLICY_FILE = HERE / "model" / "Goalie_Bot_TT_V5.pt"   # any PPO_POLICY.pt from training works here (72 or 92 inputs)
DETERMINISTIC = True        # True = always the network's top move (like the exam); False = sample like training
KICKOFF = "retreat"         # "retreat" = scripted drive back to goal; "policy" = let the network play it
KICKOFF_MAX_S = 30.0        # safety only: counted from the moment cars can move (not the countdown); the ball touch
                            # normally ends the kickoff long before this
TICKS_PER_DECISION = 8
LOG_MATCH = True
SHOW_TEXT = True

# rlgym LookupTableAction (90 moves): throttle, steer, pitch, yaw, roll, jump, boost, handbrake
def make_lookup_table():
    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float32)


LOOKUP = make_lookup_table()


def to_controls(row) -> SimpleControllerState:
    c = SimpleControllerState()
    c.throttle, c.steer, c.pitch, c.yaw, c.roll = (float(v) for v in row[:5])
    c.jump, c.boost, c.handbrake = bool(row[5]), bool(row[6]), bool(row[7])
    return c


class GoalieBotTTV5(BaseAgent):
    def initialize_agent(self):
        self.policy = NumpyPolicy(POLICY_FILE)
        assert self.policy.obs_size in (72, 92) and self.policy.n_actions == len(LOOKUP), "policy file doesn't match"
        self.opp = OpponentTracker()
        self.jt = JumpTracker()
        self.pads = None
        self.controls = SimpleControllerState()
        self.action = None
        self.next_decision = -1.0
        self.kickoff_start = None
        self.mode = "start"
        self.rng = np.random.default_rng()
        self.goals_against = 0
        self.prev_scores = None
        self.log = None
        if LOG_MATCH:
            try:
                (HERE / "logs").mkdir(exist_ok=True)
                self.log_path = HERE / "logs" / f"match_{time.strftime('%Y%m%d_%H%M%S')}_{'blue' if self.team == 0 else 'orange'}.jsonl"
                self.log = open(self.log_path, "w", encoding="utf-8")
                self._log({"event": "start", "policy": str(POLICY_FILE), "team": self.team, "index": self.index,
                           "deterministic": DETERMINISTIC, "kickoff": KICKOFF, "inputs": self.policy.obs_size})
            except Exception as e:
                self.logger.warning(f"match log off: {e}")
                self.log = None
        self.logger.info(f"Goalie_Bot_TT_V5 ready: {POLICY_FILE.name} ({self.policy.obs_size} inputs: "
                         f"{'sees the opponent' if self.policy.obs_size == 92 else 'no opponent'}), team {self.team}, "
                         f"kickoff={KICKOFF}")

    # ------------------------------------------------------------------------------------------------
    def _log(self, row):
        if self.log is not None:
            try:
                self.log.write(json.dumps(row) + "\n")
            except Exception:
                self.log = None

    def retire(self):
        if self.log is not None:
            self._log({"event": "end", "goals_against": self.goals_against})
            self.log.close()
            self.log = None

    def _blue_frame(self, v):
        return v * (np.array([-1.0, -1.0, 1.0]) if self.team == 1 else 1.0)

    def _retreat(self, packet) -> SimpleControllerState:
        """Scripted kickoff: drive back in front of our goal and wait there."""
        car = packet.game_cars[self.index]
        p = self._blue_frame(vec(car.physics.location))
        yaw = car.physics.rotation.yaw + (math.pi if self.team == 1 else 0.0)
        target = np.array([0.0, -4750.0])
        d = target - p[:2]
        dist = float(np.linalg.norm(d))
        ang = math.atan2(d[1], d[0]) - yaw
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        c = SimpleControllerState()
        if dist < 350:
            fwd_speed = float(np.dot(self._blue_frame(vec(car.physics.velocity))[:2], [math.cos(yaw), math.sin(yaw)]))
            c.throttle = float(np.clip(-fwd_speed / 500.0, -1, 1))
            return c
        c.steer = float(np.clip(3.0 * ang, -1, 1))
        c.throttle = 1.0
        c.handbrake = abs(ang) > 1.7
        c.boost = abs(ang) < 0.3 and dist > 1500 and car.boost > 0
        return c

    def _in_kickoff(self, packet, t) -> bool:
        """True from the kickoff countdown until the ball is touched (RLBot's is_kickoff_pause ends at the touch).
        The safety limit only starts once the round is live (V4 started it during the countdown: bug)."""
        if KICKOFF != "retreat" or not packet.game_info.is_kickoff_pause:
            self.kickoff_start = None
            return False
        if not packet.game_info.is_round_active:          # the 3-2-1 countdown: cars can't move yet
            self.kickoff_start = None
            return True
        if self.kickoff_start is None:
            self.kickoff_start = t
        return t - self.kickoff_start < KICKOFF_MAX_S

    def _check_goals(self, packet, t):
        scores = (packet.teams[0].score, packet.teams[1].score)
        if self.prev_scores is not None and scores != self.prev_scores:
            against = scores[1 - self.team] > self.prev_scores[1 - self.team]
            if against:
                self.goals_against += 1
            self._log({"event": "goal", "t": t, "against": bool(against), "score": scores})
        self.prev_scores = scores

    def _opp_log(self, packet):
        j = pick_opponent(packet, self.index, self.team)
        if j is None:
            return {}
        c = packet.game_cars[j]
        return {"opp": [round(x, 1) for x in list(vec(c.physics.location)) + list(vec(c.physics.velocity))],
                "opp_boost": round(c.boost, 1)}

    # ------------------------------------------------------------------------------------------------
    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        t = float(packet.game_info.seconds_elapsed)
        if self.pads is None:
            self.pads = PadMapper(self.get_field_info())
        car = packet.game_cars[self.index]
        self._check_goals(packet, t)
        self.jt.update(t, bool(car.has_wheel_contact), car.jumped, car.double_jumped, car.is_demolished, self.controls)
        pad_t = self.pads.timers(packet)
        self.opp.update(packet, t)

        if not packet.game_info.is_round_active and not packet.game_info.is_kickoff_pause:
            self.mode = "waiting"                       # goal replay / countdown
            self.next_decision = -1.0
            self.controls = SimpleControllerState()
            return self.controls

        if self._in_kickoff(packet, t):
            self.mode = "kickoff (scripted)"
            self.controls = self._retreat(packet)
            self.next_decision = -1.0
        elif t >= self.next_decision - 1e-4:
            obs = build_obs(packet, self.index, self.team, self.jt, pad_t, t, self.controls,
                            n_inputs=self.policy.obs_size, opp=self.opp)
            self.action = self.policy.act(obs, deterministic=DETERMINISTIC, rng=self.rng)
            self.controls = to_controls(LOOKUP[self.action])
            self.next_decision = t + TICKS_PER_DECISION / 120.0
            self.mode = "Tim Thomas"
            ball = packet.game_ball.physics
            self._log({"t": round(t, 3), "a": self.action,
                       "ball": [round(x, 1) for x in list(vec(ball.location)) + list(vec(ball.velocity))],
                       "ball_w": [round(x, 3) for x in vec(ball.angular_velocity)],
                       "car": [round(x, 1) for x in list(vec(car.physics.location)) + list(vec(car.physics.velocity))],
                       "car_w": [round(x, 3) for x in vec(car.physics.angular_velocity)],
                       "rot": [round(car.physics.rotation.pitch, 4), round(car.physics.rotation.yaw, 4),
                               round(car.physics.rotation.roll, 4)],
                       "boost": round(car.boost, 1), "ground": bool(car.has_wheel_contact),
                       "jumped": bool(car.jumped), "dj": bool(car.double_jumped),
                       **self._opp_log(packet)})

        if SHOW_TEXT:
            self.renderer.begin_rendering()
            self.renderer.draw_string_2d(20, 20, 1, 1, f"Goalie_Bot_TT_V5: {self.mode}", self.renderer.white())
            if self.action is not None:
                self.renderer.draw_string_2d(20, 40, 1, 1, f"move {self.action}  goals against {self.goals_against}",
                                             self.renderer.white())
            self.renderer.end_rendering()
        return self.controls
