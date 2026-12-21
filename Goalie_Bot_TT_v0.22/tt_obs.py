"""Builds EXACTLY the observation Tim Thomas trained on (RLGym v2 DefaultObs) from an RLBot v4 packet.

Training setup (goalie_env.py): DefaultObs(zero_padding=None, pos_coef=[1/4096, 1/6000, 1/2044], ang_coef=1/pi,
lin_vel_coef=1/2300, ang_vel_coef=1/5.5, boost_coef=1/100, pad_timer_coef=1/10). Order:
  ball pos(3) vel(3) angvel(3) | 34 boost pad timers | 9 jump/flip flags | own car: pos(3) forward(3) up(3)
  vel(3) angvel(3) boost, demo timer, on_ground, is_boosting, is_supersonic        (72 numbers: Bootstraps / Drills)
  | ONE opponent car, the same 20 numbers, in Tim's frame                          (92 numbers: Sparring brains)
Sparring trained 1 vs 1 (no teammate), so only one enemy goes in: the one closest to the ball (in a 1v1, the
opponent). Teammates are left out. With no enemy at all, a car parked in the other half (as in every non-sparring
training episode) goes in instead.
Orange: everything is turned 180 deg (x, y negated; pads reversed), the same as RLGym's "inverted" state, so the bot
always sees itself defending the blue goal (y = -5120), as in training.

RLBot v4 doesn't report a few of RocketSim's jump/flip values, so they are tracked here from the bot's own inputs
(the bot is the only one controlling its car): is_holding_jump, is_jumping, has_flipped, flip time, air time, and the
handbrake amount.

Fixed 2026-12-21 (Josh's v0.22 games: "did NOT jump, any ball above his head"; "backflipped whenever out of boost"):
  * a jump pressed ON THE GROUND was recorded as a second jump / flip when the game had already lifted the wheels by
    the next tick (the real game does, RocketSim doesn't). From then on Tim's inputs said "flip used", so he let go of
    jump after one decision: a 118 uu hop at most, and with nose-up held the car tipped backwards. It happened after
    100% of his ground jumps in the two games. Now a press counts as a ground jump when the car was on the ground at
    the tick the press began.
  * the 2nd flag is RocketSim's handbrake AMOUNT (rises 5/s, falls 2/s), not the button (0/1). Now rebuilt the same way.
"""
import math

import numpy as np

POS_COEF = np.array([1 / 4096, 1 / 6000, 1 / 2044], dtype=np.float32)
LIN_VEL_COEF = 1 / 2300
ANG_VEL_COEF = 1 / 5.5
PAD_TIMER_COEF = 1 / 10
BOOST_COEF = 1 / 100
INV = np.array([-1.0, -1.0, 1.0])
DOUBLEJUMP_MAX_DELAY = 1.25
FLIP_TORQUE_TIME = 0.65
JUMP_MAX_TIME = 0.2
HANDBRAKE_RISE = 5.0        # RocketSim POWERSLIDE_RISE_RATE (per second)
HANDBRAKE_FALL = 2.0        # RocketSim POWERSLIDE_FALL_RATE

# RocketSim / RLGym pad order (rlgym common_values.BOOST_LOCATIONS)
BOOST_LOCATIONS = np.array([
    (0.0, -4240.0), (-1792.0, -4184.0), (1792.0, -4184.0), (-3072.0, -4096.0), (3072.0, -4096.0),
    (-940.0, -3308.0), (940.0, -3308.0), (0.0, -2816.0), (-3584.0, -2484.0), (3584.0, -2484.0),
    (-1788.0, -2300.0), (1788.0, -2300.0), (-2048.0, -1036.0), (0.0, -1024.0), (2048.0, -1036.0),
    (-3584.0, 0.0), (-1024.0, 0.0), (1024.0, 0.0), (3584.0, 0.0), (-2048.0, 1036.0), (0.0, 1024.0),
    (2048.0, 1036.0), (-1788.0, 2300.0), (1788.0, 2300.0), (-3584.0, 2484.0), (3584.0, 2484.0),
    (0.0, 2816.0), (-940.0, 3310.0), (940.0, 3308.0), (-3072.0, 4096.0), (3072.0, 4096.0),
    (-1792.0, 4184.0), (1792.0, 4184.0), (0.0, 4240.0)])


def vec(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=np.float64)


def euler_to_rotation(pitch, yaw, roll) -> np.ndarray:
    """Same formula as rlgym.rocket_league.math.euler_to_rotation (columns: forward, left, up)."""
    cp, cy, cr = math.cos(pitch), math.cos(yaw), math.cos(roll)
    sp, sy, sr = math.sin(pitch), math.sin(yaw), math.sin(roll)
    m = np.empty((3, 3))
    m[0, 0], m[1, 0], m[2, 0] = cp * cy, cp * sy, sp
    m[0, 1], m[1, 1], m[2, 1] = cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr
    m[0, 2], m[1, 2], m[2, 2] = -cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr
    return m


class JumpTracker:
    """RocketSim's jump/flip bookkeeping, rebuilt from the packet + the bot's own last inputs."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_jump = False
        self.jump_start = None      # time the first jump was pressed on the ground
        self.jump_end = None        # time the first jump stopped pushing
        self.has_flipped = False
        self.has_double_jumped = False
        self.flip_start = None
        self.demo_start = None
        self.prev_ground = True     # wheel contact at the previous update (the tick the current inputs began)
        self.handbrake = 0.0        # RocketSim's handbrake amount (0..1)
        self._hb_prev = False       # the handbrake input of the previous update (RocketSim applies it one tick late)

    def update(self, t, on_ground, jumped_flag, double_jumped_flag, demolished, controls):
        jump = bool(controls.jump)
        rate = HANDBRAKE_RISE if self._hb_prev else -HANDBRAKE_FALL
        self.handbrake = min(1.0, max(0.0, self.handbrake + rate / 120.0))
        self._hb_prev = bool(controls.handbrake)
        contact = on_ground
        if jump and not self.prev_jump and self.prev_ground and not on_ground:
            on_ground = True        # pressed on the ground: the real game lifted the wheels within the first tick
        self.prev_ground = contact
        if demolished:
            self.demo_start = self.demo_start if self.demo_start is not None else t
        else:
            self.demo_start = None
        if on_ground and not jump:
            self.jump_start = self.jump_end = None
            self.has_flipped = self.has_double_jumped = False
            self.flip_start = None
        pressed = jump and not self.prev_jump
        if pressed and on_ground:
            self.jump_start, self.jump_end = t, None
        elif pressed and not on_ground and not (self.has_flipped or self.has_double_jumped) \
                and self.air_time(t) < DOUBLEJUMP_MAX_DELAY:
            if abs(controls.pitch) + abs(controls.yaw) + abs(controls.roll) > 0.5:
                self.has_flipped, self.flip_start = True, t       # dodge
            else:
                self.has_double_jumped = True
        if self.jump_start is not None and self.jump_end is None and \
                (not jump or t - self.jump_start >= JUMP_MAX_TIME):
            self.jump_end = t
        self.has_double_jumped = self.has_double_jumped or (bool(double_jumped_flag) and not self.has_flipped)
        self.prev_jump = jump
        self.has_jumped = bool(jumped_flag) or self.jump_start is not None

    def is_jumping(self, t):
        return self.jump_start is not None and self.jump_end is None

    def air_time(self, t):
        """Time since the first jump ended (RocketSim air_time_since_jump); 0 on the ground / before it ends."""
        return 0.0 if self.jump_end is None else max(0.0, t - self.jump_end)

    def flip_time(self, t):
        return FLIP_TORQUE_TIME if self.flip_start is None else t - self.flip_start

    def demo_timer(self, t):
        return 0.0 if self.demo_start is None else max(0.0, 3.0 - (t - self.demo_start))


class PadMapper:
    """RLBot pad i -> RLGym pad index; RLBot's timer -> RocketSim cooldown (seconds until it is back)."""

    def __init__(self, field_info):
        self.map = []
        self.full = []
        for i in range(field_info.num_boosts):
            p = field_info.boost_pads[i]
            loc = np.array([p.location.x, p.location.y])
            self.map.append(int(np.argmin(np.linalg.norm(BOOST_LOCATIONS - loc, axis=1))))
            self.full.append(bool(p.is_full_boost))
        self.prev = [0.0] * len(self.map)
        self.counts_up = None        # v4 timer direction, learned from the first pad that changes

    def timers(self, packet) -> np.ndarray:
        out = np.zeros(34, dtype=np.float32)
        for i, j in enumerate(self.map):
            if i >= packet.num_boost:
                break
            b = packet.game_boosts[i]
            respawn = 10.0 if self.full[i] else 4.0
            if b.is_active:
                cd = 0.0
            else:
                tm = float(b.timer)
                if self.counts_up is None and 0 < self.prev[i] != tm:
                    self.counts_up = tm > self.prev[i]
                cd = (respawn - tm) if (self.counts_up is None or self.counts_up) else tm
                cd = float(np.clip(cd, 0.0, respawn))
            self.prev[i] = float(b.timer)
            out[j] = cd
        return out


class OpponentTracker:
    """What RLBot v4 doesn't report for other cars: is it boosting (its boost went down in the last ~0.1 s, as
    RocketSim's is_boosting = boost_active_time > 0) and the demo respawn timer (3 s from the demolition)."""

    def __init__(self):
        self.prev_boost = {}
        self.last_drop = {}
        self.demo_start = {}

    def update(self, packet, t):
        for i in range(packet.num_cars):
            c = packet.game_cars[i]
            b = float(c.boost)
            if i in self.prev_boost and b < self.prev_boost[i] - 1e-3:
                self.last_drop[i] = t
            self.prev_boost[i] = b
            if c.is_demolished:
                self.demo_start.setdefault(i, t)
            else:
                self.demo_start.pop(i, None)

    def is_boosting(self, i, t) -> bool:
        return i in self.last_drop and t - self.last_drop[i] < 0.1

    def demo_timer(self, i, t) -> float:
        return 0.0 if i not in self.demo_start else max(0.0, 3.0 - (t - self.demo_start[i]))


def pick_opponent(packet, index, team):
    """The enemy closest to the ball, or None (no enemy on the field)."""
    ball = vec(packet.game_ball.physics.location)
    best, best_d = None, 1e18
    for i in range(packet.num_cars):
        c = packet.game_cars[i]
        if i == index or c.team == team:
            continue
        d = float(np.linalg.norm(vec(c.physics.location) - ball))
        if d < best_d:
            best, best_d = i, d
    return best


PARKED = np.concatenate([np.array([0.0, 4000.0, 17.0]) * POS_COEF, [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], np.zeros(6),
                         [33.3 * BOOST_COEF, 0.0, 1, 0, 0]]).astype(np.float64)   # in Tim's frame: their half, facing us


def car_obs(c, team, demo_timer, is_boosting) -> np.ndarray:
    """DefaultObs._generate_car_obs for any car, seen from Tim's side (orange Tim: everything turned 180 deg)."""
    inv = INV if team == 1 else np.ones(3)
    rot = euler_to_rotation(c.physics.rotation.pitch, c.physics.rotation.yaw, c.physics.rotation.roll)
    if team == 1:
        rot = rot * np.array([[-1, -1, -1], [-1, -1, -1], [1, 1, 1]])
    pos, vel, ang = vec(c.physics.location) * inv, vec(c.physics.velocity) * inv, vec(c.physics.angular_velocity) * inv
    return np.concatenate([pos * POS_COEF, rot[:, 0], rot[:, 2], vel * LIN_VEL_COEF, ang * ANG_VEL_COEF,
                           [c.boost * BOOST_COEF, demo_timer, int(bool(c.has_wheel_contact)), int(bool(is_boosting)),
                            int(bool(c.is_super_sonic))]])


def build_obs(packet, index, team, jt: JumpTracker, pads: np.ndarray, t, last_controls, n_inputs=72,
              opp: "OpponentTracker" = None) -> np.ndarray:
    car = packet.game_cars[index]
    ball = packet.game_ball.physics
    inv = INV if team == 1 else np.ones(3)

    b_pos, b_vel, b_ang = vec(ball.location) * inv, vec(ball.velocity) * inv, vec(ball.angular_velocity) * inv
    pad_t = pads[::-1] if team == 1 else pads

    on_ground = bool(car.has_wheel_contact)
    has_flip = (not jt.has_double_jumped) and (not jt.has_flipped) and jt.air_time(t) < DOUBLEJUMP_MAX_DELAY
    holding = bool(last_controls.jump)
    flags = [holding,
             jt.handbrake,
             jt.has_jumped,
             jt.is_jumping(t),
             jt.has_flipped,
             jt.has_flipped and jt.flip_time(t) < FLIP_TORQUE_TIME,
             jt.has_double_jumped,
             (not on_ground) and (not holding) and has_flip,
             jt.air_time(t)]

    is_boosting = bool(last_controls.boost) and car.boost > 0
    own = car_obs(car, team, jt.demo_timer(t), is_boosting)
    parts = [b_pos * POS_COEF, b_vel * LIN_VEL_COEF, b_ang * ANG_VEL_COEF, pad_t * PAD_TIMER_COEF,
             np.array(flags, dtype=np.float64), own]
    if n_inputs == 92:                                    # a Sparring brain: + one opponent
        j = pick_opponent(packet, index, team)
        if j is None:
            parts.append(PARKED)
        else:
            parts.append(car_obs(packet.game_cars[j], team, opp.demo_timer(j, t) if opp else 0.0,
                                 opp.is_boosting(j, t) if opp else False))
    elif n_inputs != 72:
        raise ValueError(f"this bot builds 72 or 92 inputs, the brain wants {n_inputs}")
    return np.concatenate(parts).astype(np.float32)
