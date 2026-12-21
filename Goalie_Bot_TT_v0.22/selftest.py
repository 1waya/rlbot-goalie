"""Goalie_Bot_TT_v0.22 self-test, without Rocket League (2026-12-21, from V5's).

Run it with RLBotGUI's own Python (the one that runs the bots):
    $py = Get-ChildItem "$env:LOCALAPPDATA\\RLBotGUIX" -Filter python.exe -Recurse -Depth 2 | Select-Object -First 1
    & $py.FullName selftest.py

It loads the bot exactly as RLBotGUI does (rlbot's BaseAgent, numpy, the brain in model\\), feeds it 15 s of pretend
game packets (a kickoff nobody touches for 10 s, then play) and prints what happened. "SELFTEST OK" at the end means
v0.22 itself is fine and the trouble is in the launcher / game start; anything else prints the exact error to send Claude.
"""
import math
import os
import sys
import traceback
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
print(f"[selftest] Python {sys.version.split()[0]} at {sys.executable}")

try:
    import numpy
    print(f"[selftest] numpy {numpy.__version__}")
    import rlbot
    print(f"[selftest] rlbot found at {os.path.dirname(rlbot.__file__)}")
    import goalie_bot_tt_v0_22 as gb
    import tt_obs
    print("[selftest] the bot's code loads")
except Exception:
    traceback.print_exc()
    print("\n[selftest] FAILED while loading the code (above). Send this whole window to Claude.")
    sys.exit(1)

gb.LOG_MATCH = False          # no match log for a pretend game
gb.SHOW_TEXT = False          # no on-screen text (there is no game to draw in)


def V(x, y, z):
    return NS(x=x, y=y, z=z)


def car(team, x, y, yaw):
    return NS(physics=NS(location=V(x, y, 17), velocity=V(0, 0, 0), angular_velocity=V(0, 0, 0),
                         rotation=NS(pitch=0, yaw=yaw, roll=0)),
              boost=33.0, has_wheel_contact=True, is_super_sonic=False, team=team, is_demolished=False,
              jumped=False, double_jumped=False, name="car")


try:
    for team in (0, 1):
        me = car(team, 0, -4608 if team == 0 else 4608, math.pi / 2 if team == 0 else -math.pi / 2)
        other = car(1 - team, 0, 4608 if team == 0 else -4608, -math.pi / 2 if team == 0 else math.pi / 2)
        ball = NS(physics=NS(location=V(0, 0, 93), velocity=V(0, 0, 0), angular_velocity=V(0, 0, 0)),
                  latest_touch=NS(time_seconds=0.0, player_index=-1))
        gi = NS(seconds_elapsed=0.0, is_round_active=False, is_kickoff_pause=True, is_match_ended=False,
                game_time_remaining=300.0)
        cars = [me, other] if team == 0 else [other, me]
        pk = NS(num_cars=2, game_cars=cars, game_ball=ball, game_info=gi, teams=[NS(score=0), NS(score=0)],
                num_boost=34, game_boosts=[NS(is_active=True, timer=0.0) for _ in range(34)])
        bot = gb.GoalieBotTTv022("Goalie_Bot_TT_v0.22", team, cars.index(me))
        fi = NS(num_boosts=34, boost_pads=[NS(location=NS(x=x, y=y, z=73), is_full_boost=abs(x) > 3000)
                                           for x, y in tt_obs.BOOST_LOCATIONS])
        bot.get_field_info = lambda: fi
        bot.initialize_agent()
        modes = {}
        for tick in range(15 * 120):
            t = tick / 120
            gi.seconds_elapsed = t
            gi.is_round_active = t >= 3.0
            gi.is_kickoff_pause = t < 13.0
            bot.get_output(pk)
            modes.setdefault(bot.mode, []).append(t)
        k = modes.get("kickoff (scripted)", [])
        n = modes.get("Tim Thomas", [])
        print(f"[selftest] team {'blue' if team == 0 else 'orange'}: brain {bot.policy.obs_size} inputs, "
              f"scripted kickoff {min(k):.1f}-{max(k):.1f} s, the network from {min(n):.1f} s")
        assert bot.policy.obs_size == 92 and max(k) > 12.9 and min(n) >= 13.0
except Exception:
    traceback.print_exc()
    print("\n[selftest] FAILED while playing pretend packets (above). Send this whole window to Claude.")
    sys.exit(1)

# 2026-12-21: the jump bookkeeping. A jump pressed on the ground must count as the FIRST jump even when the game lifts
# the wheels by the next tick (the bug that kept Tim to 118 uu hops in Josh's games), and the handbrake flag must ramp.
try:
    from types import SimpleNamespace as C
    jt = tt_obs.JumpTracker()
    idle = C(jump=False, handbrake=False, pitch=0, yaw=0, roll=0)
    hop = C(jump=True, handbrake=True, pitch=1, yaw=0, roll=0)
    jt.update(0.0, True, False, False, False, idle)
    for k in range(1, 9):                          # one 8-tick jump decision; wheels up from the first tick
        jt.update(k / 120, False, True, False, False, hop)
    assert not jt.has_flipped and not jt.has_double_jumped and jt.is_jumping(8 / 120), "ground jump counted as a flip"
    assert abs(jt.handbrake - 7 * 5 / 120) < 1e-6, f"handbrake amount {jt.handbrake:.3f}"
    for k in range(9, 17):                         # let go in the air, then press again: now that IS the dodge
        jt.update(k / 120, False, True, False, False, idle)
    jt.update(17 / 120, False, True, False, False, C(jump=True, handbrake=True, pitch=-1, yaw=0, roll=0))
    assert jt.has_flipped, "a second press in the air should be a dodge"
    print("[selftest] jump bookkeeping: a ground jump stays a ground jump, the air press is the dodge, handbrake ramps")
except Exception:
    traceback.print_exc()
    print("\n[selftest] FAILED in the jump bookkeeping check (above). Send this whole window to Claude.")
    sys.exit(1)

print("\nSELFTEST OK: v0.22 loads and plays with RLBotGUI's Python. If the launcher still fails, the trouble is in the "
      "launcher / game start: send Claude the launcher's console text.")
