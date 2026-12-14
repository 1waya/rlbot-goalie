"""Quick look at a Goalie_Bot_TT match log folder (logs/*.jsonl).

    python summarize_logs.py            # every match: length, goals, good position, time upfield, goals against
                                        # (+ V5: how often he is goal-side of the opponent)

Uses RLBotGUI's Python or the training venv (needs numpy only). Positions are mirrored to the blue side for the
position numbers, like in training. "Good position" uses the same rule as the training exam (goalie_positioning.py):
goal-side of the ball, within 30 deg of the goal-ball line, at a sensible depth. It counts every moment of the match,
so it is lower than the exam's "no shot yet" number.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GOAL = np.array([0.0, -5120.0])


def position_ok(car, ball):
    car, ball = np.asarray(car[:2], float), np.asarray(ball[:2], float)
    if car[1] > ball[1] - 100:
        return False
    tb, tc = ball - GOAL, car - GOAL
    db, dc = np.linalg.norm(tb), np.linalg.norm(tc)
    lo = 0.25 * max(0.0, db - 3000.0)
    hi = min(max(0.8 * db - 300.0, 900.0), 3500.0)
    if dc < 200:
        return dc >= lo and abs(car[0]) < 892.755
    return lo <= dc <= hi and np.dot(tb, tc) / (db * dc) >= np.cos(np.radians(30))


files = sorted(glob.glob(os.path.join(HERE, "logs", "*.jsonl"))) if len(sys.argv) < 2 else sys.argv[1:]
total = {"min": 0.0, "ga": 0, "gf": 0}
for f in files:
    rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
    start = next((r for r in rows if r.get("event") == "start"), {})
    steps = [r for r in rows if "a" in r]
    goals = [r for r in rows if r.get("event") == "goal"]
    if not steps:
        continue
    team = start.get("team", 0)
    inv = np.array([-1.0, -1.0, 1.0]) if team == 1 else np.ones(3)
    car = np.array([s["car"][:3] for s in steps]) * inv
    ball = np.array([s["ball"][:3] for s in steps]) * inv
    good = np.mean([position_ok(c, b) for c, b in zip(car, ball)])
    upfield = np.mean(car[:, 1] > 200)
    opp = [(np.array(s["opp"][:3]) * inv, c) for s, c in zip(steps, car) if "opp" in s]
    goal_side = np.mean([c[1] < o[1] for o, c in opp]) if opp else None
    mins = len(steps) * 8 / 120 / 60
    ga, gf = sum(g["against"] for g in goals), sum(not g["against"] for g in goals)
    total["min"] += mins
    total["ga"] += ga
    total["gf"] += gf
    print(f"\n{os.path.basename(f)}: team {'orange' if team == 1 else 'blue'}, ~{mins:.1f} min of play, "
          f"goals against {ga}, goals for {gf}, good position {good:.0%}, past midfield (y > 200) {upfield:.0%}"
          + (f", goal-side of the opponent {goal_side:.0%}" if goal_side is not None else ""))
    for g in goals:
        if not g["against"]:
            continue
        before = [s for s in steps if g["t"] - 3.0 <= s["t"] <= g["t"]]
        print(f"  goal against at {g['t']:.1f} s; the 3 s before it:")
        for s in before[::5]:
            b, c = s["ball"], s["car"]
            print(f"    t={s['t']:7.2f}  ball ({b[0]:6.0f},{b[1]:6.0f},{b[2]:5.0f}) v=({b[3]:6.0f},{b[4]:6.0f},{b[5]:6.0f})"
                  f"  car ({c[0]:6.0f},{c[1]:6.0f},{c[2]:5.0f})  boost {s['boost']:3.0f}  move {s['a']}"
                  + (f"  opponent ({s['opp'][0]:6.0f},{s['opp'][1]:6.0f},{s['opp'][2]:5.0f})" if "opp" in s else ""))
if total["min"]:
    print(f"\nALL: {total['min']:.1f} min, goals against {total['ga']} ({total['ga'] / total['min'] * 5:.1f} per 5 min), "
          f"goals for {total['gf']}")
