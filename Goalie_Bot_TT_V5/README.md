# Goalie_Bot_TT_V5 (RLBotGUI / RLBot v4)

Tim Thomas **after Sparring v1 step 2** (s1b, 3,734,114,316 training steps,
`sparring\v1\checkpoints\s1b\s1b-rlgym-ppo-run-1797092801861433400\3734114316`, also `milestones\sparring-v1_s1b_3734114316`),
playing real Rocket League through RLBotGUI. Made 2026-12-12 from the V4 folder (first with the s1a brain; s1b put in
the same evening).

**The first Tim who sees his opponent.** Every brain before this one had 72 inputs (the ball, the boost pads and his own
car). Sparring brains have **92**: the same 72 plus the other car's 20 numbers (where it is, which way it faces, how
fast it goes, its spin, boost, on the ground or not). He trained against a scripted attacker car, so in a real game
the opponent he sees is you.

## Add him to RLBotGUI (once)
1. Open RLBotGUI.
2. **+ Add** → **Load folder** and choose `Documents\rlbot-goalie\Goalie_Bot_TT_V5`
   (or **+ Add → Existing bot (.cfg)** and pick `bot.cfg` in that folder).
3. **Goalie_Bot_TT_V5** shows up in the bot list. Drag him to a team.

Nothing to install: RLBotGUI's own Python already has numpy, which is all he needs.

## Matches to try
- **1v1 vs you** (the setup he trained for): Goalie_Bot_TT_V5 on one team, **Human** on the other. Normal boost first,
  then unlimited, like the V4 games, so the logs compare directly.
- **Two Tims vs you:** works. Each Tim sees **you** as his opponent (teammates are left out: he never trained with one).
- **vs two opponents:** he sees the one **closest to the ball**.
- With no opponent at all he sees a car parked in the other half, as in most of his training.

He works on either team (orange is mirrored so he always "sees" himself defending the blue goal, like in training).

## What's new since V4
| | V4 (d4d) | **V5 (s1b)** |
|---|---|---|
| Exam AVERAGE | 89% | **91%** (the best so far) |
| Sees the opponent | no (72 inputs) | **yes (92 inputs)** |
| Air shots / real high shots | – | **88% / 97%** (d5a: 78% / 90%) |
| Wall ladder | 60% | **65%** |
| vs the scripted attackers (invisible, Drills v5) | 82% stopped | **97%** |
| vs a live attacker car (Sparring) | – | **86%** stopped (loose balls 65 → 82%, counters 65 → 75%) |
| Getting back to a post after a clear | 57% | **72%** |
| **Kickoffs** | handed over after 6 s counted from the countdown: drove out of goal in 4 of 26 restarts | **stays home until the ball is touched** (the 30 s safety limit only starts once cars can move) |

## What to look for (V5 vs V4)
V4's real games (2026-12-10): 1 goal against in 4.8 min (normal boost); 16 in 9.4 min with unlimited boost, at least 6
of them with him out of the box (twice in your half); kickoff confusion; driving backwards near the ball.
- **Loose balls:** in training he learned to **hold his spot when he won't win the race** instead of charging. Does he
  still chase into your half, especially with unlimited boost?
- **Counters:** caught upfield, does he get back goal-side of you? (`summarize_logs.py` now prints **goal-side of the
  opponent %**.)
- **Kickoffs:** he should sit in goal until someone touches the ball. Take your time on a few kickoffs to test it.
- **Carried balls (dribbles):** the attacker he trained against shoots at the post away from him; you'll do more.

After the matches, run `python summarize_logs.py` here (RLBotGUI's Python) and send Claude the output.

## What's in this folder
| File | What it does |
|---|---|
| `bot.cfg`, `appearance.cfg` | name, description, look (Fennec) |
| `goalie_bot_tt_v5.py` | the bot: a decision every 8 ticks like training, scripted kickoff (fixed), on-screen text, match log (now with the opponent) |
| `tt_obs.py` | builds exactly the numbers he trained on (RLGym DefaultObs): 72, or 92 with the opponent, whichever the brain needs |
| `tt_policy.py` | runs the trained network with numpy (reads `PPO_POLICY.pt` directly, no torch needed) |
| `model\Goalie_Bot_TT_V5.pt` | his brain (a copy of the checkpoint above) |
| `logs\` | one `match_*.jsonl` per match: every decision, goals marked, the opponent's position |
| `summarize_logs.py` | per match: goals, good position %, time past midfield, **goal-side of the opponent %**, and the 3 s before each goal against (with the opponent's position) |

## Settings (top of `goalie_bot_tt_v5.py`)
- `KICKOFF = "retreat"` drives back to goal on kickoffs and waits for the touch; `"policy"` lets the network play them raw.
- `DETERMINISTIC = True` always picks his top move (like the exam); `False` samples like training (a bit wilder).
- `POLICY_FILE`: point it at any other `PPO_POLICY.pt` (72 or 92 inputs) to watch another Tim Thomas, or copy one over
  `model\Goalie_Bot_TT_V5.pt` (the s1a brain is in `milestones\sparring-v1_s1a_3586111239`).

## Checked before delivery (2026-12-12)
- **The 92 inputs match training exactly:** compared with RLGym's own DefaultObs (the file from the training venv) on
  400 random 1v1 states, blue and orange, either car order, sometimes with a teammate on the field: largest difference
  0.0000001.
- With no enemy: the parked car (y 4000, facing our goal). 72-input brains still get exactly their 72.
- The opponent's "boosting" (its boost went down in the last 0.1 s) and demolition timer (3 s) are rebuilt from the
  packet, as RLBot v4 doesn't report them.
- The whole bot on fake packets with the real s1a brain (and again with s1b) (92 inputs, 90 moves), both teams: through a 3 s countdown plus
  10 s with nobody touching the ball he stays on the scripted kickoff, and the network takes over at the touch.
