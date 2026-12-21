# Goalie_Bot_TT_v0.22 (RLBotGUI / RLBot v4)

Tim Thomas **after Sparring v0.22** (Necto long plays), playing real Rocket League through RLBotGUI. Made 2026-12-21
from the V5 folder. The first in-game Tim named after his training version (V5 would have been "V6").

**Brain:** whatever `brain.txt` says. At delivery it is the round-5 best,
`sparring\v2\checkpoints\s2br\s2br-rlgym-ppo-run-1797787253670950200\4694433898` (4,694,433,898 steps), also in
`milestones\sparring-v2b_s2b-round5_4694433898`.

## After a training run: put the newest best brain in
```powershell
cd $HOME\Documents\rlbot-goalie\Goalie_Bot_TT_v0.22
python update_brain.py
```
It reads the autopilot's "best" from `rlgym-goalie-training\autopilot-v2b\state.json`, checks that the brain loads
(92 inputs, 90 moves), copies it into `model\Goalie_Bot_TT_v0.22.pt` and updates `brain.txt`. If the newest round was
set aside, the best is still the older one and it says "already in place". Any Python works (it only copies a file;
the training venv's is fine). Do it with no match running: a bot keeps the brain it started with.
To try any other brain: `python update_brain.py --checkpoint <checkpoint folder>`.

## Add him to RLBotGUI (once)
1. Open RLBotGUI.
2. **+ Add** → **Load folder** and choose `Documents\rlbot-goalie\Goalie_Bot_TT_v0.22`
   (or **+ Add → Existing bot (.cfg)** and pick `bot.cfg` in that folder).
3. **Goalie_Bot_TT_v0.22** shows up in the bot list. Drag him to a team.

Nothing to install: RLBotGUI's own Python already has numpy, which is all he needs.
If he doesn't start, run the self-test with RLBotGUI's Python and send Claude the window:
```powershell
$py = Get-ChildItem "$env:LOCALAPPDATA\RLBotGUIX" -Filter python.exe -Recurse -Depth 2 | Select-Object -First 1
& $py.FullName selftest.py
```

## Matches to try
- **1v1 vs you** (what he trained for): normal boost first, then unlimited, like the V4 / V5 games, so the logs compare.
- **vs Necto in RLBotGUI**, if the bot pack has it again: his sparring partner, but in the real game. (The pack folder
  was empty on 2026-12-14; re-download the pack in RLBotGUI first.)
- **Two Tims vs you:** works. Each sees **you** as his opponent (teammates are left out).

He works on either team (orange is mirrored so he always "sees" himself defending the blue goal, like in training).

## What's new since V5
| | V5 (s1b, 3.73B) | **v0.22 (round 5, 4.69B)** |
|---|---|---|
| Exam AVERAGE | 91% | **94%** |
| Opponent in training | scripted attacker | **Necto** (~Diamond, 2022 RLBot champion) + the scripted attacker |
| vs Necto, long plays (a won-back ball is a new attack, up to 15 s) | 40%* | **62%** stopped |
| Necto dribbling with the ball on its roof (flick defense) | 19%* | **62%** |
| vs the scripted attacker, live / harder | 86% / – | 90% / 88% |
| Wall ladder | 65% | 89% |
| Getting back to a post after a clear | 72% | 70% |
| Time at 0–10 boost in Necto plays | – | ~70% (not fixed yet) |
*the v0.21 best, the first bot measured this way.

## What to look for (please note it for Claude)
- **Patience on dribbles:** does he wait for your flick instead of diving in?
- **Second shots:** after a save, when you win it back, is he ready again (that's what the long plays trained)?
- **Boost:** still the open problem. How often is he empty, and where does he spend it (chasing at top speed, boosting
  away from the play, ...)? This is the next thing to fix.
- **Getting home:** after a clear, does he drive back slowly on the ground? (The exam shows it; real games will too.)
- **Kickoffs:** he should sit in goal until someone touches the ball.

After the matches, run `python summarize_logs.py` here and send Claude the output.

## What's in this folder
| File | What it does |
|---|---|
| `bot.cfg`, `appearance.cfg` | name, description, look (Fennec) |
| `goalie_bot_tt_v0_22.py` | the bot (same driving code as V5): a decision every 8 ticks like training, scripted kickoff, on-screen text, match log |
| `tt_obs.py` | builds exactly the 92 numbers he trained on (RLGym DefaultObs + the opponent) |
| `tt_policy.py` | runs the network with numpy (reads `PPO_POLICY.pt` directly, no torch) |
| `model\Goalie_Bot_TT_v0.22.pt` | his brain (a copy of a training checkpoint) |
| `brain.txt` | which brain that is, and when it was put in |
| `update_brain.py` | puts the autopilot's best brain in (above) |
| `selftest.py` | loads and plays him on pretend packets, without Rocket League |
| `logs\`, `summarize_logs.py` | one `match_*.jsonl` per match, and the per-match summary (goals, position, goal-side of you, the 3 s before each goal against) |

## Settings (top of `goalie_bot_tt_v0_22.py`)
- `KICKOFF = "retreat"` drives back to goal on kickoffs and waits for the touch; `"policy"` lets the network play them.
- `DETERMINISTIC = True` always picks his top move (like the exam); `False` samples like training (a bit wilder).

## Checked before delivery (2026-12-21)
- `update_brain.py` on a copy of the PC's folders: finds the round-5 best in `state.json`, loads it (92 / 90), copies
  it byte for byte, writes `brain.txt`; run again it says "already in place".
- `selftest.py` with the round-5 brain, both teams: 92 inputs, scripted kickoff through a 3 s countdown + 10 s with
  nobody touching the ball, the network from the touch on. (Run with a stand-in for RLBot's library; the driving code
  is V5's, unchanged apart from the names.)
