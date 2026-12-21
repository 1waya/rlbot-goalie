"""Put Tim's newest best brain into this bot (2026-12-21).

    python update_brain.py                  # the autopilot's best (autopilot-v2b\\state.json, "best")
    python update_brain.py --checkpoint <folder with PPO_POLICY.pt>   # any other brain

Any Python works (RLBotGUI's or the training venv's): it only copies a file. It reads the training repo next to this
one (Documents\\rlgym-goalie-training), checks that the brain loads (92 inputs, 90 moves), copies its PPO_POLICY.pt over
model\\Goalie_Bot_TT_v0.22.pt and writes brain.txt, so you always know which Tim is playing.
Close RLBotGUI's match first (or press "Reload" on the bot afterwards): a running bot keeps the brain it started with.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent.parent / "rlgym-goalie-training"
STATE = TRAINING / "autopilot-v2b" / "state.json"
TARGET = HERE / "model" / "Goalie_Bot_TT_v0.22.pt"
NOTE = HERE / "brain.txt"

sys.path.insert(0, str(HERE))
from tt_policy import NumpyPolicy  # noqa: E402


def in_training(rel):
    """A path inside the training repo, written with \\ or /."""
    return TRAINING.joinpath(*[p for p in re.split(r"[\\/]", rel) if p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="a checkpoint folder (with PPO_POLICY.pt); default: the autopilot's best")
    args = ap.parse_args()

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_absolute():
            ckpt = in_training(args.checkpoint)
        why = "picked by hand"
    else:
        if not STATE.exists():
            sys.exit(f"[brain] can't find {STATE}. Use --checkpoint <folder>.")
        st = json.loads(STATE.read_text(encoding="utf-8"))
        b = st["best"]
        ckpt = in_training(b["ckpt"])
        why = (f"autopilot v2b best: round {b['round']}, AVERAGE {b['avg']:.0%}, Necto (v0.22 plays) {b['necto_b']:.0%}, "
               f"live attacker {b['spar']:.0%}, harder {b['hard']:.0%}")
    src = ckpt / "PPO_POLICY.pt"
    if not src.exists():
        sys.exit(f"[brain] no PPO_POLICY.pt in {ckpt}")

    pol = NumpyPolicy(src)                     # the bot's own loader: if this works, the bot can play it
    if pol.obs_size != 92 or pol.n_actions != 90:
        sys.exit(f"[brain] {src} has {pol.obs_size} inputs / {pol.n_actions} moves; v0.22 expects 92 / 90.")

    steps = ckpt.name
    old = NOTE.read_text(encoding="utf-8").splitlines()[0] if NOTE.exists() else "(none)"
    if TARGET.exists() and TARGET.read_bytes() == src.read_bytes():
        print(f"[brain] already in place: {int(steps):,} steps ({why}). Nothing to do.")
        return
    shutil.copyfile(src, TARGET)
    NOTE.write_text(f"brain: {int(steps):,} steps\nfrom: {ckpt}\nwhy: {why}\nput in: {time.strftime('%Y-%m-%d %H:%M')}\n",
                    encoding="utf-8")
    print(f"[brain] was: {old}")
    print(f"[brain] now: {int(steps):,} steps ({why})")
    print(f"[brain] copied {src} -> {TARGET}")


if __name__ == "__main__":
    main()
