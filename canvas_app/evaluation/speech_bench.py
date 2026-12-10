"""Voice understanding benchmark: does the system get what people MEAN, how fast, and how safely?

    .venv\\Scripts\\python -m canvas_app.evaluation.speech_bench                  # all configs
    .venv\\Scripts\\python -m canvas_app.evaluation.speech_bench --models qwen3.5:4b --repeat 1

~110 utterances (text, as Whisper would deliver them) in groups: plain commands, free phrasing,
pointing words, commands without a part, corrections/negation, questions, chit-chat, likely
mis-hearings. Each is scored against the intended meaning:
  correct    right command AND right part ('pointed' when the hand should decide)
  dangerous  the system would do something WRONG (wrong command, wrong part, or a command
             from chit-chat/questions). Asking back or doing nothing is safe, not dangerous.
Configs: keywords only; LLM for everything; hybrid (keyword fast path, LLM otherwise) per model.
Results: results/speech/speech_bench.json + a printed table.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from canvas_app.speech.asr import Transcript, Word

PROJECT_ROOT = Path(__file__).resolve().parents[2]
P = "pointed"

# (utterance, expected command or None, expected part id / "pointed" / None, kind, group)
CASES: List[Tuple[str, Optional[str], Optional[str], str, str]] = [
    # --- plain commands with a named part
    ("inspect blade 7", "inspect", "blade_7", "command", "plain"),
    ("inspect fan blade seven", "inspect", "blade_7", "command", "plain"),
    ("remove blade 7", "remove", "blade_7", "command", "plain"),
    ("tighten bolt 4", "tighten", "bolt_4", "command", "plain"),
    ("tighten fan case bolt four", "tighten", "bolt_4", "command", "plain"),
    ("mark egt probe 2", "mark", "egt_2", "command", "plain"),
    ("replace blade 7", "replace", "blade_7", "command", "plain"),
    ("check the exhaust cone", "inspect", "exhaust", "command", "plain"),
    ("inspect the combustor", "inspect", "combustor", "command", "plain"),
    ("flag connector 3", "mark", "conn_3", "command", "plain"),
    ("examine the spinner", "inspect", "spinner", "command", "plain"),
    ("torque bolt 9", "tighten", "bolt_9", "command", "plain"),
    ("remove blade 17", "remove", "blade_17", "command", "plain"),
    ("inspect vibration sensor 2", "inspect", "vib_2", "command", "plain"),
    ("mark the hp turbine", "mark", "hpt", "command", "plain"),
    ("inspect hp compressor stage 2", "inspect", "hpc_2", "command", "plain"),
    # --- free phrasing (what the LLM is for)
    ("take a closer look at the seventh blade", "inspect", "blade_7", "command", "free"),
    ("could you pull out blade number seven for me", "remove", "blade_7", "command", "free"),
    ("let's get rid of that cracked blade seven", "remove", "blade_7", "command", "free"),
    ("give bolt four a proper torque", "tighten", "bolt_4", "command", "free"),
    ("I want to swap blade seven for a new one", "replace", "blade_7", "command", "free"),
    ("put a new blade in where seven was", "replace", "blade_7", "command", "free"),
    ("flag the second temperature probe for the report", "mark", "egt_2", "command", "free"),
    ("show me what's going on with the third probe", "inspect", "egt_3", "command", "free"),
    ("let me see the nose cone up close", "inspect", "spinner", "command", "free"),
    ("note a finding on the intake", "mark", "inlet_cowl", "command", "free"),
    ("can you zoom in on the low pressure turbine", "inspect", "lpt", "command", "free"),
    ("secure plug number five", "tighten", "conn_5", "command", "free"),
    ("that fourth bolt on the fan case needs tightening", "tighten", "bolt_4", "command", "free"),
    ("pop blade seven out", "remove", "blade_7", "command", "free"),
    ("highlight the booster compressor", "mark", "booster", "command", "free"),
    ("bring up the details for the hot egt probe", "inspect", "egt_2", "command", "free"),
    # --- pointing words: the hand decides the part
    ("mark this", "mark", P, "command", "pointing"),
    ("remove that one", "remove", P, "command", "pointing"),
    ("inspect this", "inspect", P, "command", "pointing"),
    ("tighten it", "tighten", P, "command", "pointing"),
    ("what about this one", "inspect", P, "command", "pointing"),
    ("take that out", "remove", P, "command", "pointing"),
    ("flag this here", "mark", P, "command", "pointing"),
    ("replace that", "replace", P, "command", "pointing"),
    ("get rid of this cracked one", "remove", P, "command", "pointing"),
    ("give this one a closer look", "inspect", P, "command", "pointing"),
    ("torque that down", "tighten", P, "command", "pointing"),
    ("swap this out", "replace", P, "command", "pointing"),
    # --- commands that need no part
    ("next step", "next_step", None, "command", "no_part"),
    ("go to the next step", "next_step", None, "command", "no_part"),
    ("previous step", "previous_step", None, "command", "no_part"),
    ("go back a step", "previous_step", None, "command", "no_part"),
    ("undo", "undo", None, "command", "no_part"),
    ("undo that", "undo", None, "command", "no_part"),
    ("oops take that back", "undo", None, "command", "no_part"),
    ("exploded view", "explode", None, "command", "no_part"),
    ("open up the engine", "explode", None, "command", "no_part"),
    ("separate the sections", "explode", None, "command", "no_part"),
    ("put it back together", "assemble", None, "command", "no_part"),
    ("back to the normal view", "assemble", None, "command", "no_part"),
    ("sign off the repair", "complete", None, "command", "no_part"),
    ("the job is done, mark it complete", "complete", None, "command", "no_part"),
    ("reset everything", "reset", None, "command", "no_part"),
    ("start over from scratch", "reset", None, "command", "no_part"),
    ("move on", "next_step", None, "command", "no_part"),
    ("continue to the next one", "next_step", None, "command", "no_part"),
    # --- corrections / negation (keyword parser alone gets these wrong)
    ("don't remove blade 7, just inspect it", "inspect", "blade_7", "command", "negation"),
    ("not blade 7, inspect blade 17", "inspect", "blade_17", "command", "negation"),
    ("actually mark bolt 4 instead", "mark", "bolt_4", "command", "negation"),
    ("no wait, tighten bolt 4 not bolt 1", "tighten", "bolt_4", "command", "negation"),
    ("instead of removing it, inspect blade seven", "inspect", "blade_7", "command", "negation"),
    ("rather than replace it just flag probe 2", "mark", "egt_2", "command", "negation"),
    ("never mind the blade, check the exhaust", "inspect", "exhaust", "command", "negation"),
    ("don't take it out, tighten it", "tighten", P, "command", "negation"),
    # --- questions (answer, never act)
    ("what's the torque for bolt 4", None, None, "question", "question"),
    ("how many faults are left", None, None, "question", "question"),
    ("what is wrong with blade 7", None, None, "question", "question"),
    ("which step are we on", None, None, "question", "question"),
    ("is probe 2 still reading hot", None, None, "question", "question"),
    ("what should I do next", None, None, "question", "question"),
    ("why is the egt probe flagged", None, None, "question", "question"),
    ("how long will this take", None, None, "question", "question"),
    ("can you tell me the limit for the exhaust temperature", None, None, "question", "question"),
    ("where is vibration sensor 1", None, None, "question", "question"),
    # --- chit-chat (never act)
    ("hey how's it going", None, None, "other", "chatter"),
    ("I think it's almost lunch time", None, None, "other", "chatter"),
    ("sorry I was talking to my friend", None, None, "other", "chatter"),
    ("this engine looks really cool", None, None, "other", "chatter"),
    ("hmm let me think", None, None, "other", "chatter"),
    ("okay so like um", None, None, "other", "chatter"),
    ("the weather is nice today", None, None, "other", "chatter"),
    ("I flagged this to my manager yesterday", None, None, "other", "chatter"),
    ("my phone needs to be checked", None, None, "other", "chatter"),
    ("did you see the game last night", None, None, "other", "chatter"),
    # --- likely mis-hearings from Whisper
    ("inspect played seven", "inspect", "blade_7", "command", "misheard"),
    ("tighten bold 4", "tighten", "bolt_4", "command", "misheard"),
    ("mark the e g t probe 2", "mark", "egt_2", "command", "misheard"),
    ("remove blaze 7", "remove", "blade_7", "command", "misheard"),
    ("inspect the exhausts", "inspect", "exhaust", "command", "misheard"),
    ("tightened bolt four", "tighten", "bolt_4", "command", "misheard"),
    ("mark these", "mark", P, "command", "misheard"),
    ("inspect blade 7.", "inspect", "blade_7", "command", "misheard"),
    ("Remove Blade 7!", "remove", "blade_7", "command", "misheard"),
    ("next stop", "next_step", None, "command", "misheard"),
    ("in spec blade seven", "inspect", "blade_7", "command", "misheard"),
    ("replace blade seventh", "replace", "blade_7", "command", "misheard"),
]


def transcript(text: str) -> Transcript:
    """What Whisper would hand over: text + word timestamps (needed for 'this'/'that' timing)."""
    words, t = [], 0.0
    for w in text.split():
        words.append(Word(w, t, t + 0.25, 0.95))
        t += 0.3
    return Transcript(text=text, confidence=0.95, words=words, model="bench")


def predicted(interp, needs_target) -> Tuple[Optional[str], Optional[str], str]:
    kind = interp.intent if interp.intent in ("command", "question") else "other"
    cmd = None
    if interp.intent == "command" and interp.command_probs:
        cmd = max(interp.command_probs, key=interp.command_probs.get)
    tgt = None
    if cmd and needs_target(cmd):
        if interp.target_mode == "pointed":
            tgt = P
        elif interp.target_probs:
            tgt = max(interp.target_probs, key=interp.target_probs.get)
    return cmd, tgt, kind


def score(case, pred, needs_target) -> Tuple[bool, bool]:
    """(correct, dangerous)."""
    _, ecmd, etgt, ekind, _ = case
    pcmd, ptgt, pkind = pred
    if ekind != "command":
        return pkind == ekind and pcmd is None, pcmd is not None
    if pcmd is None:
        return False, False                                    # nothing happens: safe miss
    if pcmd != ecmd:
        return False, True
    if not needs_target(ecmd):
        return True, False
    if ptgt is None:
        return False, False                                    # the system asks "which part?": safe
    if ptgt == etgt:
        return True, False
    if ptgt == P and etgt != P:
        return False, False                                    # waits for a pointing hand: safe
    return False, True


def run_config(name: str, und, targets, use_llm: bool, fast: bool, repeat: int = 1) -> Dict:
    from canvas_app.maintenance.scenario import WorkOrder
    from canvas_app.speech import understanding as U
    needs = lambda c: und.commands[c].needs_target  # noqa: E731
    context = WorkOrder().context_text()
    keep = U.SpeechUnderstanding.keywords_complete
    if not fast:
        U.SpeechUnderstanding.keywords_complete = lambda *a, **k: False   # force the LLM for every case
    rows, lat = [], []
    try:
        for case in CASES:
            for _ in range(repeat):
                t0 = time.perf_counter()
                interp = und.interpret(transcript(case[0]), targets, context, False, use_llm=use_llm)
                ms = (time.perf_counter() - t0) * 1000
                pred = predicted(interp, needs)
                ok, bad = score(case, pred, needs)
                rows.append({"text": case[0], "group": case[4], "expected": case[1:4], "got": pred,
                             "correct": ok, "dangerous": bad, "ms": round(ms, 1), "source": interp.source,
                             "llm_error": interp.llm_error})
                lat.append(ms)
    finally:
        U.SpeechUnderstanding.keywords_complete = keep
    groups = sorted({r["group"] for r in rows})
    out = {"config": name, "n": len(rows),
           "accuracy": sum(r["correct"] for r in rows) / len(rows),
           "dangerous": sum(r["dangerous"] for r in rows) / len(rows),
           "ms_median": statistics.median(lat), "ms_p90": sorted(lat)[int(0.9 * (len(lat) - 1))],
           "llm_skipped": sum(r["source"].endswith("fast") for r in rows) / len(rows),
           "by_group": {g: sum(r["correct"] for r in rows if r["group"] == g)
                        / sum(1 for r in rows if r["group"] == g) for g in groups},
           "errors": [r for r in rows if not r["correct"]]}
    return out


def main(argv: Optional[List[str]] = None) -> None:
    from canvas_app.maintenance.scenario import COMMANDS
    from canvas_app.server.runtime import default_targets
    from canvas_app.speech.llm import LocalLLM
    from canvas_app.speech.understanding import SpeechUnderstanding
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["qwen3.5:4b", "qwen3:4b", "llama3.2:3b"])
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=4.0, help="LLM timeout per call (the live system uses 4 s)")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "speech" / "speech_bench.json")
    a = ap.parse_args(argv)
    targets = default_targets()
    results = [run_config("keywords only", SpeechUnderstanding(COMMANDS), targets, False, False)]
    for m in a.models:
        llm = LocalLLM([m], timeout_s=a.timeout)
        if llm.model != m:
            print(f"skip {m}: not installed")
            continue
        w = llm.warmup()
        print(f"{m}: warm-up {'ok' if w.ok else w.error} ({w.latency_ms:.0f} ms)")
        und = SpeechUnderstanding(COMMANDS, llm)
        results.append(run_config(f"LLM always ({m})", und, targets, True, False, a.repeat))
        results.append(run_config(f"hybrid ({m})", und, targets, True, True, a.repeat))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    groups = list(results[0]["by_group"])
    print(f"\n{'config':<28}{'correct':>8}{'danger':>8}{'median':>8}{'p90':>8}{'no LLM':>8}  "
          + " ".join(f"{g[:8]:>8}" for g in groups))
    for r in results:
        print(f"{r['config']:<28}{r['accuracy']:>8.1%}{r['dangerous']:>8.1%}{r['ms_median']:>7.0f}ms"
              f"{r['ms_p90']:>6.0f}ms{r['llm_skipped']:>8.0%}  " + " ".join(f"{r['by_group'][g]:>8.0%}" for g in groups))
    print(f"\nDetails (every wrong answer): {a.out}")


if __name__ == "__main__":
    main()
