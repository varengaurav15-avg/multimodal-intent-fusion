"""From what was said to P_v: probabilities over the commands and parts on screen.

Three layers, fastest first:
  1. Rules (instant, deterministic): yes / no / first / second / next / undo ...
  2. Keyword parser: matches command synonyms and part names (with numbers) in the text.
     Works on Whisper or Vosk text. Safety net and cross-check for the LLM.
  3. LLM (Ollama, schema-constrained): understands free phrasing ("bin that cracked one").
     Can only choose from the commands and parts that exist right now.

If the LLM and the keyword parser agree, confidence goes up; if the LLM times out or
fails, the keyword result is used, so speech always works.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from canvas_app.fusion.types import CommandSpec, Target
from canvas_app.speech.asr import Transcript, Word
from canvas_app.speech.llm import LocalLLM, interpret_messages, interpret_schema

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
            "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18}
DEICTIC = {"this", "that", "it", "here", "there", "these", "those", "one"}
# "one" after these words is a pronoun ("a new one", "the cracked one"), not part number 1
PRONOUN_BEFORE_ONE = {"the", "other", "which", "cracked", "broken", "loose", "new", "a", "another", "old",
                      "bad", "good", "same", "next", "last", "hot", "damaged", "faulty", "right", "left"}
YES = {"yes", "yeah", "yep", "confirm", "confirmed", "affirmative", "sure", "okay", "ok", "proceed"}
YES_PHRASES = ("go ahead", "do it", "yes please", "that's right", "thats right", "correct")
NO = {"no", "nope", "cancel", "stop", "abort", "negative"}
NO_PHRASES = ("never mind", "nevermind", "don't", "do not", "not that")
CHOICE_1 = ("first", "first one", "the first", "one", "option one", "left one", "the left one", "number one")
CHOICE_2 = ("second", "second one", "the second", "two", "option two", "the other", "other one",
            "right one", "the right one", "number two")
# keyword fast path (LLM skipped): only for short, plain, clearly heard commands
FAST_MAX_WORDS = 8
FAST_MIN_ASR_CONF = 0.6
NEGATIONS = {"not", "don't", "dont", "never", "instead", "without", "but", "except", "rather", "wait",
             "no", "cancel", "actually", "unless", "before", "after", "then", "and"}
QUESTION_WORDS = {"what", "why", "how", "which", "where", "when", "who", "is", "are", "can", "could",
                  "should", "does", "do", "will", "would", "whats", "what's"}
WH_WORDS = {"what", "why", "how", "when", "where", "which", "who"}
AUX_WORDS = {"should", "do", "does", "did", "is", "are", "can", "could", "would", "will", "shall", "must"}


def is_wh_question(toks: List[str]) -> bool:
    """'what should I do next', 'how do I remove blade 7', 'what is the torque': a question, not an
    order, even though it contains a command word. Polite orders ('could you remove...') don't start
    with a wh-word, so they are unaffected."""
    return len(toks) >= 2 and toks[0] in WH_WORDS and (toks[1] in AUX_WORDS or toks[0] in ("why", "whats", "what's"))


CALL_WORDS = {"hey", "hi", "hello", "ok", "okay", "yo"}


def strip_call(toks: List[str], name: str = "nova") -> List[str]:
    """Drop a leading call to the assistant ("hey nova", "okay nova", "nova,") so the request
    itself is parsed: "nova what should I do next" is a question, not the command "next step".
    Only stripped when the name is there: "okay, remove it" keeps its "okay"."""
    i = 0
    while i < min(len(toks), 3) and (toks[i] in CALL_WORDS or toks[i] == name):
        i += 1
    return toks[i:] if name in toks[:i] else toks


def normalise_text(text: str) -> List[str]:
    """Lower-case tokens with number words turned into digits ('twenty four' -> '24')."""
    toks = re.findall(r"[a-z0-9']+", text.lower().replace("-", " "))
    out: List[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in NUMBER_WORDS:
            v = NUMBER_WORDS[t]
            if v >= 20 and i + 1 < len(toks) and toks[i + 1] in NUMBER_WORDS and NUMBER_WORDS[toks[i + 1]] < 10:
                v += NUMBER_WORDS[toks[i + 1]]
                i += 1
            out.append(str(v))
        elif t in ORDINALS and i > 0:
            out.append(t)
        else:
            out.append(re.sub(r"(st|nd|rd|th)$", "", t) if re.fullmatch(r"\d+(st|nd|rd|th)", t) else t)
        i += 1
    return out


@dataclass
class SpeechInterpretation:
    text: str
    intent: str                                   # command|question|confirm|cancel|choice|other|empty
    command_probs: Optional[Dict[str, float]] = None
    target_probs: Optional[Dict[str, float]] = None
    target_mode: str = "none"                     # named|pointed|none
    deictic_time: Optional[float] = None          # when "this/that/here" was said
    choice: Optional[int] = None                  # 1 or 2 for clarification answers
    reply: str = ""
    source: str = "rules"                         # rules|keywords|llm|llm+keywords
    asr_conf: float = 0.0
    understanding_conf: float = 0.0
    latency_ms: float = 0.0
    words: List[Word] = field(default_factory=list)
    llm_error: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {k: v for k, v in self.__dict__.items() if k != "words"} | {
            "words": [(w.word, round(w.start, 3), round(w.end, 3), round(w.prob, 3)) for w in self.words]}


class KeywordParser:
    def __init__(self, commands: Sequence[CommandSpec]) -> None:
        self.commands = list(commands)
        self.cmd_words: Dict[str, str] = {}
        self.cmd_phrases: List[Tuple[Tuple[str, ...], str]] = []
        for c in self.commands:
            for s in (c.name,) + tuple(c.synonyms):
                parts = tuple(normalise_text(s.replace("_", " ")))
                if len(parts) == 1:
                    self.cmd_words[parts[0]] = c.name
                elif parts:
                    self.cmd_phrases.append((parts, c.name))
        self.cmd_phrases.sort(key=lambda x: -len(x[0]))

    def command(self, toks: List[str]) -> Optional[str]:
        joined = " " + " ".join(toks) + " "
        for phrase, name in self.cmd_phrases:
            if " " + " ".join(phrase) + " " in joined:
                return name
        for t in toks:
            if t in self.cmd_words:
                return self.cmd_words[t]
        return None

    def all_commands(self, toks: List[str]) -> set:
        """Every command any word or phrase in the text points to (more than one = ambiguous)."""
        joined = " " + " ".join(toks) + " "
        found = {name for phrase, name in self.cmd_phrases if " " + " ".join(phrase) + " " in joined}
        return found | {self.cmd_words[t] for t in toks if t in self.cmd_words}

    @staticmethod
    def targets(toks: List[str], targets: Sequence[Target]) -> Optional[Dict[str, float]]:
        # ordinals stay words in the text (choice rules need "the second one"); here "third probe" = probe 3
        # "that one" / "the other one" / "the first one": "one" is a pronoun there, not part number 1
        pronoun = {i for i, t in enumerate(toks) if t == "1" and i > 0
                   and (toks[i - 1] in DEICTIC | PRONOUN_BEFORE_ONE or toks[i - 1] in ORDINALS)}
        nums = {t for i, t in enumerate(toks) if t.isdigit() and i not in pronoun} | \
               {str(ORDINALS[t]) for i, t in enumerate(toks)
                if t in ORDINALS and not (i + 1 < len(toks) and toks[i + 1] == "1")}
        words = {t for t in toks if not t.isdigit() and t not in ORDINALS}
        words |= {t[:-1] for t in words if len(t) > 3 and t.endswith("s") and not t.endswith("ss")}  # plurals
        scores: Dict[str, float] = {}
        for tg in targets:
            best = 0.0
            for label in (tg.name,) + tuple(tg.aliases):
                lt = normalise_text(label)
                lnums = {t for t in lt if t.isdigit()}
                lwords = {t for t in lt if not t.isdigit() and len(t) > 2}
                if lnums and not (lnums & nums):
                    continue                       # "blade 7" must not match "blade 17"
                overlap = len(lwords & words)
                num_hit = bool(lnums & nums)
                if overlap == 0 and not num_hit:
                    continue
                # coverage of the label + a bonus per matched word: the most specific full match wins
                # ("vibration sensor 2" beats the alias "sensor 2"; "exhaust cone" beats "cone")
                coverage = (overlap + (len(lnums) if num_hit else 0)) / max(len(lwords) + len(lnums), 1)
                best = max(best, coverage + 0.25 * overlap + (0.5 if num_hit else 0.0))
            if best > 0:
                scores[tg.id] = best
        if not scores:
            return None
        top = max(scores.values())
        keep = {k: v for k, v in scores.items() if v >= 0.9 * top}
        total = sum(keep.values())
        return {k: v / total for k, v in keep.items()}


class SpeechUnderstanding:
    def __init__(self, commands: Sequence[CommandSpec], llm: Optional[LocalLLM] = None) -> None:
        self.set_commands(commands)
        self.llm = llm
        self.call_name = "nova"            # the assistant's name: a leading "hey nova" is not the request

    def set_commands(self, commands: Sequence[CommandSpec]) -> None:
        self.commands = {c.name: c for c in commands}
        self.parser = KeywordParser(commands)

    # ---------------------------------------------------------------- layer 1: rules
    @staticmethod
    def rules(text: str) -> Optional[Tuple[str, Optional[int]]]:
        t = " ".join(normalise_text(text))
        toks = t.split()
        if not toks:
            return ("empty", None)
        short = len(toks) <= 4
        if short and (any(p in t for p in YES_PHRASES) or (toks[0] in YES and not (set(toks) & NO))):
            return ("confirm", None)
        if short and (any(p in t for p in NO_PHRASES) or toks[0] in NO):
            return ("cancel", None)
        if short:
            if any(t == c or t.startswith(c + " ") for c in ("1",) + CHOICE_1) or t in ("the 1", "number 1", "option 1"):
                return ("choice", 1)
            if any(t == c or t.startswith(c + " ") for c in ("2",) + CHOICE_2) or t in ("the 2", "number 2", "option 2"):
                return ("choice", 2)
        return None

    def keywords_complete(self, toks: List[str], kw_cmd: Optional[str], kw_tgt: Optional[Dict[str, float]],
                          d_time: Optional[float], asr_conf: float) -> bool:
        """True when the keyword parser already has the whole answer, so the LLM adds only delay.

        Plain commands ("inspect blade 7", "mark this", "next step") qualify. Anything the LLM is
        needed for does not: negation or correction ("don't remove, inspect it"), questions, two
        commands, an unclear or missing part, long free phrasing, or poorly heard audio.
        """
        if kw_cmd is None or asr_conf < FAST_MIN_ASR_CONF or len(toks) > FAST_MAX_WORDS:
            return False
        if set(toks) & (NEGATIONS | QUESTION_WORDS) or len(self.parser.all_commands(toks)) != 1:
            return False
        spec = self.commands.get(kw_cmd)
        if spec is None or not spec.needs_target:
            return not kw_tgt                      # "next step", "undo": no part expected, none heard
        if kw_tgt:
            return len(kw_tgt) == 1 and d_time is None        # exactly one named part, no "this" as well
        return d_time is not None                  # "mark this": the hand/gaze gives the part

    @staticmethod
    def deictic_time(words: List[Word]) -> Optional[float]:
        for w in words:
            if re.sub(r"[^a-z]", "", w.word.lower()) in DEICTIC - {"one"}:
                return 0.5 * (w.start + w.end)
        return None

    # ---------------------------------------------------------------- main entry
    def interpret(self, tr: Transcript, targets: Sequence[Target], context: str = "",
                  pending_question: bool = False, use_llm: bool = True) -> SpeechInterpretation:
        text = tr.text.strip()
        base = SpeechInterpretation(text=text, intent="empty", asr_conf=tr.confidence, words=tr.words,
                                    latency_ms=tr.latency_ms)
        if not text:
            return base
        toks = strip_call(normalise_text(text), self.call_name)
        if not toks:                       # only "hey nova": the runtime wakes up and waits for the request
            base.intent, base.source = "other", "wake"
            return base
        rule = self.rules(" ".join(toks))
        if rule and rule[0] != "empty" and (pending_question or rule[0] in ("confirm", "cancel")):
            base.intent, base.choice = rule
            base.source, base.understanding_conf = "rules", 0.95
            return base
        question = is_wh_question(toks)
        kw_cmd = None if question else self.parser.command(toks)
        kw_tgt = KeywordParser.targets(toks, targets)
        d_time = self.deictic_time(tr.words)
        kw = SpeechInterpretation(
            text=text, intent="command" if kw_cmd else ("question" if question else "other"),
            command_probs={kw_cmd: 1.0} if kw_cmd else None,
            target_probs=kw_tgt, target_mode="named" if kw_tgt else ("pointed" if d_time else "none"),
            deictic_time=d_time, source="keywords", asr_conf=tr.confidence,
            understanding_conf=0.75 if kw_cmd else 0.0, latency_ms=tr.latency_ms, words=tr.words)
        if not (use_llm and self.llm is not None and self.llm.ready):
            return kw
        if question and tr.confidence >= FAST_MIN_ASR_CONF:     # "what is..." can't be a yes / no / choice either
            # "what is the torque for ...", "how do I ...": the assistant answers it anyway; asking the
            # LLM first only to learn that it is a question cost ~1.4 s before the answer could start
            kw.source, kw.understanding_conf = "keywords-fast", 0.9
            return kw
        if not pending_question and self.keywords_complete(toks, kw_cmd, kw_tgt, d_time, tr.confidence):
            kw.source, kw.understanding_conf = "keywords-fast", 0.9   # LLM skipped: ~0.3 s instead of 1.2-2.5 s
            return kw
        # all parts, including ones hidden in the current view: a part can always be named
        tmap = {t.id: (t.name + (f" (also: {', '.join(t.aliases)})" if t.aliases else "")) for t in targets}
        cmap = {c.name: (c.description or c.name) for c in self.commands.values()}
        res = self.llm.call(interpret_messages(text, cmap, tmap, context, pending_question),
                            interpret_schema(list(cmap), list(tmap), pending_question))
        if not res.ok:
            kw.llm_error = res.error
            return kw
        if question and isinstance(res.data, dict):
            res.data["intent"] = "question"    # the model sometimes turns "what should I do next" into an order
        return self._merge(res.data, kw, res.latency_ms, set(tmap), set(cmap), pending_question)

    def _merge(self, data: Dict[str, object], kw: SpeechInterpretation, llm_ms: float,
               valid_t: set, valid_c: set, pending_question: bool = False) -> SpeechInterpretation:
        intent = str(data.get("intent", "other"))
        if intent in ("confirm", "cancel", "choice") and not pending_question:
            intent = "command"            # nothing was asked: a yes/no/choice label is a model slip
        cmd = str(data.get("command", "none"))
        conf = float(data.get("command_confidence", 0.5) or 0.5)
        conf = min(max(conf if conf <= 1 else conf / 100.0, 0.05), 0.99)
        out = SpeechInterpretation(text=kw.text, intent=intent, asr_conf=kw.asr_conf, words=kw.words,
                                   latency_ms=kw.latency_ms + llm_ms, reply=str(data.get("reply", ""))[:200],
                                   deictic_time=kw.deictic_time, source="llm")
        if intent == "choice":
            ch = data.get("choice")
            out.choice = int(ch) if isinstance(ch, (int, float)) and int(ch) in (1, 2) else None
        if intent in ("confirm", "cancel", "choice", "question", "other"):
            out.understanding_conf = conf
            if intent != "other" or not kw.command_probs:
                return out
        if cmd in valid_c:
            probs = {cmd: conf}
            kw_cmd = next(iter(kw.command_probs)) if kw.command_probs else None
            if kw_cmd and kw_cmd != cmd:
                probs[kw_cmd] = 1.0 - conf
            elif kw_cmd == cmd:
                conf = max(conf, 0.9)
                probs = {cmd: 1.0}
            out.command_probs = probs
            out.intent = "command"
        elif kw.command_probs:
            out.command_probs, out.intent, conf = kw.command_probs, "command", 0.6
            out.source = "keywords"
        mode = str(data.get("target_mode", "none"))
        tg = {}
        for item in data.get("targets", []) or []:
            if isinstance(item, dict) and item.get("id") in valid_t:
                tg[item["id"]] = tg.get(item["id"], 0.0) + max(float(item.get("p", 0) or 0), 0.0)
        # "mark THAT crack on the seventh blade": a part named in the words beats the model's "pointed"
        if (mode == "pointed" and not kw.target_probs) or (kw.deictic_time is not None and not tg
                                                            and not kw.target_probs):
            out.target_mode, out.target_probs = "pointed", None
        elif tg or kw.target_probs:
            merged: Dict[str, float] = {}
            for src, w in ((tg, 0.6), (kw.target_probs or {}, 0.4)):
                total = sum(src.values()) or 1.0
                for k, v in src.items():
                    merged[k] = merged.get(k, 0.0) + w * v / total
            total = sum(merged.values())
            out.target_probs = {k: v / total for k, v in merged.items()}
            out.target_mode = "named"
        if kw.command_probs and out.source == "llm":
            out.source = "llm+keywords"
        out.understanding_conf = conf
        return out
