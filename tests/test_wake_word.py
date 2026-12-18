"""Wake-word mode ("Hey Nova" like a phone assistant) and misheard command words (12 Dec log)."""
import math
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from canvas_app.maintenance.scenario import COMMANDS
from canvas_app.speech.asr import Transcript
from canvas_app.speech.audio import Utterance
from canvas_app.speech.live import canonical_call, wake_word_in
from canvas_app.speech.service import SpeechService
from canvas_app.speech.understanding import KeywordParser, SpeechUnderstanding, fix_misheard, normalise_text
from tests.test_runtime import make_rt
from tests.test_speech_understanding import CMDS, TGTS, tr


def parse(text):
    return KeywordParser(COMMANDS).command(normalise_text(fix_misheard(text)))


def test_titan_is_heard_as_tighten():
    assert fix_misheard("Titan Fan Blade 7.") == "Tighten Fan Blade 7."
    assert parse("Titan fan case bolt 4") == "tighten"
    assert parse("the titanium blade") is None                  # whole words only
    assert fix_misheard("tighten bold 4") == "tighten bolt 4"


def test_go_to_and_open_a_part_mean_inspect_but_open_up_is_explode():
    assert parse("Go to EGT probe 2") == "inspect"
    assert parse("open bolt 4") == "inspect"
    assert parse("open up the engine") == "explode"
    assert KeywordParser(COMMANDS).all_commands(normalise_text("open up the engine")) == {"explode"}
    assert parse("go back") == "previous_step"


def test_name_soundalikes_count_only_as_a_call():
    assert wake_word_in("Hey Noah, inspect blade 7")
    assert canonical_call("Hey Noah, inspect blade 7") == "Hey Nova, inspect blade 7"
    assert not wake_word_in("Noah said the blade is fine")
    assert not wake_word_in("I told Nova about it yesterday, then we left")   # a mention, not a call


def test_call_heard_as_one_word():
    # 12 Dec log: the live spotter wrote "hanover", Whisper "Hand over." for a clear "Hey Nova"
    assert wake_word_in("hanover")
    assert wake_word_in("Hanover, inspect blade 7")
    assert canonical_call("Hand over.") == "Hey Nova."
    assert wake_word_in("Hand over.")
    # but "hand over" inside a sentence is room talk
    assert not wake_word_in("hand over the phone")
    assert not wake_word_in("can you hand over the torque wrench")


def service(text):
    svc = SpeechService.__new__(SpeechService)          # pipeline only: no microphone, models or threads
    svc._pool, svc.transcripts, svc.status = ThreadPoolExecutor(1), queue.Queue(), {}
    svc.grammar, svc.dropped_not_user, svc.wake_name = None, 0, "Nova"
    svc._called_until = -math.inf
    box = {"text": text}
    svc.asr = type("A", (), {"transcribe": lambda self, a, t: Transcript(box["text"], tr(box["text"]).words, 0.9)})()
    svc.meter = type("M", (), {"floor_db": -55.0})()
    svc.understanding = SpeechUnderstanding(CMDS)
    svc.targets_fn, svc.context_fn, svc.pending_fn = (lambda: TGTS), (lambda: ""), (lambda: False)
    svc.use_llm_for_commands = False
    svc.listen_gate_fn = lambda a, b: False                  # nobody called the assistant
    return svc, box


def utt(t0):
    return Utterance(np.zeros(16000, np.float32), t0, t0 + 1.0, -30.0)


def test_room_talk_without_the_name_is_dropped_before_the_llm():
    svc, box = service("remove fan blade 7")
    assert svc.process(utt(10.0)).intent == "empty"
    assert svc.transcripts.get_nowait()["dropped"] == "not called"
    box["text"] = "Hey Nova, remove fan blade 7"
    assert svc.process(utt(20.0)).command_probs == {"remove": 1.0}


def test_bare_call_opens_the_next_request_once():
    svc, box = service("Hey Nova")
    svc.process(utt(10.0))
    box["text"] = "remove fan blade 7"
    assert svc.process(utt(13.0)).command_probs == {"remove": 1.0}     # the request
    assert svc.process(utt(16.0)).intent == "empty"                    # one request per call
    box["text"] = "Hey Nova"
    svc.process(utt(30.0))
    box["text"] = "remove fan blade 7"
    assert svc.process(utt(45.0)).intent == "empty"                    # too late (> 8 s)


def test_open_question_or_awake_assistant_lets_speech_through(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, monkeypatch)
    now = time.perf_counter()
    assert not rt.speech_open(now)
    rt._on_wake("ui", now)                                   # orb tapped / name spotted live
    assert rt.speech_open(now + 1.0)
    rt._wake_until = -math.inf
    from canvas_app.fusion.types import Decision
    from canvas_app.server.runtime import Pending
    dec = Decision("confirm", "test", None, None, [], {}, {}, 0, 0, 0, 0, now)
    rt.pending = Pending("confirm", dec, [], now, now + 10.0)  # a yes / no question is open
    assert rt.speech_open(now + 0.5)
    # speech that started well before the question appeared is not an answer to it (12 Dec:
    # a "Thank you." that ended before a confirm sheet opened was taken as yes)
    assert not rt.speech_open(now - 1.3)
    rt.pending = None
    rt.opts.wake_word = False                                # --always-listening
    assert rt.speech_open(now)


def test_a_clear_hey_nova_is_kept_even_when_whisper_is_unsure():
    """12 Dec log: 5 calls in a row dropped as low confidence (0.10-0.34) at -26..-30 dB."""
    svc, box = service("Hey Nova.")
    svc.asr = type("A", (), {"transcribe": lambda self, a, t: Transcript("Hey Nova.", tr("Hey Nova.").words, 0.15)})()
    svc.process(Utterance(np.zeros(16000, np.float32), 10.0, 11.0, -28.0))
    assert svc.transcripts.get_nowait()["dropped"] is None
    svc.process(Utterance(np.zeros(16000, np.float32), 20.0, 21.0, -55.0))     # faint: probably not the user
    assert svc.transcripts.get_nowait()["dropped"].startswith("low confidence")


def test_look_to_talk_takes_orders_from_the_person_facing_the_screen():
    """12 Dec log: 131 sounds, 11 acted on; orders said facing the screen were dropped as "not called"."""
    svc, box = service("remove fan blade 7")
    svc.speaker_activity_fn = lambda a, b: 0.08                    # lips moving
    svc.facing_fn = lambda a, b: True                              # looking at the screen
    assert svc.process(utt(10.0)).command_probs == {"remove": 1.0}
    ev = svc.transcripts.get_nowait()
    assert ev["look_to_talk"] is True and ev["dropped"] is None
    box["text"] = "help"
    assert svc.process(utt(20.0)).intent != "empty"                # a lost stranger is heard too
    assert svc.transcripts.get_nowait()["look_to_talk"] is True
    # still dropped: chatting while facing the screen (no order), and questions without the name
    for text in ("yeah we had pizza yesterday", "what time is the bus", "I told him to remove it later",
                 "we should remove the blade tomorrow", "let me open the door", "don't remove it"):
        box["text"] = text
        assert svc.process(utt(30.0)).intent == "empty"
        assert svc.transcripts.get_nowait()["dropped"] == "not called"
    # looking away, or someone else talking (the face in front has still lips)
    box["text"] = "remove fan blade 7"
    svc.facing_fn = lambda a, b: False
    assert svc.process(utt(40.0)).intent == "empty"
    assert svc.transcripts.get_nowait()["missed_call"] is True    # the "Hey Nova" hint shows instead
    svc.facing_fn = lambda a, b: True
    svc.speaker_activity_fn = lambda a, b: 0.01
    assert svc.process(utt(50.0)).intent == "empty"
    svc.speaker_activity_fn = lambda a, b: None                    # no face in view: can't judge
    assert svc.process(utt(60.0)).intent == "empty"


def test_facing_screen_reads_head_direction_history(tmp_path, monkeypatch):
    from canvas_app.server.runtime import PointerSample
    rt = make_rt(tmp_path, monkeypatch)
    def fill(yaw):
        rt.history.clear()
        for i in range(20):
            rt.history.append(PointerSample(t=100.0 + i * 0.05, pointer=None, pointing=False, gaze=None,
                                            yaw=yaw, pitch=5.0, face=True, wrist_in_region=False))
    fill(10.0)
    assert rt.facing_screen(100.0, 101.0)
    fill(60.0)                                                     # turned to a colleague
    assert not rt.facing_screen(100.0, 101.0)
    assert not rt.facing_screen(200.0, 201.0)                      # nothing recorded then


def test_plain_order_is_only_a_short_pure_command():
    from canvas_app.server.runtime import default_targets
    und, tg = SpeechUnderstanding(COMMANDS), default_targets()
    for text in ("mark this", "inspect fan blade seven", "remove this", "tighten bolt 4", "next step please",
                 "explode", "undo undo", "replace it", "Titan bolt 4"):
        assert und.plain_order(text, tg), text
    for text in ("I told him to remove it later", "we should remove the blade tomorrow", "let me open the door",
                 "did you mark it", "don't remove it", "remove and then mark it", "yeah we had pizza", ""):
        assert not und.plain_order(text, tg), text
