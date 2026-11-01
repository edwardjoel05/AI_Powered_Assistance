import threading
import time
import wave

import numpy as np

from apa_local.tts import Speaker, read_wav, speech_command


class FakePlayer:
    def __init__(self, block: threading.Event | None = None, fail: bool = False) -> None:
        self.played: list[float] = []  # first sample of each clip, to identify it
        self.started = threading.Event()
        self.block = block
        self.fail = fail
        self.stopped = 0

    def play(self, samples, rate) -> None:
        if self.fail:
            raise RuntimeError("no output device")
        self.played.append(float(samples[0]))
        self.started.set()
        if self.block is not None:
            self.block.wait(2)

    def stop(self) -> None:
        self.stopped += 1
        if self.block is not None:
            self.block.set()


class NumberedSpeaker(Speaker):
    """Each sentence "sounds" like its number, so the test can see what played."""

    def synthesize(self, text):
        return np.full(100, float(text.split()[-1]), dtype=np.float32), 16000


def quiet(_):
    pass


def test_sentences_play_in_order():
    player = FakePlayer()
    sp = NumberedSpeaker("espeak", printer=quiet, player=player)
    for i in range(1, 6):
        sp.say(f"sentence {i}")
    sp.wait(timeout=5)
    assert player.played == [1, 2, 3, 4, 5]


def test_stop_drops_what_is_queued():
    gate = threading.Event()
    player = FakePlayer(block=gate)
    sp = NumberedSpeaker("espeak", printer=quiet, player=player)
    for i in range(1, 4):
        sp.say(f"sentence {i}")
    assert player.started.wait(2)
    sp.stop()  # cuts sentence 1 off and drops 2 and 3
    sp.wait(timeout=5)
    assert player.played == [1] and player.stopped == 1


def test_first_sound_is_timed_from_mark():
    player = FakePlayer()
    sp = NumberedSpeaker("espeak", printer=quiet, player=player)
    sp.mark()
    t_mark = time.perf_counter()
    sp.say("answer 7")
    t = sp.first_sound_after_mark(timeout=5)
    assert t is not None and t >= t_mark - 0.01


def test_log_backend_plays_nothing_and_does_not_wait():
    player = FakePlayer()
    sp = Speaker("log", printer=quiet, player=player)
    sp.mark()
    sp.say("hello")
    t0 = time.monotonic()
    assert sp.first_sound_after_mark(timeout=5) is None
    assert time.monotonic() - t0 < 1  # nothing to play, so no 5 s wait
    sp.wait(timeout=2)
    assert player.played == []


def test_broken_sound_card_falls_back_to_text():
    sp = NumberedSpeaker("espeak", printer=quiet, player=FakePlayer(fail=True))
    sp.say("sentence 1")
    sp.wait(timeout=5)
    assert sp.backend == "log"


def test_speech_commands_write_wav_files():
    assert speech_command("espeak", "Hi.", 200, "/tmp/x.wav") == ["espeak-ng", "-s", "200", "-w", "/tmp/x.wav", "Hi."]
    say = speech_command("say", "Hi.", 200, "/tmp/x.wav")
    assert say[0] == "say" and "-o" in say and say[-1] == "Hi."
    assert speech_command("log", "Hi.", 200, "/tmp/x.wav") is None


def test_read_wav_gives_float_mono(tmp_path):
    f = tmp_path / "a.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(np.array([16384, 16384, -16384, -16384], dtype=np.int16).tobytes())
    samples, rate = read_wav(f)
    assert rate == 22050 and samples.dtype == np.float32
    assert np.allclose(samples, [0.5, -0.5])


def fake_voice_dir(tmp_path):
    d = tmp_path / "vits-piper-en_US-test-medium"
    (d / "espeak-ng-data").mkdir(parents=True)
    (d / "en_US-test-medium.onnx").write_bytes(b"x")
    (d / "tokens.txt").write_text("a 1\n")
    return d


def test_auto_picks_the_neural_voice_only_when_it_is_downloaded(tmp_path, monkeypatch):
    from apa_local import tts
    monkeypatch.setattr(tts.shutil, "which", lambda name: "/usr/bin/" + name)
    assert tts.pick_backend("auto", fake_voice_dir(tmp_path)) == "sherpa"
    assert tts.pick_backend("auto", tmp_path / "missing") == "espeak"
    assert tts.pick_backend("auto", None) == "espeak"
    assert tts.pick_backend("say", fake_voice_dir(tmp_path / "b")) == "say"  # explicit choice wins


def test_voice_files_needs_model_tokens_and_espeak_data(tmp_path):
    from apa_local.tts import voice_files
    d = fake_voice_dir(tmp_path)
    assert voice_files(d)["model"].endswith("en_US-test-medium.onnx")
    (d / "tokens.txt").unlink()
    assert voice_files(d) is None


def test_ipa_keeps_clause_breaks_and_final_punctuation(monkeypatch):
    from apa_local import tts

    class Done:
        stdout = "ðɛɹz ɐ dˈɔːɹ ˌɔn jʊɹ lˈɛft\nɐ fjˈuː stˈɛps ɐwˈeɪ\n"
    monkeypatch.setattr(tts.subprocess, "run", lambda *a, **k: Done())
    assert tts.ipa_clauses("There's a door on your left, a few steps away?") == \
        ["ðɛɹz ɐ dˈɔːɹ ˌɔn jʊɹ lˈɛft,", "ɐ fjˈuː stˈɛps ɐwˈeɪ?"]  # one per clause (long input garbled)


def test_broken_voice_falls_back_instead_of_going_silent(tmp_path, monkeypatch):
    from apa_local import tts
    monkeypatch.setattr(tts.shutil, "which", lambda name: "/usr/bin/" + name)

    def boom(*a, **k):
        raise RuntimeError("bad model file")
    monkeypatch.setattr(tts, "NeuralVoice", boom)
    sp = tts.Speaker("auto", printer=quiet, player=FakePlayer(), voice=fake_voice_dir(tmp_path))
    assert sp.backend == "espeak"
