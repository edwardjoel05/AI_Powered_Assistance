import numpy as np

from apa_local.stt import clean_transcript, is_silent, resample_linear, split_points, to_float_mono


def test_to_float_mono():
    a = np.array([[16384], [-16384]], dtype=np.int16)
    out = to_float_mono(a)
    assert out.dtype == np.float32 and np.allclose(out, [0.5, -0.5])


def test_resample_length():
    a = np.zeros(48000, dtype=np.float32)
    assert len(resample_linear(a, 48000, 16000)) == 16000


def test_split_points_cover_everything_and_cut_at_silence():
    rate = 16000
    rng = np.random.default_rng(0)
    audio = rng.uniform(-0.5, 0.5, rate * 60).astype(np.float32)
    audio[int(23.0 * rate):int(23.3 * rate)] = 0  # a pause inside the search window
    chunks = split_points(audio, rate)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(audio)
    for (s1, e1), (s2, _) in zip(chunks, chunks[1:]):
        assert e1 == s2
    assert all(e - s <= 25 * rate for s, e in chunks)
    assert 23.0 * rate <= chunks[0][1] <= 23.3 * rate


def test_short_audio_single_chunk():
    assert split_points(np.zeros(16000, np.float32)) == [(0, 16000)]


def test_silence_and_hallucinations():
    assert is_silent(np.zeros(16000, np.float32))
    assert not is_silent(np.full(16000, 0.1, np.float32))
    assert clean_transcript(" Thank you. ") == ""
    assert clean_transcript("  where   is the door ") == "where is the door"


def test_non_speech_tags_removed():
    # Real outputs from the Oct 25 Mac session that ended up in the profile.
    assert clean_transcript("[MUSIC PLAYING]") == ""
    assert clean_transcript("[M") == ""
    assert clean_transcript("(laughs) where is the door?") == "where is the door?"
    assert clean_transcript("*coughs*") == ""
    assert clean_transcript("Turn.") == "Turn."
