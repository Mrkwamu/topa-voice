import math

from topa_voice.audio_processing.config import CHUNK_MS, END_MS, START_MS
from topa_voice.audio_processing.events import SpeechEvent
from topa_voice.audio_processing.speech_detector import SpeechDetector

START_CHUNKS = math.ceil(START_MS / CHUNK_MS)
END_CHUNKS = math.ceil(END_MS / CHUNK_MS)

SPEECH = 0.9
SILENCE = 0.1


def run(title, probs, expected_events, expected_speaking):
    detector = SpeechDetector()
    events = []

    for chunk_number, prob in enumerate(probs, start=1):
        event = detector.process(prob)
        if event is not None:
            events.append((chunk_number, event))

    print(f"\n=== {title} ===")
    print(f"Chunks fed: {len(probs)} ({len(probs) * CHUNK_MS}ms of audio)")

    if not events:
        print("Events: none")
    for chunk_number, event in events:
        print(f"Chunk {chunk_number} ({chunk_number * CHUNK_MS}ms) -> {event.name}")

    print(f"Still speaking at the end: {detector.is_speaking}")

    passed = [
        e for _, e in events
    ] == expected_events and detector.is_speaking == expected_speaking
    print("RESULT:", "PASS ✅" if passed else "FAIL ❌")


print(
    f"Config: start after {START_CHUNKS} speech chunks, end after {END_CHUNKS} silent chunks"
)

run(
    "Enough speech starts a turn",
    [SPEECH] * START_CHUNKS,
    expected_events=[SpeechEvent.START],
    expected_speaking=True,
)

run(
    "A blip does not start a turn",
    [SPEECH] * (START_CHUNKS - 1) + [SILENCE],
    expected_events=[],
    expected_speaking=False,
)

run(
    "A short pause does not end the turn",
    [SPEECH] * START_CHUNKS + [SILENCE] * (END_CHUNKS - 1),
    expected_events=[SpeechEvent.START],
    expected_speaking=True,
)

run(
    "Pauses do not add up",
    [SPEECH] * START_CHUNKS
    + [SILENCE] * (END_CHUNKS - 1)
    + [SPEECH]
    + [SILENCE] * (END_CHUNKS - 1),
    expected_events=[SpeechEvent.START],
    expected_speaking=True,
)

run(
    "Full turn: start, talk, then go silent",
    [SILENCE] * 10 + [SPEECH] * 40 + [SILENCE] * END_CHUNKS,
    expected_events=[SpeechEvent.START, SpeechEvent.END],
    expected_speaking=False,
)

# Bad input should raise an error
print("\n=== Invalid probability raises an error ===")
try:
    SpeechDetector().process(1.5)
    print("RESULT: FAIL ❌ (no error raised)")
except ValueError as error:
    print(f"Error raised: {error}")
    print("RESULT: PASS ✅")
