# WhisperGlow

Fast voice detection over HTTP, small enough to deploy on Render in a couple of
minutes and quick enough to keep up with live audio without thinking about it.

Send audio, get back where the speech is.

```
POST /v1/detect
{"duration":3.000,"speech_seconds":1.480,"speech_ratio":0.493,
 "segments":[{"start":0.010,"end":1.490,"confidence":0.947}]}
```

## What it is, honestly

WhisperGlow is a voice activity detector, not a transcriber. It answers one
question per 20 ms of audio: is someone speaking here. It does not turn speech
into words. Pair it with a speech-to-text model when you want text; use this
when you want to know cheaply and quickly whether there is anything worth
transcribing, where the speech starts and stops, or how much of a recording is
voice.

The engine is deliberately plain: each frame is measured in six ways, a logistic
model combines those measurements into a probability, and a small state machine
turns probabilities into segments. There is no neural network to download, no
model file, and no warm-up. The weights are six numbers in `src/vad.rs`, so a
model trained elsewhere on labelled audio can replace them without touching the
rest of the code.

The six measurements, all taken after a 90 Hz high pass so rumble cannot pose as
a voice:

| Measurement | Weight | Why |
| --- | --- | --- |
| Level, against the room and against an absolute reference | +2.4 | Speech is louder than the room; the two references mean both a quiet studio and a recording that opens mid-sentence are handled |
| Spectral flatness | -4.5 | Hiss spreads energy evenly; a voice does not |
| Zero-crossing rate | -1.2 | High rates mean noise rather than voicing |
| Share of energy in 200-3400 Hz, centred | +1.6 | Voice lives in that band; mains hum does not |
| Spectral flux | +0.6 | Speech changes shape quickly |
| Periodicity | +2.2 | Voiced sound repeats across a pitch period; noise does not, however loud it is |

Segments start when the probability clears 0.62 for two frames, and end after
180 ms below 0.35, which keeps pauses inside a sentence from chopping it up.

## Across languages

The engine never sees words, so there is nothing English-specific to break.
That is a claim worth checking rather than asserting, so here it is measured on
real speech from fourteen languages: one FLEURS clip each, scored by
`tools/multilingual.py` against a plain frame-energy detector as a second
opinion.

| Language | Clip (s) | Speech ratio | Agreement with reference |
| --- | --- | --- | --- |
| Arabic (Egypt) | 8.2 | 0.967 | 0.904 |
| Mandarin Chinese | 10.4 | 0.447 | 0.973 |
| German | 17.9 | 0.488 | 0.950 |
| English | 10.6 | 0.577 | 0.933 |
| Hindi | 9.1 | 0.938 | 0.863 |
| Italian | 11.5 | 0.908 | 0.831 |
| Japanese | 10.4 | 0.997 | 0.193 |
| Korean | 12.5 | 0.639 | 0.852 |
| Russian | 16.9 | 0.763 | 0.838 |
| Swahili | 18.0 | 0.522 | 0.764 |
| Turkish | 14.2 | 0.583 | 0.893 |
| Vietnamese | 11.3 | 0.471 | 0.966 |
| Xhosa | 16.7 | 0.772 | 0.896 |
| Yoruba | 26.3 | 0.998 | 0.757 |

Speech is found in all fourteen, and the same build running on Render returns
identical figures to the local binary.

Japanese is the honest exception that needs explaining, because 0.193 looks like
a failure and is not one. That clip is loud and dense: its median frame sits at
-28 dB where English sits at -58, and it has almost no silence. Attenuating it
by 40 dB leaves the ratio at 0.995, so this is not the engine reacting to level;
there simply are no pauses for the reference detector to count. The reference
under-reports and the score collapses. Agreement is only as good as the second
opinion.

Level sensitivity was checked directly by re-running each clip 20 dB and 40 dB
quieter. Most barely move (Japanese 0.997/0.997, English 0.577/0.474, Mandarin
0.447/0.356); Yoruba is the most sensitive (0.998 to 0.751 at 20 dB). Gain
normalising before you send audio is cheap insurance if your recordings vary a
lot.

What this does not prove: FLEURS labels sentences, not speech start and stop
times, so these are agreement figures, not accuracy against human marks. A true
per-language accuracy number needs timestamped annotations, which this does not
have. Treat the table as evidence that no language falls over, not as a league
table.

## Speed

Measured on an 8-core Apple machine with `wg-bench`, sixty seconds of synthetic
audio:

```
wall clock     192.8 ms
real-time x    311x
```

Ten minutes of WAV over HTTP, start to finish including the upload, takes about
1.9 s. Per frame the work is one 512-point FFT plus a short autocorrelation
sweep, so a single core keeps up with several hundred simultaneous live streams.

There are no dependencies. `cargo build --release` compiles the whole thing in
about five seconds, and the container image is a few tens of megabytes.

## API

### `GET /health`

```json
{"status":"ok","engine":"whisperglow","version":"0.1.0"}
```

### `POST /v1/detect`

Body is the audio. Query parameters:

| Name | Values | Default |
| --- | --- | --- |
| `format` | `wav`, `pcm16`, `f32` | sniffed: WAV if the body starts with `RIFF`, otherwise `pcm16` |
| `rate` | any sample rate | `16000` |
| `channels` | any channel count, mixed to mono | `1` |
| `windows` | `1` to include per-frame probabilities | off |

WAV of 8, 16 or 32-bit integer and 32-bit float is read directly; anything else
is resampled to 16 kHz. Raw `pcm16` and `f32` must be little-endian.

Response:

```json
{
  "engine": "whisperglow",
  "version": "0.1.0",
  "sample_rate": 16000,
  "duration": 12.480,
  "speech_seconds": 7.120,
  "speech_ratio": 0.571,
  "segments": [{"start": 0.320, "end": 2.880, "confidence": 0.912}],
  "windows": [0.031, 0.058, 0.774]
}
```

Errors come back as `{"error": "..."}` with a 400.

Examples:

```sh
curl -X POST --data-binary @clip.wav -H 'Content-Type: audio/wav' \
  https://your-service.onrender.com/v1/detect

curl -X POST --data-binary @clip.raw \
  'https://your-service.onrender.com/v1/detect?format=pcm16&rate=48000&channels=2'
```

## Running it

```sh
cargo run --release            # listens on PORT, default 8080
cargo test                     # 18 tests, including the awkward audio cases
cargo run --release --bin wg-bench
cargo run --release --bin probe   # feature table for tuning against test signals
```

Checks that shaped the tuning, all covered by tests: silence, steady hiss, mains
hum, a voice that is already speaking at the first frame, speech over a noisy
floor, streamed frames matching a batch run.

Known limit: a very loud broadband rumble with little pitch structure can sit
near the entry threshold. If your audio is like that, raise `enter` or retune
`Weights::default()`; the `probe` binary prints the measurements to work from.

## Deploying to Render

The repository includes a Dockerfile and a `render.yaml` blueprint.

With the blueprint: create a new Blueprint on Render and point it at this
repository; the service, region, health check and free plan are already
described in `render.yaml`.

By hand: new Web Service, Docker runtime, health check path `/health`. Nothing
else to configure, because the service reads `PORT` and binds `0.0.0.0`. Free
instances sleep when idle, so the first request after a quiet spell waits for a
cold start.

## Why Rust, and not a custom language

The request that started this asked for the fastest possible implementation,
even a purpose-built language if that helped. A custom language was considered
and rejected, for reasons that hold up:

- Writing a language, a compiler and a runtime is months of work before the
  first line of detection exists, and every hour of it is spent on something
  other than detecting voice.
- A new language would not be faster here. The cost is arithmetic on arrays of
  floats, and Rust already compiles that to the same machine code a bespoke
  language would produce, with LLVM inlining and auto-vectorising the inner
  loops.
- Rust brings no garbage collector to pause mid-stream, no runtime to start,
  and no dependencies to install, which is where the real latency in a hosted
  service comes from.

What actually made this fast was the shape of the work: one FFT per frame
instead of a model forward pass, a fixed 320-sample frame, no allocation in the
hot path, and a binary that answers its first request immediately after boot.
