# webfoot-audio

**Clean-room `#![no_std]`, zero-dependency parser, software synthesizers, pattern decoder, WAV16 exporter, and SoundFont 2.04 (`.sf2`) builder for the Webfoot Technologies GBA Stereo DirectSound audio engine.**

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![no_std](https://img.shields.io/badge/no__std-compatible-success.svg)](#features)
[![MSRV](https://img.shields.io/badge/MSRV-1.81%2B-informational.svg)](#features)

> **Looking for a ready-to-use CLI?** You can scan GBA ROMs, extract WAV samples, and compile SoundFont (`.sf2`) banks directly from the command line using our **[gbakit](https://github.com/JidouGhost-TL/gbakit)** toolkit (`gbakit audio scan`, `gbakit audio export`, `gbakit audio soundfont`).

---

## Features

- **Zero External Dependencies**: Pure Rust (`MSRV 1.81`), empty `[dependencies]`, `#![no_std]` compatible (`alloc` optional), and `#![forbid(unsafe_code)]`.
- **Zero-String Binary Detection**: Single-pass `u32` scanner matching the engine's exact 480-byte 120-entry 18.14 fixed-point 12-TET pitch table (`PITCH_TABLE`) and stereo DirectSound hardware literal pool, classifying `RevA`, `RevB`, and `DualRev` (2-in-1 multicarts) via `WebfootVersion::detect_from_bytes` / `detect_details`.
- **Dual Synthesis Engines (`#![no_std]`)**:
  - **`AccuracySynth`**: Hardware-faithful `15,978 Hz` true-stereo DirectSound mixer (`15` music + `16` SFX voices, 18.14 fixed-point pitch accumulation, forward & bidirectional ping-pong looping, stereo gain panning, and GBA 8-bit stereo FIFO clamping).
  - **`StudioSynth`**: High-fidelity `48,000 Hz` `f32` stereo renderer with linear interpolation, forward & ping-pong loops, equal-power stereo panning, and guaranteed finite non-NaN output.
- **Hardened WAV16 & SoundFont 2.04 Export (`alloc`)**: Single-allocation streaming SF2 2.04 builder with `(rom_offset, len)` sample deduplication, a 32 MiB PCM cap (`MAX_TOTAL_PCM_BYTES`), monotonic collision-free GM preset numbering, and checked RIFF/SF2 arithmetic.
- **Bounded Pattern Decoder**: Zero-allocation `PatternIter` (`FusedIterator`) for Impulse-Tracker-style compressed pattern streams with per-row and per-pattern event caps.

---

## Supported Engine Revisions

| Revision | Song Header | Mask LUT | Sample Table | Notes |
|---|---|---|---|---|
| `Revision::RevA` | 12 bytes | Global 14-byte LUT | Shared global music table | Early singleton-state driver |
| `Revision::RevB` | 20 bytes | Per-song pointer | Per-song pointer | Object-oriented self-contained driver |
| `Revision::DualRev` | Both `RevA` & `RevB` | Both | Multiple instances | 2-in-1 multicart ROMs |

---

## Quickstart

```rust
use webfoot_audio::{
    AccuracySynth, Sample, SampleHeader, StudioSynth, WebfootVoice,
    GBA_ROM_BASE, HARDWARE_SAMPLE_RATE_HZ,
};

let pcm: [u8; 16] = [0, 24, 48, 72, 96, 120, 96, 72, 48, 24, 0, 232, 208, 184, 208, 232];
let sample = Sample {
    header: SampleHeader {
        pcm_ptr: GBA_ROM_BASE,
        flags: 0x01, // forward loop
        reserved: 0,
        loop_start: 0,
        length: pcm.len() as u16,
        sample_rate: 16_000,
    },
    rom_offset: 0,
    pcm: &pcm,
};

// Hardware-faithful 15,978 Hz stereo DirectSound synthesis
let synth = AccuracySynth::new(HARDWARE_SAMPLE_RATE_HZ);
let mut voice = WebfootVoice::trigger(&sample, 60, 64, 0);
let mut left_i16 = [0i16; 32];
let mut right_i16 = [0i16; 32];
synth.render_voice_stereo_i16(&sample, &mut voice, &mut left_i16, &mut right_i16);
assert!(left_i16.iter().any(|&s| s != 0));
assert_eq!(left_i16, right_i16);

// 48 kHz studio-quality stereo f32 rendering
let studio = StudioSynth::new(48_000);
let mut pos = 0.0f64;
let mut left_f32 = [0.0f32; 32];
let mut right_f32 = [0.0f32; 32];
studio.render_voice_f32(&sample, &mut pos, 16_000.0, 64, -32, &mut left_f32, &mut right_f32);
assert!(left_f32.iter().all(|s| s.is_finite()));
assert!(left_f32.iter().any(|&s| s != 0.0));
```

---

## Benchmarks

```sh
cargo bench --bench bench_audio
```

| Benchmark | Measured Throughput |
|---|---:|
| `detect` (16 MiB ROM) | ~20,104 MiB/s (0.80 ms) |
| `parse` (16 MiB ROM, 16 samples) | ~3,483 MiB/s (4.59 ms) |
| `export_wav_native` (4 KiB PCM8) | ~23,371 MiB/s (0.17 µs) |
| `build_sf2` (16 samples, 64 KiB PCM) | ~24,562 MiB/s (2.54 µs) |
| `PatternIter` decode (2,113 bytes) | ~1,070 MiB/s (1.88 µs) |
| `AccuracySynth::mix_voice` (fwd loop, 1,024f) | ~588.6 MSamples/s |
| `AccuracySynth::mix_voice` (ping-pong, 1,024f) | ~595.9 MSamples/s |
| `AccuracySynth::finalize_i16_stereo` (1,024f) | ~9.64 GSamples/s |
| `StudioSynth::render_voice_f32` (48 kHz stereo, 1,024f) | ~443.3 MSamples/s |

---

## Community & Support

Come discuss GBA reverse engineering, audio synthesis, and tooling — or report issues and ask for help on your own project: https://discord.gg/khwxFSVNrS

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))
