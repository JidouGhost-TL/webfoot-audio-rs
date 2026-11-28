//! Clean-room `#![no_std]` parser, software synthesizers, pattern decoder, WAV16 exporter,
//! and `SoundFont` 2.04 builder for the Webfoot Technologies GBA Stereo `DirectSound` audio engine.
//!
//! # Architecture Overview
//! - True stereo `DirectSound` output: `FIFO_A` (`0x040000A0`, Left, DMA1 `0xB660`) and
//!   `FIFO_B` (`0x040000A4`, Right, DMA2 `0xB660`/`0xF660`), configured with
//!   `SOUNDCNT_H = 0x9A0E` (100% `DirectSound` A Left + B Right, both clocked by Timer 0).
//! - Sample clock: Timer 0 reload `0xFBE6` (`-1050` cycles -> `15,978.30 Hz` hardware rate;
//!   nominal engine rate `16,000 Hz`, tick formula `40,000 / BPM`, pitch scale `4195 / 4096`).
//! - 15-channel Impulse-Tracker-style compressed pattern sequencer + 16-channel SFX mixer,
//!   using 18.14 fixed-point pitch accumulation and signed 8-bit PCM samples with forward and
//!   bidirectional (ping-pong) loop support.
//! - 12-byte sample descriptors (`pcm_ptr`, `flags`, `reserved`, `loop_start`, `length`,
//!   `sample_rate` in Hz) arranged in contiguous tables for both music and SFX banks.
//! - Supports both `RevA` (12-byte song headers + global mask LUT) and `RevB`
//!   (20-byte self-contained song headers with per-song sample table and mask LUT pointers),
//!   as well as dual-engine / 2-in-1 multicart ROMs containing multiple engine instances.
//!
//! # Quickstart
//!
//! ```rust
//! use webfoot_audio::{
//!     AccuracySynth, Sample, SampleHeader, StudioSynth, WebfootVoice,
//!     HARDWARE_SAMPLE_RATE_HZ, GBA_ROM_BASE,
//! };
//!
//! let pcm: [u8; 16] = [0, 24, 48, 72, 96, 120, 96, 72, 48, 24, 0, 232, 208, 184, 208, 232];
//! let sample = Sample {
//!     header: SampleHeader {
//!         pcm_ptr: GBA_ROM_BASE,
//!         flags: 0x01, // forward loop
//!         reserved: 0,
//!         loop_start: 0,
//!         length: pcm.len() as u16,
//!         sample_rate: 16_000,
//!     },
//!     rom_offset: 0,
//!     pcm: &pcm,
//! };
//!
//! // Hardware-faithful 15,978 Hz stereo DirectSound synthesis
//! let synth = AccuracySynth::new(HARDWARE_SAMPLE_RATE_HZ);
//! let mut voice = WebfootVoice::trigger(&sample, 60, 64, 0);
//! let mut left_i16 = [0i16; 32];
//! let mut right_i16 = [0i16; 32];
//! synth.render_voice_stereo_i16(&sample, &mut voice, &mut left_i16, &mut right_i16);
//! assert!(left_i16.iter().any(|&s| s != 0));
//! assert_eq!(left_i16, right_i16);
//!
//! // 48 kHz studio-quality stereo f32 rendering
//! let studio = StudioSynth::new(48_000);
//! let mut pos = 0.0f64;
//! let mut left_f32 = [0.0f32; 32];
//! let mut right_f32 = [0.0f32; 32];
//! studio.render_voice_f32(&sample, &mut pos, 16_000.0, 64, -32, &mut left_f32, &mut right_f32);
//! assert!(left_f32.iter().all(|s| s.is_finite()));
//! assert!(left_f32.iter().any(|&s| s != 0.0));
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod detect;
pub mod parse;
pub mod seq;
pub mod synth;

#[cfg(feature = "alloc")]
pub mod export;

pub use detect::{
    detect, detect_details, Detection, Revision, WebfootVersion, MAX_ENGINE_INSTANCES, PITCH_TABLE,
};
pub use parse::{
    parse, Error, Result, Sample, SampleHeader, SampleTableKind, SampleTableSummary, SongEntry,
    SongFormat, WebfootAudio, MAX_GBA_ROM_BYTES, MAX_SAMPLE_TABLES, MAX_SONGS,
};
pub use seq::{effect_letter, PatternEvent, PatternIter, MAX_PATTERN_EVENTS, MAX_ROW_EVENTS};
pub use synth::{
    compute_pitch_step, compute_stereo_gains, finalize_sample_dma8, note_to_playback_hz,
    samples_per_tick, AccuracySynth, StudioSynth, WebfootVoice, DEFAULT_MASTER_VOLUME, FP14_ONE,
    FP14_SHIFT, HARDWARE_SAMPLE_RATE_HZ, MAX_CHANNEL_VOLUME, TOTAL_VOICES,
};

#[cfg(feature = "alloc")]
pub use export::{
    build_sf2, export_wav, export_wav_native, MAX_TOTAL_PCM_BYTES, MAX_WAV_SAMPLE_RATE_HZ,
    SF2_MAX_INAM_BYTES,
};

/// GBA ROM base address in the ARM7TDMI memory map.
pub const GBA_ROM_BASE: u32 = 0x0800_0000;

/// Nominal stereo mixer sample rate in Hz (`40,000 / 2.5 = 16,000 Hz`; hardware Timer 0
/// reload `0xFBE6` yields `16,777,216 / 1050 = 15,978.30 Hz`).
pub const MIXER_SAMPLE_RATE_HZ: u32 = 16_000;

/// Timer 0 reload register (`TM0CNT_L`) value used by the stereo `DirectSound` driver.
pub const TIMER0_RELOAD: u16 = 0xFBE6;

/// `SOUNDCNT_H` value enabling stereo `DirectSound` A (Left) and B (Right) at 100% on Timer 0.
pub const SOUNDCNT_H_STEREO: u16 = 0x9A0E;

/// `DMA1CNT_H` / `DMA2CNT_H` control value for 32-bit repeating Sound FIFO DMA.
pub const DMA_FIFO_CTRL: u16 = 0xB660;

/// Number of tracker music channels mixed per song.
pub const MUSIC_CHANNELS: usize = 15;

/// Number of sound effect (SFX) voice channels.
pub const SFX_CHANNELS: usize = 16;

/// MIDI root key corresponding to unity pitch (`0x00004000` at index 60 in [`PITCH_TABLE`]).
pub const ROOT_KEY: u8 = 60;
