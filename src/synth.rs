//! Clean-room `#![no_std]` software synthesizers for the Webfoot Technologies GBA Stereo
//! `DirectSound` audio engine.
//!
//! Provides two synthesis pipelines:
//! - [`AccuracySynth`]: Hardware-faithful true-stereo `DirectSound` mixer (`15,978 Hz` Timer 0
//!   rate, `15` music + `16` SFX voices, 18.14 fixed-point pitch accumulation, forward and
//!   bidirectional ping-pong looping, stereo gain panning, and GBA 8-bit stereo FIFO clamping).
//! - [`StudioSynth`]: High-fidelity `48,000 Hz` `f32` stereo renderer with linear interpolation,
//!   forward and bidirectional looping, equal-power stereo panning, and guaranteed finite output.

use crate::detect::PITCH_TABLE;
use crate::parse::Sample;
use crate::{MIXER_SAMPLE_RATE_HZ, MUSIC_CHANNELS, SFX_CHANNELS};

/// Hardware Timer 0 sample rate in Hz (`16,777,216 / 1050 = 15,978.30 Hz`, `TM0CNT_L = 0xFBE6`).
pub const HARDWARE_SAMPLE_RATE_HZ: u32 = 15_978;

/// Fixed-point fractional shift for 18.14 sample positions (`1.0` sample = `0x4000`).
pub const FP14_SHIFT: u32 = 14;

/// Fixed-point unity step (`1.0` in 18.14 format = `16,384`).
pub const FP14_ONE: u32 = 1 << FP14_SHIFT;

/// Maximum per-channel volume (`64`).
pub const MAX_CHANNEL_VOLUME: u8 = 64;

/// Default master volume (`64`).
pub const DEFAULT_MASTER_VOLUME: u8 = 64;

/// Total software-mixed voice capacity (`15` music + `16` SFX = `31` voices).
pub const TOTAL_VOICES: usize = MUSIC_CHANNELS + SFX_CHANNELS;

/// Computes the Webfoot 18.14 fixed-point pitch step per output frame:
///
/// `step = (4195 * ((sample_rate * note_period) >> 14) + 2047) >> 12`
///
/// where `note_period = PITCH_TABLE[note.min(119)]`, `4195` (`0x1063`) scales from the
/// nominal `16,000 Hz` sample rate into 18.14 fixed-point, and `2047` applies half-LSB rounding.
#[inline]
#[must_use]
pub const fn compute_pitch_step(sample_rate: u16, note: u8) -> u32 {
    let idx = if note >= 120 { 119 } else { note as usize };
    let note_period = PITCH_TABLE[idx] as u64;
    let scaled = ((sample_rate as u64) * note_period) >> FP14_SHIFT;
    ((4195 * scaled + 2047) >> 12) as u32
}

/// Computes Webfoot stereo mixer gains `(left_gain, right_gain)`:
///
/// - `left_gain  = (channel_vol * master_vol * (64 - pan)) >> 10`
/// - `right_gain = (channel_vol * master_vol * (64 + pan)) >> 10`
///
/// `pan` is clamped to `-64..=64` (`-64` = hard left, `0` = center, `+64` = hard right).
#[inline]
#[must_use]
pub const fn compute_stereo_gains(channel_vol: u8, master_vol: u8, pan: i8) -> (i32, i32) {
    let p = if pan < -64 {
        -64
    } else if pan > 64 {
        64
    } else {
        pan
    } as i32;
    let cv = channel_vol as i32;
    let mv = master_vol as i32;
    let left = (cv * mv * (64 - p)) >> 10;
    let right = (cv * mv * (64 + p)) >> 10;
    (left, right)
}

/// Computes the number of mixer frames per tracker tick (`40,000 / bpm`).
///
/// Returns `0` if `bpm == 0`.
#[inline]
#[must_use]
pub const fn samples_per_tick(bpm: u8) -> u32 {
    if bpm == 0 {
        return 0;
    }
    40_000 / (bpm as u32)
}

/// Clamps a signed 16-bit intermediate mix sample (`>> 4`) to a signed 8-bit GBA `DirectSound`
/// FIFO byte (`[-128, +127]`).
#[inline]
#[must_use]
pub const fn finalize_sample_dma8(acc: i16) -> i8 {
    let shifted = (acc as i32) >> 4;
    if shifted < -128 {
        -128
    } else if shifted > 127 {
        127
    } else {
        shifted as i8
    }
}

/// Active voice state for [`AccuracySynth`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WebfootVoice {
    /// Current 18.14 fixed-point sample position (`integer_index = pos_fp >> 14`).
    pub pos_fp: u32,
    /// 18.14 fixed-point pitch step per output frame.
    pub pitch_step: u32,
    /// Loop start position in 18.14 fixed-point (`loop_start << 14`).
    pub loop_start_fp: u32,
    /// Channel volume (`0..=64`).
    pub volume: u8,
    /// Stereo pan (`-64..=64`: `-64` hard left, `0` center, `+64` hard right).
    pub pan: i8,
    /// Loop enable flag (`flags & 0x01 != 0`).
    pub looped: bool,
    /// Bidirectional (ping-pong) loop enable flag (`flags & 0x02 != 0`).
    pub ping_pong: bool,
    /// Runtime reverse-playback direction flag (`flags & 0x04 != 0` during ping-pong).
    pub reverse: bool,
    /// Whether this voice is currently active.
    pub active: bool,
}

impl Default for WebfootVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl WebfootVoice {
    /// Creates an inactive default voice.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pos_fp: 0,
            pitch_step: FP14_ONE,
            loop_start_fp: 0,
            volume: MAX_CHANNEL_VOLUME,
            pan: 0,
            looped: false,
            ping_pong: false,
            reverse: false,
            active: false,
        }
    }

    /// Triggers a voice for `sample` at MIDI `note` (`0..=119`), `volume` (`0..=64`),
    /// and `pan` (`-64..=64`).
    #[inline]
    #[must_use]
    pub const fn trigger(sample: &Sample<'_>, note: u8, volume: u8, pan: i8) -> Self {
        let rate = if sample.header.sample_rate == 0 {
            MIXER_SAMPLE_RATE_HZ as u16
        } else {
            sample.header.sample_rate
        };
        let looped = sample.header.is_looped();
        let ping_pong = looped && sample.header.is_ping_pong();
        let loop_start_fp = if looped {
            (sample.header.loop_start as u32) << FP14_SHIFT
        } else {
            0
        };
        let clamped_vol = if volume > MAX_CHANNEL_VOLUME {
            MAX_CHANNEL_VOLUME
        } else {
            volume
        };
        let clamped_pan = if pan < -64 {
            -64
        } else if pan > 64 {
            64
        } else {
            pan
        };
        Self {
            pos_fp: 0,
            pitch_step: compute_pitch_step(rate, note),
            loop_start_fp,
            volume: clamped_vol,
            pan: clamped_pan,
            looped,
            ping_pong,
            reverse: false,
            active: !sample.pcm.is_empty(),
        }
    }

    /// Creates an active voice with explicit raw 18.14 `pitch_step`, `volume`, `pan`, and loop flags.
    #[inline]
    #[must_use]
    pub const fn with_raw_params(
        pitch_step: u32,
        volume: u8,
        pan: i8,
        loop_start: u16,
        looped: bool,
        ping_pong: bool,
    ) -> Self {
        Self {
            pos_fp: 0,
            pitch_step,
            loop_start_fp: if looped {
                (loop_start as u32) << FP14_SHIFT
            } else {
                0
            },
            volume,
            pan,
            looped,
            ping_pong: looped && ping_pong,
            reverse: false,
            active: true,
        }
    }

    /// Stops this voice immediately.
    #[inline]
    pub const fn stop(&mut self) {
        self.active = false;
    }
}

/// Hardware-faithful true-stereo `DirectSound` software mixer for the Webfoot audio engine.
///
/// Models the engine's `15` tracker music channels + `16` SFX channels (`31` total voices),
/// `15,978 Hz` Timer 0 sample clock, 18.14 fixed-point pitch accumulation, forward and
/// bidirectional ping-pong loops, stereo panning, and GBA 8-bit stereo FIFO clamping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccuracySynth {
    /// Output sample rate in Hz (default [`HARDWARE_SAMPLE_RATE_HZ`] = `15,978 Hz`).
    pub sample_rate: u32,
    /// Master volume (`0..=64`, default `64`).
    pub master_volume: u8,
    /// 15 music channel voice slots.
    pub music_voices: [WebfootVoice; MUSIC_CHANNELS],
    /// 16 SFX channel voice slots.
    pub sfx_voices: [WebfootVoice; SFX_CHANNELS],
}

impl Default for AccuracySynth {
    fn default() -> Self {
        Self::new(HARDWARE_SAMPLE_RATE_HZ)
    }
}

impl AccuracySynth {
    /// Creates a new `AccuracySynth` at `sample_rate` Hz with all 31 voice slots idle.
    #[inline]
    #[must_use]
    pub const fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            master_volume: DEFAULT_MASTER_VOLUME,
            music_voices: [WebfootVoice::new(); MUSIC_CHANNELS],
            sfx_voices: [WebfootVoice::new(); SFX_CHANNELS],
        }
    }

    /// Triggers a note on music channel `ch` (`0..15`). Returns `false` if `ch >= 15`.
    pub fn trigger_music(&mut self, ch: usize, sample: &Sample<'_>, note: u8, volume: u8, pan: i8) -> bool {
        let Some(slot) = self.music_voices.get_mut(ch) else {
            return false;
        };
        *slot = WebfootVoice::trigger(sample, note, volume, pan);
        slot.active
    }

    /// Triggers a sound effect on the first idle SFX channel (`0..16`), or steals slot 0 if full.
    /// Returns the allocated SFX channel index.
    pub fn trigger_sfx(&mut self, sample: &Sample<'_>, note: u8, volume: u8, pan: i8) -> usize {
        let idx = self
            .sfx_voices
            .iter()
            .position(|v| !v.active)
            .unwrap_or(0);
        self.sfx_voices[idx] = WebfootVoice::trigger(sample, note, volume, pan);
        idx
    }

    /// Returns the number of currently active voices across music and SFX slots.
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.music_voices.iter().filter(|v| v.active).count()
            + self.sfx_voices.iter().filter(|v| v.active).count()
    }

    /// Mixes a single [`Sample`] voice into stereo 16-bit intermediate mix buffers (`acc_left`,
    /// `acc_right`).
    ///
    /// When `clear_first` is `true`, both accumulators are zeroed before mixing.
    pub fn mix_voice(
        &self,
        sample: &Sample<'_>,
        voice: &mut WebfootVoice,
        acc_left: &mut [i16],
        acc_right: &mut [i16],
        clear_first: bool,
    ) {
        let len = acc_left.len().min(acc_right.len());
        if clear_first {
            acc_left[..len].fill(0);
            acc_right[..len].fill(0);
        }
        if len == 0 || !voice.active || sample.pcm.is_empty() {
            return;
        }
        let (gain_l, gain_r) = compute_stereo_gains(voice.volume, self.master_volume, voice.pan);
        Self::mix_pcm8(
            sample.pcm,
            voice,
            gain_l,
            gain_r,
            &mut acc_left[..len],
            &mut acc_right[..len],
        );
    }

    /// Mixes raw signed 8-bit PCM bytes into stereo `i16` accumulators using Webfoot's 18.14
    /// fixed-point pitch accumulator with one-shot, forward loop, and ping-pong loop support.
    pub fn mix_pcm8(
        pcm: &[u8],
        voice: &mut WebfootVoice,
        gain_l: i32,
        gain_r: i32,
        acc_left: &mut [i16],
        acc_right: &mut [i16],
    ) {
        let len = acc_left.len().min(acc_right.len());
        let pcm_len = pcm.len();
        if len == 0 || pcm_len == 0 || !voice.active {
            return;
        }
        let Ok(pcm_len_u32) = u32::try_from(pcm_len) else {
            voice.active = false;
            return;
        };
        let Some(end_fp) = pcm_len_u32.checked_shl(FP14_SHIFT) else {
            voice.active = false;
            return;
        };

        let step = voice.pitch_step;
        let looped = voice.looped && voice.loop_start_fp < end_fp;
        let ping_pong = looped && voice.ping_pong;
        let loop_start_fp = if looped { voice.loop_start_fp } else { 0 };
        let loop_len_fp = end_fp.saturating_sub(loop_start_fp);

        let mut pos_fp = voice.pos_fp;
        let mut reverse = voice.reverse;

        for (dl, dr) in acc_left[..len].iter_mut().zip(acc_right[..len].iter_mut()) {
            let idx = (pos_fp >> FP14_SHIFT) as usize;
            let Some(&raw) = pcm.get(idx) else {
                voice.active = false;
                voice.pos_fp = pos_fp;
                voice.reverse = reverse;
                return;
            };
            let s8 = i32::from(raw as i8);
            let add_l = (s8.wrapping_mul(gain_l)) >> 4;
            let add_r = (s8.wrapping_mul(gain_r)) >> 4;
            *dl = i32::from(*dl).saturating_add(add_l).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            *dr = i32::from(*dr).saturating_add(add_r).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;

            if !advance_fp14(
                &mut pos_fp,
                &mut reverse,
                step,
                loop_start_fp,
                end_fp,
                loop_len_fp,
                looped,
                ping_pong,
            ) {
                voice.active = false;
                voice.pos_fp = end_fp;
                voice.reverse = false;
                return;
            }
        }

        voice.pos_fp = pos_fp;
        voice.reverse = reverse;
    }

    /// Finalizes stereo 16-bit intermediate mix buffers into signed 8-bit GBA `DirectSound`
    /// FIFO streams (`FIFO_A` Left and `FIFO_B` Right), applying `>> 4` and `[-128, +127]` clamping.
    pub fn finalize_dma8_stereo(
        acc_left: &[i16],
        acc_right: &[i16],
        out_left: &mut [i8],
        out_right: &mut [i8],
    ) {
        let len = acc_left
            .len()
            .min(acc_right.len())
            .min(out_left.len())
            .min(out_right.len());
        for i in 0..len {
            out_left[i] = finalize_sample_dma8(acc_left[i]);
            out_right[i] = finalize_sample_dma8(acc_right[i]);
        }
    }

    /// Finalizes stereo 16-bit intermediate mix buffers into quantized 16-bit stereo PCM
    /// matching GBA 8-bit `DirectSound` FIFO output (`(dma8 as i16) << 8`).
    pub fn finalize_i16_stereo(
        acc_left: &[i16],
        acc_right: &[i16],
        out_left: &mut [i16],
        out_right: &mut [i16],
    ) {
        let len = acc_left
            .len()
            .min(acc_right.len())
            .min(out_left.len())
            .min(out_right.len());
        for i in 0..len {
            out_left[i] = i16::from(finalize_sample_dma8(acc_left[i])) << 8;
            out_right[i] = i16::from(finalize_sample_dma8(acc_right[i])) << 8;
        }
    }

    /// Convenience helper: mixes a single voice and finalizes directly to quantized stereo `i16`.
    pub fn render_voice_stereo_i16(
        &self,
        sample: &Sample<'_>,
        voice: &mut WebfootVoice,
        out_left: &mut [i16],
        out_right: &mut [i16],
    ) {
        let len = out_left.len().min(out_right.len());
        self.mix_voice(sample, voice, &mut out_left[..len], &mut out_right[..len], true);
        for i in 0..len {
            out_left[i] = i16::from(finalize_sample_dma8(out_left[i])) << 8;
            out_right[i] = i16::from(finalize_sample_dma8(out_right[i])) << 8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn advance_fp14(
    pos_fp: &mut u32,
    reverse: &mut bool,
    step: u32,
    loop_start_fp: u32,
    end_fp: u32,
    loop_len_fp: u32,
    looped: bool,
    ping_pong: bool,
) -> bool {
    if !ping_pong {
        let next = pos_fp.saturating_add(step);
        if next < end_fp {
            *pos_fp = next;
            return true;
        }
        if !looped || loop_len_fp == 0 {
            return false;
        }
        let overshoot = next - end_fp;
        *pos_fp = loop_start_fp + (overshoot % loop_len_fp);
        return true;
    }

    if loop_len_fp == 0 {
        return false;
    }
    let cycle = u64::from(loop_len_fp) * 2;
    if !*reverse {
        let next = u64::from(*pos_fp) + u64::from(step);
        if next < u64::from(end_fp) {
            *pos_fp = next as u32;
            return true;
        }
        let overshoot = next - u64::from(end_fp);
        let rem = overshoot % cycle;
        if rem < u64::from(loop_len_fp) {
            *reverse = true;
            *pos_fp = (u64::from(end_fp) - 1 - rem) as u32;
        } else {
            *reverse = false;
            *pos_fp = (u64::from(loop_start_fp) + (rem - u64::from(loop_len_fp))) as u32;
        }
    } else {
        let cur = u64::from(*pos_fp);
        let target = u64::from(loop_start_fp) + u64::from(step);
        if cur >= target {
            *pos_fp = (cur - u64::from(step)) as u32;
            return true;
        }
        let undershoot = target - cur;
        let rem = undershoot % cycle;
        if rem < u64::from(loop_len_fp) {
            *reverse = false;
            *pos_fp = (u64::from(loop_start_fp) + rem) as u32;
        } else {
            *reverse = true;
            *pos_fp = (u64::from(end_fp) - 1 - (rem - u64::from(loop_len_fp))) as u32;
        }
    }
    true
}

// ============================================================================
// StudioSynth (48 kHz f32 Linear-Interpolated Equal-Power Stereo Renderer)
// ============================================================================

/// Computes the playback frequency in Hz for a Webfoot [`Sample`] descriptor rate at MIDI `note`
/// (`0..=119`), using [`PITCH_TABLE`] (`note 60 = 1.0x`).
#[inline]
#[must_use]
pub fn note_to_playback_hz(sample_rate: u16, note: u8) -> f64 {
    let rate = if sample_rate == 0 {
        f64::from(MIXER_SAMPLE_RATE_HZ)
    } else {
        f64::from(sample_rate)
    };
    let idx = usize::from(note.min(119));
    let scale = f64::from(PITCH_TABLE[idx]) / f64::from(FP14_ONE);
    rate * scale
}

const fn sin_f64(mut x: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let half_pi = core::f64::consts::FRAC_PI_2;
    let two_pi = 2.0 * pi;
    while x > pi {
        x -= two_pi;
    }
    while x < -pi {
        x += two_pi;
    }
    if x > half_pi {
        x = pi - x;
    } else if x < -half_pi {
        x = -pi - x;
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut n = 1.0f64;
    let mut sign = -1.0f64;
    let mut i = 0;
    while i < 8 {
        term *= x2 / ((n + 1.0) * (n + 2.0));
        sum += sign * term;
        sign = -sign;
        n += 2.0;
        i += 1;
    }
    sum
}

const fn cos_f64(x: f64) -> f64 {
    sin_f64(x + core::f64::consts::FRAC_PI_2)
}

#[inline]
fn floor_nonneg(x: f64) -> f64 {
    (x as u64) as f64
}

/// High-fidelity `48,000 Hz` `f32` studio stereo renderer with linear interpolation,
/// forward and bidirectional (ping-pong) loop support, equal-power stereo panning,
/// and guaranteed finite non-NaN output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StudioSynth {
    /// Output sample rate in Hz (default `48,000`).
    pub sample_rate: u32,
}

impl Default for StudioSynth {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl StudioSynth {
    /// Creates a new `StudioSynth` at `sample_rate` Hz.
    #[inline]
    #[must_use]
    pub const fn new(sample_rate: u32) -> Self {
        Self { sample_rate }
    }

    /// Renders a [`Sample`] voice into stereo `f32` buffers (accumulating) with linear
    /// interpolation and equal-power stereo panning.
    ///
    /// - `pos`: current fractional sample position (advanced in place; non-finite or negative
    ///   values are ignored so output is always finite).
    /// - `pitch_hz`: playback frequency in Hz (e.g. from [`note_to_playback_hz`]).
    /// - `volume`: `0..=64` (`64` = unity gain).
    /// - `pan`: `-64..=64` (`-64` = hard left, `0` = center, `+64` = hard right).
    #[allow(clippy::too_many_arguments)]
    pub fn render_voice_f32(
        &self,
        sample: &Sample<'_>,
        pos: &mut f64,
        pitch_hz: f64,
        volume: u8,
        pan: i8,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let len = out_left.len().min(out_right.len());
        if len == 0
            || sample.pcm.is_empty()
            || self.sample_rate == 0
            || !pos.is_finite()
            || !pitch_hz.is_finite()
            || pitch_hz <= 0.0
            || *pos < 0.0
        {
            return;
        }

        let step = pitch_hz / f64::from(self.sample_rate);
        if !step.is_finite() || step <= 0.0 {
            return;
        }

        let vol_norm = f64::from(volume.min(MAX_CHANNEL_VOLUME)) / f64::from(MAX_CHANNEL_VOLUME);
        let pan_norm = (f64::from(pan.clamp(-64, 64)) + 64.0) / 128.0;
        let angle = pan_norm * core::f64::consts::FRAC_PI_2;
        // Fold 1/128 i8 normalization into stereo channel gains.
        let gain_l = (vol_norm * cos_f64(angle) * (1.0 / 128.0)) as f32;
        let gain_r = (vol_norm * sin_f64(angle) * (1.0 / 128.0)) as f32;

        let pcm = sample.pcm;
        let pcm_len = pcm.len();
        let looped = sample.header.is_looped() && usize::from(sample.header.loop_start) < pcm_len;
        let ping_pong = looped && sample.header.is_ping_pong();
        let loop_start = if looped {
            usize::from(sample.header.loop_start)
        } else {
            0
        };
        let loop_len = pcm_len.saturating_sub(loop_start);
        let pcm_end = pcm_len as f64;
        let loop_start_f = loop_start as f64;
        let loop_len_f = loop_len as f64;
        let mut cur = *pos;

        for (dl, dr) in out_left[..len].iter_mut().zip(out_right[..len].iter_mut()) {
            if !looped {
                if cur >= pcm_end {
                    cur = pcm_end;
                    break;
                }
                let idx0 = (cur as usize).min(pcm_len - 1);
                let idx1 = (idx0 + 1).min(pcm_len - 1);
                let frac = (cur - floor_nonneg(cur)) as f32;
                let s0 = f32::from(pcm[idx0] as i8);
                let s1 = f32::from(pcm[idx1] as i8);
                let val = s0 + (s1 - s0) * frac;
                *dl += val * gain_l;
                *dr += val * gain_r;
                cur += step;
            } else if !ping_pong {
                if cur >= pcm_end {
                    let over = cur - pcm_end;
                    cur = loop_start_f + (over % loop_len_f);
                }
                let idx0 = (cur as usize).min(pcm_len - 1);
                let idx1 = if idx0 + 1 < pcm_len {
                    idx0 + 1
                } else {
                    loop_start
                };
                let frac = (cur - floor_nonneg(cur)) as f32;
                let s0 = f32::from(pcm[idx0] as i8);
                let s1 = f32::from(pcm[idx1] as i8);
                let val = s0 + (s1 - s0) * frac;
                *dl += val * gain_l;
                *dr += val * gain_r;
                cur += step;
            } else {
                // Bidirectional ping-pong loop mapped onto a virtual 2 * loop_len cycle.
                let mapped = if cur < loop_start_f {
                    cur
                } else {
                    let rel = (cur - loop_start_f) % (2.0 * loop_len_f);
                    if rel < loop_len_f {
                        loop_start_f + rel
                    } else {
                        (pcm_end - 1.0 - (rel - loop_len_f)).max(loop_start_f)
                    }
                };
                let idx0 = (mapped as usize).min(pcm_len - 1);
                let idx1 = (idx0 + 1).min(pcm_len - 1);
                let frac = (mapped - floor_nonneg(mapped)) as f32;
                let s0 = f32::from(pcm[idx0] as i8);
                let s1 = f32::from(pcm[idx1] as i8);
                let val = s0 + (s1 - s0) * frac;
                *dl += val * gain_l;
                *dr += val * gain_r;
                cur += step;
            }
        }

        if looped && loop_len_f > 0.0 && cur >= pcm_end {
            let period = if ping_pong { 2.0 * loop_len_f } else { loop_len_f };
            cur = loop_start_f + ((cur - loop_start_f) % period);
        }
        *pos = cur;
    }
}
