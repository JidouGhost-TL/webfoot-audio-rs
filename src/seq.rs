//! Impulse-Tracker-style compressed pattern decoder for the Webfoot Technologies engine.
//!
//! Each pattern begins with a single `u8` row count (`rows`), followed by `rows` row records.
//! Each row consists of zero or more channel events terminated by a `0x00` byte:
//! - Control byte `b`:
//!   - `channel = (b & 0x0F) - 1` (`0..=14`, for the 15 music channels)
//!   - `mode = b >> 4`:
//!     - `0`: read explicit 1-byte `mask` from stream and store in `last_mask[channel]`
//!     - `1`: reuse `last_mask[channel]`
//!     - `2..=15`: look up `mask = mask_lut[mode - 2]` (14-entry per-song or global table)
//! - Payload bytes controlled by `mask`:
//!   - bit 0 (`0x01`): read `note: u8` (`0..=119` pitch-table index, `0xFF` = key-off)
//!   - bit 1 (`0x02`): read `instrument: u8` (sample index into song's sample table)
//!   - bit 2 (`0x04`): read `volume: u8` (`0..=64`)
//!   - bit 3 (`0x08`): read `effect: u8` and `effect_param: u8`
//! - High nibble bits (`0x10`, `0x20`, `0x40`, `0x80`) instruct the runtime to reuse the
//!   channel's previously latched note, instrument, volume, or effect respectively.

use core::iter::FusedIterator;

use crate::MUSIC_CHANNELS;

/// Maximum number of channel events decoded in a single row before terminating iteration.
///
/// Prevents denial-of-service loops on malformed patterns missing row-terminator bytes.
pub const MAX_ROW_EVENTS: usize = 64;

/// Maximum total number of events decoded from a single pattern before terminating iteration.
pub const MAX_PATTERN_EVENTS: usize = 16_384;

/// A single decoded channel event within a Webfoot tracker pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatternEvent {
    /// Zero-based row index within the pattern.
    pub row: u8,
    /// Zero-based channel index (`0..15`).
    pub channel: u8,
    /// Full 8-bit event mask (low nibble = inline fields, high nibble = latch-reuse flags).
    pub mask: u8,
    /// Inline note byte if `mask & 0x01 != 0` (`0..=119` or `0xFF` key-off).
    pub note: Option<u8>,
    /// Inline instrument/sample index if `mask & 0x02 != 0`.
    pub instrument: Option<u8>,
    /// Inline volume (`0..=64`) if `mask & 0x04 != 0`.
    pub volume: Option<u8>,
    /// Inline `(effect_id, effect_param)` pair if `mask & 0x08 != 0`.
    pub effect: Option<(u8, u8)>,
}

/// Maps a Webfoot/IT numeric effect ID (`1..=26`) to its ASCII effect letter (`'A'..='Z'`).
///
/// Key effects verified in the engine jump table:
/// - `1` (`'A'`): Set Speed (ticks per row)
/// - `2` (`'B'`): Position Jump
/// - `4` (`'D'`): Volume Slide
/// - `5` (`'E'`): Pitch Slide Down
/// - `6` (`'F'`): Pitch Slide Up
/// - `7` (`'G'`): Tone Portamento
/// - `8` (`'H'`): Vibrato
/// - `11` (`'K'`): Vibrato + Volume Slide
/// - `12` (`'L'`): Tone Portamento + Volume Slide
/// - `15` (`'O'`): Sample Offset (`param * 256` samples)
/// - `17` (`'Q'`): Retrigger Note
/// - `20` (`'T'`): Set Tempo (BPM)
/// - `21` (`'U'`): Fine Vibrato
/// - `24` (`'X'`): Set Panning
#[must_use]
pub const fn effect_letter(effect_id: u8) -> Option<char> {
    if effect_id >= 1 && effect_id <= 26 {
        Some((b'A' + (effect_id - 1)) as char)
    } else {
        None
    }
}

/// Zero-allocation iterator decoding all [`PatternEvent`] records in a compressed pattern.
///
/// Bounded by [`MAX_ROW_EVENTS`] per row and [`MAX_PATTERN_EVENTS`] per pattern so
/// malformed or adversarial streams always terminate cleanly.
#[derive(Debug, Clone)]
pub struct PatternIter<'a> {
    data: &'a [u8],
    pos: usize,
    total_rows: u8,
    current_row: u8,
    row_events: usize,
    total_events: usize,
    mask_lut: [u8; 14],
    last_mask: [u8; MUSIC_CHANNELS],
    done: bool,
}

impl<'a> PatternIter<'a> {
    /// Creates a new pattern decoder starting at the pattern's leading row-count byte.
    #[must_use]
    pub fn new(pattern_data: &'a [u8], mask_lut: [u8; 14]) -> Self {
        let total_rows = pattern_data.first().copied().unwrap_or(0);
        let done = total_rows == 0 || pattern_data.len() <= 1;
        Self {
            data: pattern_data,
            pos: 1,
            total_rows,
            current_row: 0,
            row_events: 0,
            total_events: 0,
            mask_lut,
            last_mask: [0u8; MUSIC_CHANNELS],
            done,
        }
    }

    /// Returns the total number of rows declared in the pattern header byte.
    #[must_use]
    pub const fn total_rows(&self) -> u8 {
        self.total_rows
    }

    /// Returns the current byte offset consumed from the pattern slice.
    #[must_use]
    pub const fn bytes_consumed(&self) -> usize {
        self.pos
    }

    #[inline]
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
}

impl Iterator for PatternIter<'_> {
    type Item = PatternEvent;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            if self.current_row >= self.total_rows || self.total_events >= MAX_PATTERN_EVENTS {
                self.done = true;
                return None;
            }
            let Some(ctrl) = self.read_u8() else {
                self.done = true;
                return None;
            };
            if ctrl == 0 {
                self.current_row = self.current_row.saturating_add(1);
                self.row_events = 0;
                continue;
            }
            if self.row_events >= MAX_ROW_EVENTS {
                self.done = true;
                return None;
            }
            let ch_raw = ctrl & 0x0F;
            if ch_raw == 0 || usize::from(ch_raw) > MUSIC_CHANNELS {
                self.done = true;
                return None;
            }
            let channel = ch_raw - 1;
            let ch_idx = usize::from(channel);
            let mode = ctrl >> 4;
            let mask = if mode == 0 {
                let Some(m) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                self.last_mask[ch_idx] = m;
                m
            } else if mode == 1 {
                self.last_mask[ch_idx]
            } else {
                let lut_idx = usize::from(mode - 2);
                let Some(&m) = self.mask_lut.get(lut_idx) else {
                    self.done = true;
                    return None;
                };
                m
            };

            let note = if (mask & 0x01) != 0 {
                let Some(v) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                Some(v)
            } else {
                None
            };
            let instrument = if (mask & 0x02) != 0 {
                let Some(v) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                Some(v)
            } else {
                None
            };
            let volume = if (mask & 0x04) != 0 {
                let Some(v) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                Some(v)
            } else {
                None
            };
            let effect = if (mask & 0x08) != 0 {
                let Some(fx) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                let Some(param) = self.read_u8() else {
                    self.done = true;
                    return None;
                };
                Some((fx, param))
            } else {
                None
            };

            self.row_events += 1;
            self.total_events += 1;

            return Some(PatternEvent {
                row: self.current_row,
                channel,
                mask,
                note,
                instrument,
                volume,
                effect,
            });
        }
    }
}

impl FusedIterator for PatternIter<'_> {}
