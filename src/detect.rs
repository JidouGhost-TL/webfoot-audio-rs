//! Zero-string binary detection for the Webfoot Technologies GBA Stereo DirectSound engine.

use crate::parse::{classify_revision, MAX_GBA_ROM_BYTES};

/// Maximum number of distinct engine instances recorded per ROM (supports 2-in-1 multicarts
/// with launcher + two sub-games).
pub const MAX_ENGINE_INSTANCES: usize = 8;

/// Exact 120-entry 12-TET 18.14 fixed-point pitch multiplier table (`C-0` through `B-9`,
/// with unity `0x00004000` at index 60 = Middle C).
///
/// This 480-byte table is byte-for-byte identical across all revisions of the Webfoot
/// Stereo DirectSound engine.
pub const PITCH_TABLE: [u32; 120] = [
    // Octave 0
    0x0000_0200, 0x0000_021E, 0x0000_023F, 0x0000_0261, 0x0000_0285, 0x0000_02AB,
    0x0000_02D4, 0x0000_02FF, 0x0000_032D, 0x0000_035D, 0x0000_0390, 0x0000_03C7,
    // Octave 1
    0x0000_0400, 0x0000_043D, 0x0000_047D, 0x0000_04C2, 0x0000_050A, 0x0000_0557,
    0x0000_05A8, 0x0000_05FE, 0x0000_0659, 0x0000_06BA, 0x0000_0721, 0x0000_078D,
    // Octave 2
    0x0000_0800, 0x0000_087A, 0x0000_08FB, 0x0000_0983, 0x0000_0A14, 0x0000_0AAE,
    0x0000_0B50, 0x0000_0BFD, 0x0000_0CB3, 0x0000_0D74, 0x0000_0E41, 0x0000_0F1A,
    // Octave 3
    0x0000_1000, 0x0000_10F4, 0x0000_11F6, 0x0000_1307, 0x0000_1429, 0x0000_155C,
    0x0000_16A1, 0x0000_17F9, 0x0000_1966, 0x0000_1AE9, 0x0000_1C82, 0x0000_1E34,
    // Octave 4
    0x0000_2000, 0x0000_21E7, 0x0000_23EB, 0x0000_260E, 0x0000_2851, 0x0000_2AB7,
    0x0000_2D41, 0x0000_2FF2, 0x0000_32CC, 0x0000_35D1, 0x0000_3904, 0x0000_3C68,
    // Octave 5 (index 60 = 0x4000 = 1.0x)
    0x0000_4000, 0x0000_43CE, 0x0000_47D6, 0x0000_4C1C, 0x0000_50A3, 0x0000_556E,
    0x0000_5A82, 0x0000_5FE4, 0x0000_6598, 0x0000_6BA2, 0x0000_7209, 0x0000_78D1,
    // Octave 6
    0x0000_8000, 0x0000_879C, 0x0000_8FAD, 0x0000_9838, 0x0000_A145, 0x0000_AADC,
    0x0000_B505, 0x0000_BFC9, 0x0000_CB30, 0x0000_D745, 0x0000_E412, 0x0000_F1A2,
    // Octave 7
    0x0001_0000, 0x0001_0F39, 0x0001_1F5A, 0x0001_3070, 0x0001_428A, 0x0001_55B8,
    0x0001_6A0A, 0x0001_7F91, 0x0001_9660, 0x0001_AE8A, 0x0001_C824, 0x0001_E343,
    // Octave 8
    0x0002_0000, 0x0002_1E72, 0x0002_3EB3, 0x0002_60E0, 0x0002_8514, 0x0002_AB70,
    0x0002_D414, 0x0002_FF22, 0x0003_2CC0, 0x0003_5D14, 0x0003_9048, 0x0003_C687,
    // Octave 9
    0x0004_0000, 0x0004_3CE4, 0x0004_7D67, 0x0004_C1C0, 0x0005_0A29, 0x0005_56E0,
    0x0005_A828, 0x0005_FE44, 0x0006_5980, 0x0006_BA28, 0x0007_2090, 0x0007_8D0E,
];

/// Byte length of [`PITCH_TABLE`] (`120 * 4 = 480` bytes).
pub(crate) const PITCH_TABLE_BYTES: usize = PITCH_TABLE.len() * 4;

/// First `u32` word of [`PITCH_TABLE`] (`0x0000_0200`), used as a single-register prefilter.
pub(crate) const PITCH_FIRST_WORD: u32 = PITCH_TABLE[0];

/// Hardware stereo `DirectSound` literal-pool constants.
pub(crate) const HW_SOUNDCNT_L: u32 = 0x0400_0080;
const HW_SOUNDCNT_H: u32 = 0x0000_9A0E;
const HW_DMA_CTRL: u32 = 0x0000_B660;

/// Engine revision detected in a ROM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Revision {
    /// Early singleton-state driver with 12-byte song headers and global mask LUT.
    RevA,
    /// Object-oriented driver with 20-byte self-contained song headers.
    RevB,
    /// Dual-revision multicart ROM containing both `RevA` and `RevB` sub-games.
    DualRev,
    /// Engine pitch table detected, but song revision could not be classified.
    Unknown,
}

/// Alias matching the standard `*Version` naming convention across GBA audio crates.
pub type WebfootVersion = Revision;

impl Revision {
    /// Detects the Webfoot engine revision directly from a GBA ROM byte slice.
    #[must_use]
    pub fn detect_from_bytes(rom: &[u8]) -> Option<Self> {
        detect_details(rom).map(|d| d.revision)
    }
}

/// Detailed detection metadata returned by [`detect_details`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Detection {
    /// Classified engine revision.
    pub revision: Revision,
    /// Number of 480-byte pitch-table instances found in the ROM.
    pub engine_instances: usize,
    /// ROM byte offsets of each detected pitch table (first `engine_instances` entries valid).
    pub pitch_table_offsets: [u32; MAX_ENGINE_INSTANCES],
    /// Whether the hardware stereo `DirectSound` literal-pool cluster (`0x04000080`, `0x9A0E`,
    /// `0xB660`) was also matched.
    pub has_hw_init_pool: bool,
}

/// Returns `true` if `rom` contains the Webfoot Technologies Stereo `DirectSound` audio engine.
///
/// Detection is strictly byte-level (zero ASCII string matching): it requires an exact match
/// of the 480-byte 120-entry 18.14 fixed-point pitch table ([`PITCH_TABLE`]). Stops at the
/// first match for maximum throughput.
#[must_use]
pub fn detect(rom: &[u8]) -> bool {
    if rom.len() < PITCH_TABLE_BYTES || rom.len() > MAX_GBA_ROM_BYTES {
        return false;
    }
    let scan_end = (rom.len() - PITCH_TABLE_BYTES + 4).min(rom.len());
    for (idx, chunk) in rom[..scan_end].chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word == PITCH_FIRST_WORD {
            let off = idx * 4;
            if matches_pitch_table(rom, off) {
                return true;
            }
        }
    }
    false
}

/// Performs detailed byte-level detection of the Webfoot Technologies audio engine,
/// including revision classification (`RevA`, `RevB`, `DualRev`, or `Unknown`).
#[must_use]
pub fn detect_details(rom: &[u8]) -> Option<Detection> {
    let mut det = detect_details_raw(rom)?;
    det.revision = classify_revision(rom);
    Some(det)
}

/// Single-pass scanner that locates all [`PITCH_TABLE`] instances and checks for the
/// hardware stereo `DirectSound` literal-pool cluster without classifying song revision.
#[must_use]
pub(crate) fn detect_details_raw(rom: &[u8]) -> Option<Detection> {
    if rom.len() < PITCH_TABLE_BYTES || rom.len() > MAX_GBA_ROM_BYTES {
        return None;
    }

    let mut offsets = [0u32; MAX_ENGINE_INSTANCES];
    let mut count = 0usize;
    let mut has_hw_init_pool = false;
    let pitch_limit = rom.len() - PITCH_TABLE_BYTES;
    let mut skip_until = 0usize;

    for (idx, chunk) in rom.chunks_exact(4).enumerate() {
        let off = idx * 4;
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);

        if !has_hw_init_pool && word == HW_SOUNDCNT_L && check_hw_pool_window(rom, off) {
            has_hw_init_pool = true;
        }

        if off >= skip_until
            && off <= pitch_limit
            && word == PITCH_FIRST_WORD
            && matches_pitch_table(rom, off)
        {
            if count < MAX_ENGINE_INSTANCES {
                if let Ok(off_u32) = u32::try_from(off) {
                    offsets[count] = off_u32;
                    count += 1;
                }
            }
            skip_until = off.saturating_add(PITCH_TABLE_BYTES);
        }
    }

    if count == 0 {
        return None;
    }

    Some(Detection {
        revision: Revision::Unknown,
        engine_instances: count,
        pitch_table_offsets: offsets,
        has_hw_init_pool,
    })
}

#[inline]
pub(crate) fn matches_pitch_table(rom: &[u8], start: usize) -> bool {
    let Some(end) = start.checked_add(PITCH_TABLE_BYTES) else {
        return false;
    };
    let Some(slice) = rom.get(start..end) else {
        return false;
    };
    for (chunk, &expected) in slice.chunks_exact(4).zip(PITCH_TABLE.iter()) {
        let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if val != expected {
            return false;
        }
    }
    true
}

#[inline]
pub(crate) fn check_hw_pool_window(rom: &[u8], off: usize) -> bool {
    let Some(win_start) = off.checked_add(4) else {
        return false;
    };
    let win_end = off.saturating_add(40).min(rom.len());
    let Some(window) = rom.get(win_start..win_end) else {
        return false;
    };
    let mut found_h = false;
    let mut found_dma = false;
    for chunk in window.chunks_exact(4) {
        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v == HW_SOUNDCNT_H {
            found_h = true;
        } else if v == HW_DMA_CTRL {
            found_dma = true;
        }
        if found_h && found_dma {
            return true;
        }
    }
    false
}
