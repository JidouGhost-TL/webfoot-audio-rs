//! Zero-allocation `#![no_std]` ROM parser for the Webfoot Technologies audio engine.

use core::fmt;

use crate::detect::{
    check_hw_pool_window, matches_pitch_table, Detection, Revision, HW_SOUNDCNT_L,
    MAX_ENGINE_INSTANCES, PITCH_FIRST_WORD, PITCH_TABLE_BYTES,
};
use crate::seq::PatternIter;
use crate::GBA_ROM_BASE;

/// Maximum GBA ROM image size in bytes (32 MiB).
pub const MAX_GBA_ROM_BYTES: usize = 0x0200_0000;

/// Maximum number of sample tables discovered in a single ROM (covers 2-in-1 multicarts).
pub const MAX_SAMPLE_TABLES: usize = 16;

/// Maximum number of songs discovered in a single ROM (covers 2-in-1 multicarts).
pub const MAX_SONGS: usize = 128;

/// Default 14-byte global mask LUT used by Revision A ROMs.
const REVA_GLOBAL_MASK_LUT: [u8; 14] = [
    0x61, 0x80, 0x04, 0x70, 0x40, 0x08, 0x07, 0x16, 0x34, 0x25, 0xF0, 0xE1, 0xC0, 0x78,
];

/// Convenience result alias for `webfoot-audio`.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors returned by parsing and export operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The ROM does not match the Webfoot Technologies Stereo `DirectSound` signature.
    NotDetected,
    /// The ROM slice exceeds the 32 MiB GBA ROM address space.
    InvalidRom,
    /// The engine signature was present, but no valid sample tables or songs were found.
    NoAudioData,
    /// The sound bank contains no exportable samples.
    EmptyBank,
    /// Total decoded 16-bit PCM bytes would exceed the configured safety limit.
    AllocationLimitExceeded {
        /// Requested PCM byte count.
        requested: usize,
        /// Hard upper limit in bytes.
        limit: usize,
    },
    /// `SoundFont` table entry or generator count exceeds the 16-bit SF2 limit.
    TableLimitExceeded,
    /// RIFF or `SoundFont` container size overflowed 32-bit bounds.
    SizeOverflow,
    /// Requested WAV sample rate exceeds the supported upper bound (`192,000 Hz`).
    InvalidSampleRate(u32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotDetected => {
                write!(f, "Webfoot Technologies stereo DirectSound signature not detected")
            }
            Self::InvalidRom => {
                write!(f, "ROM size exceeds maximum 32 MiB GBA address space")
            }
            Self::NoAudioData => {
                write!(f, "Webfoot signature found, but no valid sample tables or songs were located")
            }
            Self::EmptyBank => write!(f, "sound bank contains no exportable samples"),
            Self::AllocationLimitExceeded { requested, limit } => write!(
                f,
                "PCM export size ({requested} bytes) exceeds safety limit ({limit} bytes)"
            ),
            Self::TableLimitExceeded => {
                write!(f, "SoundFont table entry or generator count exceeds u16 limit")
            }
            Self::SizeOverflow => write!(f, "RIFF/SoundFont container size overflowed u32 bounds"),
            Self::InvalidSampleRate(rate) => {
                write!(f, "invalid WAV sample rate ({rate} Hz)")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Classification of a 12-byte sample descriptor table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleTableKind {
    /// Referenced by one or more tracker songs.
    Music,
    /// Sound-effect (SFX) bank not directly referenced by tracker song headers.
    Sfx,
}

/// Summary of a contiguous 12-byte [`SampleHeader`] table in ROM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleTableSummary {
    /// ROM byte offset of the first 12-byte sample descriptor.
    pub offset: u32,
    /// Number of valid 12-byte sample descriptors in this table.
    pub sample_count: u16,
    /// Whether this table is a music instrument bank or an SFX bank.
    pub kind: SampleTableKind,
}

/// 12-byte Webfoot sample descriptor (`struct WebfootSample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleHeader {
    /// GBA ROM address (`0x08xxxxxx`) of signed 8-bit PCM data.
    pub pcm_ptr: u32,
    /// Sample playback flags: bit 0 = looped, bit 1 = bidirectional (ping-pong) loop.
    pub flags: u8,
    /// Reserved padding byte (always `0x00`).
    pub reserved: u8,
    /// Loop start offset in samples.
    pub loop_start: u16,
    /// Sample length (and loop end) in samples.
    pub length: u16,
    /// Native playback / C-4 sample rate in Hz.
    pub sample_rate: u16,
}

impl SampleHeader {
    /// Returns `true` if looping is enabled (`flags & 0x01 != 0`).
    #[must_use]
    pub const fn is_looped(&self) -> bool {
        (self.flags & 0x01) != 0
    }

    /// Returns `true` if bidirectional (ping-pong) looping is enabled (`flags & 0x02 != 0`).
    #[must_use]
    pub const fn is_ping_pong(&self) -> bool {
        (self.flags & 0x02) != 0
    }
}

/// A parsed signed 8-bit PCM sample borrowed directly from the ROM slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sample<'a> {
    /// Decoded 12-byte sample descriptor.
    pub header: SampleHeader,
    /// ROM byte offset of the PCM payload (`header.pcm_ptr - GBA_ROM_BASE`).
    pub rom_offset: u32,
    /// Signed 8-bit PCM payload bytes.
    pub pcm: &'a [u8],
}

/// Song header binary format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SongFormat {
    /// 12-byte Revision A header (`pattern_table_ptr`, `order_list_ptr`, `bpm`, `speed`, `pad`).
    RevA,
    /// 20-byte Revision B header (`pattern_table_ptr`, `order_list_ptr`, `sample_table_ptr`,
    /// `mask_lut_ptr`, `bpm`, `speed`, `pad`).
    RevB,
}

/// Metadata for a single parsed Webfoot tracker song.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SongEntry {
    /// ROM byte offset of the song header.
    pub header_offset: u32,
    /// Header format (`RevA` or `RevB`).
    pub format: SongFormat,
    /// ROM byte offset of the `u32` pattern pointer array.
    pub pattern_table_offset: u32,
    /// ROM byte offset of the `0xFF`-terminated order list.
    pub order_list_offset: u32,
    /// ROM byte offset of the song's music sample table, if known.
    pub sample_table_offset: Option<u32>,
    /// 14-byte common-mask lookup table used to decode this song's patterns.
    pub mask_lut: [u8; 14],
    /// Initial tempo in BPM.
    pub bpm: u8,
    /// Initial speed in ticks per row.
    pub speed: u8,
    /// Number of entries in the order list (excluding the `0xFF` terminator).
    pub order_count: u16,
    /// Number of patterns referenced (`max_order + 1`).
    pub pattern_count: u16,
}

/// Parsed Webfoot Technologies audio assets borrowed from a GBA ROM slice.
#[derive(Debug, Clone)]
pub struct WebfootAudio<'a> {
    rom: &'a [u8],
    detection: Detection,
    tables: [SampleTableSummary; MAX_SAMPLE_TABLES],
    table_count: usize,
    songs: [SongEntry; MAX_SONGS],
    song_count: usize,
}

impl<'a> WebfootAudio<'a> {
    /// Returns the byte-level engine detection details.
    #[must_use]
    pub const fn detection(&self) -> &Detection {
        &self.detection
    }

    /// Returns the classified engine revision.
    #[must_use]
    pub const fn revision(&self) -> Revision {
        self.detection.revision
    }

    /// Returns all discovered sample table summaries (both Music and SFX banks).
    #[must_use]
    pub fn sample_tables(&self) -> &[SampleTableSummary] {
        &self.tables[..self.table_count]
    }

    /// Returns the total number of samples across all discovered sample tables.
    #[must_use]
    pub fn total_samples(&self) -> usize {
        self.sample_tables()
            .iter()
            .map(|t| usize::from(t.sample_count))
            .sum()
    }

    /// Reads sample `sample_idx` from sample table `table_idx`.
    #[must_use]
    pub fn table_sample(&self, table_idx: usize, sample_idx: usize) -> Option<Sample<'a>> {
        let tbl = self.sample_tables().get(table_idx)?;
        if sample_idx >= usize::from(tbl.sample_count) {
            return None;
        }
        let desc_off = usize::try_from(tbl.offset)
            .ok()?
            .checked_add(sample_idx.checked_mul(12)?)?;
        let header = read_sample_header(self.rom, desc_off)?;
        let pcm_off = rom_ptr_to_offset(header.pcm_ptr, self.rom.len())?;
        let pcm_end = pcm_off.checked_add(usize::from(header.length))?;
        let pcm = self.rom.get(pcm_off..pcm_end)?;
        let rom_offset = u32::try_from(pcm_off).ok()?;
        Some(Sample {
            header,
            rom_offset,
            pcm,
        })
    }

    /// Returns an iterator over all samples in `table_idx`.
    #[must_use]
    pub fn table_samples(&self, table_idx: usize) -> SampleTableIter<'_, 'a> {
        let count = self
            .sample_tables()
            .get(table_idx)
            .map_or(0, |t| usize::from(t.sample_count));
        SampleTableIter {
            audio: self,
            table_idx,
            next_idx: 0,
            count,
        }
    }

    /// Returns all discovered songs.
    #[must_use]
    pub fn songs(&self) -> &[SongEntry] {
        &self.songs[..self.song_count]
    }

    /// Returns the total number of discovered songs.
    #[must_use]
    pub const fn total_songs(&self) -> usize {
        self.song_count
    }

    /// Returns the raw order-list slice (excluding the trailing `0xFF` sentinel) for `song`.
    #[must_use]
    pub fn song_orders(&self, song: &SongEntry) -> Option<&'a [u8]> {
        let start = usize::try_from(song.order_list_offset).ok()?;
        let end = start.checked_add(usize::from(song.order_count))?;
        self.rom.get(start..end)
    }

    /// Returns a slice starting at pattern `pat_idx` of `song` (extending to the end of ROM,
    /// suitable for passing to [`PatternIter::new`]).
    #[must_use]
    pub fn song_pattern_slice(&self, song: &SongEntry, pat_idx: usize) -> Option<&'a [u8]> {
        if pat_idx >= usize::from(song.pattern_count) {
            return None;
        }
        let tbl_off = usize::try_from(song.pattern_table_offset).ok()?;
        let ptr_off = tbl_off.checked_add(pat_idx.checked_mul(4)?)?;
        let ptr = read_u32_le(self.rom, ptr_off)?;
        let pat_off = rom_ptr_to_offset(ptr, self.rom.len())?;
        self.rom.get(pat_off..)
    }

    /// Returns a [`PatternIter`] decoding all events in pattern `pat_idx` of `song`.
    #[must_use]
    pub fn song_pattern_events(&self, song: &SongEntry, pat_idx: usize) -> Option<PatternIter<'a>> {
        let slice = self.song_pattern_slice(song, pat_idx)?;
        Some(PatternIter::new(slice, song.mask_lut))
    }
}

/// Iterator over all [`Sample`] entries in a single sample table.
#[derive(Debug, Clone)]
pub struct SampleTableIter<'b, 'a> {
    audio: &'b WebfootAudio<'a>,
    table_idx: usize,
    next_idx: usize,
    count: usize,
}

impl<'a> Iterator for SampleTableIter<'_, 'a> {
    type Item = Sample<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.next_idx < self.count {
            let idx = self.next_idx;
            self.next_idx += 1;
            if let Some(s) = self.audio.table_sample(self.table_idx, idx) {
                return Some(s);
            }
        }
        None
    }
}

/// Detects and parses all Webfoot Technologies sample tables and songs in `rom` in a single
/// `chunks_exact(4)` pass.
///
/// # Errors
/// - [`Error::InvalidRom`] if `rom.len() > MAX_GBA_ROM_BYTES`.
/// - [`Error::NotDetected`] if the Webfoot 480-byte pitch table signature is not present.
/// - [`Error::NoAudioData`] if the signature was present but no sample tables or songs were found.
pub fn parse(rom: &[u8]) -> Result<WebfootAudio<'_>> {
    if rom.len() > MAX_GBA_ROM_BYTES {
        return Err(Error::InvalidRom);
    }
    if rom.len() < PITCH_TABLE_BYTES {
        return Err(Error::NotDetected);
    }

    let rom_len_u32 = rom.len() as u32;
    let pitch_limit = rom.len() - PITCH_TABLE_BYTES;
    let stbl_limit = rom.len().saturating_sub(36);

    let mut pitch_offsets = [0u32; MAX_ENGINE_INSTANCES];
    let mut engine_instances = 0usize;
    let mut has_hw_init_pool = false;
    let mut pitch_skip_until = 0usize;

    let mut tables = [SampleTableSummary {
        offset: 0,
        sample_count: 0,
        kind: SampleTableKind::Sfx,
    }; MAX_SAMPLE_TABLES];
    let mut table_count = 0usize;
    let mut stbl_skip_until = 0usize;
    let mut cached = [(0u32, 0u16); 32];

    let mut songs = [SongEntry {
        header_offset: 0,
        format: SongFormat::RevB,
        pattern_table_offset: 0,
        order_list_offset: 0,
        sample_table_offset: None,
        mask_lut: [0u8; 14],
        bpm: 0,
        speed: 0,
        order_count: 0,
        pattern_count: 0,
    }; MAX_SONGS];
    let mut song_count = 0usize;
    let mut song_skip_until = 0usize;
    let mut has_reva = false;
    let mut has_revb = false;

    for (idx, chunk) in rom.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // Pure-word prefilter: rejects >99% of words (including 0x00000000 / 0xFFFFFFFF)
        // without touching any loop-carried mutable state.
        if word != PITCH_FIRST_WORD
            && word != HW_SOUNDCNT_L
            && word.wrapping_sub(0x0120) > 0x1FDF
            && word.wrapping_sub(GBA_ROM_BASE) >= rom_len_u32
        {
            continue;
        }
        let off = idx * 4;

        // 1. Hardware stereo DirectSound literal-pool cluster (`0x0400_0080`).
        if !has_hw_init_pool && word == HW_SOUNDCNT_L && check_hw_pool_window(rom, off) {
            has_hw_init_pool = true;
            continue;
        }

        // 2. 480-byte 12-TET pitch table (`0x0000_0200`).
        if word == PITCH_FIRST_WORD
            && off >= pitch_skip_until
            && off <= pitch_limit
            && matches_pitch_table(rom, off)
        {
            if engine_instances < MAX_ENGINE_INSTANCES {
                pitch_offsets[engine_instances] = off as u32;
                engine_instances += 1;
            }
            pitch_skip_until = off.saturating_add(PITCH_TABLE_BYTES);
            continue;
        }

        // 3. Trailing BPM/speed/pad word of a RevB (off - 16) or RevA (off - 8) song header.
        // Single unsigned range check rejects 99.99% of words (including 0x00000000 / 0xFFFFFFFF).
        if word.wrapping_sub(0x0120) <= 0x1FDF
            && song_count < MAX_SONGS
            && is_valid_bpm_speed_pad(word)
        {
            if off >= 16 && off - 16 >= song_skip_until {
                if let Some(entry) = try_match_revb_header(rom, off - 16) {
                    songs[song_count] = entry;
                    song_count += 1;
                    has_revb = true;
                    song_skip_until = off + 4;
                    continue;
                }
            }
            if off >= 8 && off - 8 >= song_skip_until {
                let hdr_off = off - 8;
                if let Some((pat_tbl_off, order_off, order_count, pattern_count, bpm, spd)) =
                    try_match_reva_header(rom, hdr_off)
                {
                    let linked_stbl = tables[..table_count]
                        .iter()
                        .filter(|t| (t.offset as usize) <= hdr_off)
                        .max_by_key(|t| t.offset)
                        .map(|t| t.offset);

                    songs[song_count] = SongEntry {
                        header_offset: hdr_off as u32,
                        format: SongFormat::RevA,
                        pattern_table_offset: pat_tbl_off,
                        order_list_offset: order_off,
                        sample_table_offset: linked_stbl,
                        mask_lut: REVA_GLOBAL_MASK_LUT,
                        bpm,
                        speed: spd,
                        order_count,
                        pattern_count,
                    };
                    song_count += 1;
                    has_reva = true;
                    song_skip_until = off + 4;
                    continue;
                }
            }
        }

        // 4. Sample descriptor table start: first word must be an in-ROM `0x08xxxxxx` pointer.
        if word.wrapping_sub(GBA_ROM_BASE) < rom_len_u32
            && off >= stbl_skip_until
            && off <= stbl_limit
            && table_count < MAX_SAMPLE_TABLES
        {
            if let Some((cnt, next_skip)) = try_match_sample_table(rom, off, &mut cached) {
                tables[table_count] = SampleTableSummary {
                    offset: off as u32,
                    sample_count: u16::try_from(cnt).unwrap_or(u16::MAX),
                    kind: SampleTableKind::Sfx,
                };
                table_count += 1;
                stbl_skip_until = next_skip;
            }
        }
    }

    if engine_instances == 0 {
        return Err(Error::NotDetected);
    }

    // Classify sample tables referenced by songs as Music.
    for song in &songs[..song_count] {
        if let Some(st_off) = song.sample_table_offset {
            for tbl in &mut tables[..table_count] {
                if tbl.offset == st_off {
                    tbl.kind = SampleTableKind::Music;
                }
            }
        }
    }

    let revision = match (has_reva, has_revb) {
        (true, true) => Revision::DualRev,
        (true, false) => Revision::RevA,
        (false, true) => Revision::RevB,
        (false, false) => Revision::Unknown,
    };

    if table_count == 0 && song_count == 0 {
        return Err(Error::NoAudioData);
    }

    let detection = Detection {
        revision,
        engine_instances,
        pitch_table_offsets: pitch_offsets,
        has_hw_init_pool,
    };

    Ok(WebfootAudio {
        rom,
        detection,
        tables,
        table_count,
        songs,
        song_count,
    })
}

/// Lightweight single-pass revision classifier used by [`crate::detect::detect_details`].
#[must_use]
pub(crate) fn classify_revision(rom: &[u8]) -> Revision {
    if rom.len() < 12 || rom.len() > MAX_GBA_ROM_BYTES {
        return Revision::Unknown;
    }

    let mut has_reva = false;
    let mut has_revb = false;
    let mut skip_until = 0usize;

    for (idx, chunk) in rom.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word.wrapping_sub(0x0120) > 0x1FDF || !is_valid_bpm_speed_pad(word) {
            continue;
        }
        let off = idx * 4;
        if off >= 16 && off - 16 >= skip_until && try_match_revb_header(rom, off - 16).is_some() {
            has_revb = true;
            if has_reva {
                return Revision::DualRev;
            }
            skip_until = off + 4;
            continue;
        }
        if off >= 8 && off - 8 >= skip_until && try_match_reva_header(rom, off - 8).is_some() {
            has_reva = true;
            if has_revb {
                return Revision::DualRev;
            }
            skip_until = off + 4;
        }
    }

    match (has_reva, has_revb) {
        (true, true) => Revision::DualRev,
        (true, false) => Revision::RevA,
        (false, true) => Revision::RevB,
        (false, false) => Revision::Unknown,
    }
}

#[inline]
const fn is_valid_bpm_speed_pad(word: u32) -> bool {
    let bpm = (word & 0xFF) as u8;
    let spd = ((word >> 8) & 0xFF) as u8;
    let pad = word >> 16;
    pad == 0 && bpm >= 32 && spd >= 1 && spd <= 32
}

#[inline]
fn read_u32_le(rom: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let b = rom.get(off..end)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn rom_ptr_to_offset(ptr: u32, rom_len: usize) -> Option<usize> {
    if ptr < GBA_ROM_BASE {
        return None;
    }
    let off = usize::try_from(ptr - GBA_ROM_BASE).ok()?;
    if off < rom_len {
        Some(off)
    } else {
        None
    }
}

#[inline]
fn read_sample_header(rom: &[u8], off: usize) -> Option<SampleHeader> {
    let end = off.checked_add(12)?;
    let b = rom.get(off..end)?;
    let pcm_ptr = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let flags = b[4];
    let reserved = b[5];
    let loop_start = u16::from_le_bytes([b[6], b[7]]);
    let length = u16::from_le_bytes([b[8], b[9]]);
    let sample_rate = u16::from_le_bytes([b[10], b[11]]);
    Some(SampleHeader {
        pcm_ptr,
        flags,
        reserved,
        loop_start,
        length,
        sample_rate,
    })
}

#[inline]
fn is_valid_sample_descriptor(rom: &[u8], off: usize) -> Option<SampleHeader> {
    let end = off.checked_add(12)?;
    let b = rom.get(off..end)?;
    // Fast single-byte prefilters before parsing multi-byte fields.
    let reserved = b[5];
    if reserved != 0 {
        return None;
    }
    let flags = b[4];
    if !matches!(flags, 0 | 1 | 3) {
        return None;
    }
    let pcm_ptr = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let pcm_off = rom_ptr_to_offset(pcm_ptr, rom.len())?;
    let loop_start = u16::from_le_bytes([b[6], b[7]]);
    let length = u16::from_le_bytes([b[8], b[9]]);
    if length < 16 || loop_start >= length {
        return None;
    }
    if flags == 0 && loop_start != 0 {
        return None;
    }
    let sample_rate = u16::from_le_bytes([b[10], b[11]]);
    if !(2_000..=65_000).contains(&sample_rate) {
        return None;
    }
    if pcm_off.checked_add(usize::from(length))? > rom.len() {
        return None;
    }
    Some(SampleHeader {
        pcm_ptr,
        flags,
        reserved,
        loop_start,
        length,
        sample_rate,
    })
}

/// Attempts to match a contiguous run of >= 3 valid 12-byte [`SampleHeader`] descriptors
/// starting at `off` whose PCM payloads pack contiguously in ROM.
///
/// Returns `Some((sample_count, next_aligned_offset))` on match.
#[inline(never)]
fn try_match_sample_table(
    rom: &[u8],
    off: usize,
    cached: &mut [(u32, u16); 32],
) -> Option<(usize, usize)> {
    let h0 = is_valid_sample_descriptor(rom, off)?;
    let h1 = is_valid_sample_descriptor(rom, off + 12)?;
    let h2 = is_valid_sample_descriptor(rom, off + 24)?;

    cached[0] = (h0.pcm_ptr, h0.length);
    cached[1] = (h1.pcm_ptr, h1.length);
    cached[2] = (h2.pcm_ptr, h2.length);
    let mut cnt = 3usize;
    while cnt < 512 {
        let Some(cur_off) = off.checked_add(cnt.saturating_mul(12)) else {
            break;
        };
        if let Some(h) = is_valid_sample_descriptor(rom, cur_off) {
            if cnt < cached.len() {
                cached[cnt] = (h.pcm_ptr, h.length);
            }
            cnt += 1;
        } else {
            break;
        }
    }

    // Verify PCM contiguity from stack-cached descriptors (zero repeated ROM reads):
    // at least 2 pairs (i, j) where ptr_i + len_i is within 4 bytes of ptr_j.
    let mut contig = 0usize;
    let check_n = cnt.min(cached.len());
    for i in 0..check_n {
        let (ptr_i, len_i) = cached[i];
        let end_i = ptr_i.saturating_add(u32::from(len_i));
        for (j, &(ptr_j, _)) in cached[..check_n].iter().enumerate() {
            if i == j {
                continue;
            }
            if ptr_j >= end_i && ptr_j - end_i <= 4 {
                contig += 1;
                break;
            }
        }
    }
    if contig >= 2 {
        let next_off = off.saturating_add(cnt.saturating_mul(12));
        Some((cnt, next_off.saturating_add(3) & !3))
    } else {
        None
    }
}

/// Validates an order list + pattern pointer table, returning
/// `(pattern_table_offset, order_list_offset, order_count, pattern_count)`.
fn validate_song_tables(
    rom: &[u8],
    pat_tbl_ptr: u32,
    order_list_ptr: u32,
) -> Option<(u32, u32, u16, u16)> {
    if (pat_tbl_ptr & 3) != 0 {
        return None;
    }
    let pat_tbl_off = rom_ptr_to_offset(pat_tbl_ptr, rom.len())?;
    let order_off = rom_ptr_to_offset(order_list_ptr, rom.len())?;

    let mut order_count = 0usize;
    let mut max_pat = 0u8;
    let mut found_term = false;
    while order_count < 256 {
        let idx = order_off.checked_add(order_count)?;
        let b = *rom.get(idx)?;
        if b == 0xFF {
            found_term = true;
            break;
        }
        if b > max_pat {
            max_pat = b;
        }
        order_count += 1;
    }
    if !found_term || order_count == 0 || max_pat > 200 {
        return None;
    }

    let pat_count = usize::from(max_pat) + 1;
    if pat_tbl_off.checked_add(pat_count.checked_mul(4)?)? > rom.len() {
        return None;
    }
    for pi in 0..pat_count {
        let ptr_off = pat_tbl_off.checked_add(pi.checked_mul(4)?)?;
        let pp = read_u32_le(rom, ptr_off)?;
        let poff = rom_ptr_to_offset(pp, rom.len())?;
        let rows = *rom.get(poff)?;
        if rows == 0 {
            return None;
        }
    }

    Some((
        u32::try_from(pat_tbl_off).ok()?,
        u32::try_from(order_off).ok()?,
        u16::try_from(order_count).ok()?,
        u16::try_from(pat_count).ok()?,
    ))
}

fn try_match_revb_header(rom: &[u8], off: usize) -> Option<SongEntry> {
    let word = read_u32_le(rom, off.checked_add(16)?)?;
    if !is_valid_bpm_speed_pad(word) {
        return None;
    }
    let bpm = (word & 0xFF) as u8;
    let spd = ((word >> 8) & 0xFF) as u8;

    let pat_tbl = read_u32_le(rom, off)?;
    let olst = read_u32_le(rom, off.checked_add(4)?)?;
    let stbl = read_u32_le(rom, off.checked_add(8)?)?;
    let mlut = read_u32_le(rom, off.checked_add(12)?)?;

    if (stbl & 3) != 0 {
        return None;
    }
    let stbl_off = rom_ptr_to_offset(stbl, rom.len())?;
    let mlut_off = rom_ptr_to_offset(mlut, rom.len())?;
    is_valid_sample_descriptor(rom, stbl_off)?;

    let (pat_tbl_off, order_off, order_count, pattern_count) =
        validate_song_tables(rom, pat_tbl, olst)?;
    let mlut_end = mlut_off.checked_add(14)?;
    let lut_slice = rom.get(mlut_off..mlut_end)?;
    let mut mask_lut = [0u8; 14];
    mask_lut.copy_from_slice(lut_slice);

    Some(SongEntry {
        header_offset: u32::try_from(off).ok()?,
        format: SongFormat::RevB,
        pattern_table_offset: pat_tbl_off,
        order_list_offset: order_off,
        sample_table_offset: Some(u32::try_from(stbl_off).ok()?),
        mask_lut,
        bpm,
        speed: spd,
        order_count,
        pattern_count,
    })
}

fn try_match_reva_header(rom: &[u8], off: usize) -> Option<(u32, u32, u16, u16, u8, u8)> {
    let word = read_u32_le(rom, off.checked_add(8)?)?;
    if !is_valid_bpm_speed_pad(word) {
        return None;
    }
    let bpm = (word & 0xFF) as u8;
    let spd = ((word >> 8) & 0xFF) as u8;

    let pat_tbl = read_u32_le(rom, off)?;
    let olst = read_u32_le(rom, off.checked_add(4)?)?;
    let (pat_tbl_off, order_off, order_count, pattern_count) =
        validate_song_tables(rom, pat_tbl, olst)?;
    Some((pat_tbl_off, order_off, order_count, pattern_count, bpm, spd))
}
