//! Unit and integration tests for `webfoot-audio` using synthetic clean-room fixtures.

use webfoot_audio::{
    compute_pitch_step, compute_stereo_gains, detect, detect_details, effect_letter,
    finalize_sample_dma8, note_to_playback_hz, parse, samples_per_tick, AccuracySynth, Error,
    PatternIter, Revision, Sample, SampleHeader, SampleTableKind, SongFormat, StudioSynth,
    WebfootVersion, WebfootVoice, FP14_ONE, GBA_ROM_BASE, HARDWARE_SAMPLE_RATE_HZ, MAX_ROW_EVENTS,
    PITCH_TABLE,
};

fn build_synthetic_revb_rom() -> [u8; 4096] {
    let mut rom = [0u8; 4096];

    // 1. Place the 480-byte 12-TET pitch table at offset 0x0100.
    for (i, &val) in PITCH_TABLE.iter().enumerate() {
        let off = 0x0100 + i * 4;
        rom[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    // 2. Place the hardware stereo DirectSound literal-pool cluster at offset 0x0300.
    rom[0x0300..0x0304].copy_from_slice(&0x0400_0080u32.to_le_bytes());
    rom[0x0304..0x0308].copy_from_slice(&0x0000_9A0Eu32.to_le_bytes());
    rom[0x0308..0x030C].copy_from_slice(&0x0400_00A0u32.to_le_bytes());
    rom[0x030C..0x0310].copy_from_slice(&0x0000_B660u32.to_le_bytes());

    // 3. Place 3 contiguous PCM samples at 0x0400 (64 bytes), 0x0440 (96 bytes), 0x04A0 (48 bytes).
    for i in 0..64usize {
        rom[0x0400 + i] = (i as i8).wrapping_mul(2) as u8;
    }
    for i in 0..96usize {
        rom[0x0440 + i] = ((i as i8).wrapping_sub(48)) as u8;
    }
    for i in 0..48usize {
        rom[0x04A0 + i] = 0x20;
    }

    // 4. Sample table (3 * 12 = 36 bytes) at 0x0600.
    let samples: [(u32, u8, u16, u16, u16); 3] = [
        (GBA_ROM_BASE + 0x0400, 0x00, 0, 64, 16_000),
        (GBA_ROM_BASE + 0x0440, 0x01, 16, 96, 11_025),
        (GBA_ROM_BASE + 0x04A0, 0x03, 8, 48, 22_050),
    ];
    for (idx, &(ptr, flg, lstart, len, rate)) in samples.iter().enumerate() {
        let off = 0x0600 + idx * 12;
        rom[off..off + 4].copy_from_slice(&ptr.to_le_bytes());
        rom[off + 4] = flg;
        rom[off + 5] = 0;
        rom[off + 6..off + 8].copy_from_slice(&lstart.to_le_bytes());
        rom[off + 8..off + 10].copy_from_slice(&len.to_le_bytes());
        rom[off + 10..off + 12].copy_from_slice(&rate.to_le_bytes());
    }

    // 5. Mask LUT (14 bytes) at 0x0700.
    let mask_lut: [u8; 14] = [
        0x07, 0x01, 0x04, 0x08, 0x0F, 0x10, 0x20, 0x40, 0x80, 0x03, 0x05, 0x09, 0x0B, 0x0D,
    ];
    rom[0x0700..0x070E].copy_from_slice(&mask_lut);

    // 6. Pattern 0 at 0x0720: 2 rows.
    let pat0: [u8; 11] = [2, 0x21, 60, 1, 64, 0x00, 0x02, 0x09, 0xFF, 20, 125];
    rom[0x0720..0x0720 + pat0.len()].copy_from_slice(&pat0);
    rom[0x0720 + pat0.len()] = 0x00;

    // 7. Pattern pointer table at 0x0740.
    rom[0x0740..0x0744].copy_from_slice(&(GBA_ROM_BASE + 0x0720).to_le_bytes());

    // 8. Order list at 0x0750: [0, 0xFF].
    rom[0x0750] = 0;
    rom[0x0751] = 0xFF;

    // 9. RevB 20-byte song header at 0x0760.
    rom[0x0760..0x0764].copy_from_slice(&(GBA_ROM_BASE + 0x0740).to_le_bytes());
    rom[0x0764..0x0768].copy_from_slice(&(GBA_ROM_BASE + 0x0750).to_le_bytes());
    rom[0x0768..0x076C].copy_from_slice(&(GBA_ROM_BASE + 0x0600).to_le_bytes());
    rom[0x076C..0x0770].copy_from_slice(&(GBA_ROM_BASE + 0x0700).to_le_bytes());
    rom[0x0770] = 120;
    rom[0x0771] = 6;
    rom[0x0772..0x0774].copy_from_slice(&0u16.to_le_bytes());

    // 10. Second unreferenced sample table (SFX) at 0x0900 pointing to PCM at 0x0800.
    for i in 0..96usize {
        rom[0x0800 + i] = 0x10;
    }
    let sfx_samples: [(u32, u8, u16, u16, u16); 3] = [
        (GBA_ROM_BASE + 0x0800, 0x00, 0, 32, 8_000),
        (GBA_ROM_BASE + 0x0820, 0x00, 0, 32, 8_000),
        (GBA_ROM_BASE + 0x0840, 0x00, 0, 32, 8_000),
    ];
    for (idx, &(ptr, flg, lstart, len, rate)) in sfx_samples.iter().enumerate() {
        let off = 0x0900 + idx * 12;
        rom[off..off + 4].copy_from_slice(&ptr.to_le_bytes());
        rom[off + 4] = flg;
        rom[off + 5] = 0;
        rom[off + 6..off + 8].copy_from_slice(&lstart.to_le_bytes());
        rom[off + 8..off + 10].copy_from_slice(&len.to_le_bytes());
        rom[off + 10..off + 12].copy_from_slice(&rate.to_le_bytes());
    }

    rom
}

fn build_synthetic_reva_rom() -> [u8; 4096] {
    let mut rom = [0u8; 4096];

    for (i, &val) in PITCH_TABLE.iter().enumerate() {
        let off = 0x0100 + i * 4;
        rom[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    // 3 contiguous PCM samples at 0x0400.
    for i in 0..96usize {
        rom[0x0400 + i] = 0x18;
    }
    let samples: [(u32, u8, u16, u16, u16); 3] = [
        (GBA_ROM_BASE + 0x0400, 0x00, 0, 32, 16_000),
        (GBA_ROM_BASE + 0x0420, 0x01, 4, 32, 16_000),
        (GBA_ROM_BASE + 0x0440, 0x00, 0, 32, 16_000),
    ];
    for (idx, &(ptr, flg, lstart, len, rate)) in samples.iter().enumerate() {
        let off = 0x0500 + idx * 12;
        rom[off..off + 4].copy_from_slice(&ptr.to_le_bytes());
        rom[off + 4] = flg;
        rom[off + 5] = 0;
        rom[off + 6..off + 8].copy_from_slice(&lstart.to_le_bytes());
        rom[off + 8..off + 10].copy_from_slice(&len.to_le_bytes());
        rom[off + 10..off + 12].copy_from_slice(&rate.to_le_bytes());
    }

    // Pattern 0 at 0x0600: 1 row, empty.
    rom[0x0600] = 1;
    rom[0x0601] = 0x00;

    // Pattern pointer table at 0x0610.
    rom[0x0610..0x0614].copy_from_slice(&(GBA_ROM_BASE + 0x0600).to_le_bytes());

    // Order list at 0x0620.
    rom[0x0620] = 0;
    rom[0x0621] = 0xFF;

    // RevA 12-byte song header at 0x0640 (after sample table at 0x0500).
    rom[0x0640..0x0644].copy_from_slice(&(GBA_ROM_BASE + 0x0610).to_le_bytes());
    rom[0x0644..0x0648].copy_from_slice(&(GBA_ROM_BASE + 0x0620).to_le_bytes());
    rom[0x0648] = 125;
    rom[0x0649] = 6;
    rom[0x064A..0x064C].copy_from_slice(&0u16.to_le_bytes());

    rom
}

#[test]
fn detects_and_parses_synthetic_revb_and_sfx() {
    let rom = build_synthetic_revb_rom();
    assert!(detect(&rom));
    assert_eq!(WebfootVersion::detect_from_bytes(&rom), Some(Revision::RevB));

    let det = detect_details(&rom).expect("should detect");
    assert_eq!(det.revision, Revision::RevB);
    assert_eq!(det.engine_instances, 1);
    assert_eq!(det.pitch_table_offsets[0], 0x0100);
    assert!(det.has_hw_init_pool);

    let audio = parse(&rom).expect("should parse");
    assert_eq!(audio.revision(), Revision::RevB);
    assert_eq!(audio.sample_tables().len(), 2);
    assert_eq!(audio.sample_tables()[0].kind, SampleTableKind::Music);
    assert_eq!(audio.sample_tables()[1].kind, SampleTableKind::Sfx);
    assert_eq!(audio.total_samples(), 6);
    assert_eq!(audio.total_songs(), 1);

    let s1 = audio.table_sample(0, 1).expect("sample 1");
    assert!(s1.header.is_looped());
    assert!(!s1.header.is_ping_pong());
    assert_eq!(s1.header.loop_start, 16);
    assert_eq!(s1.header.length, 96);
    assert_eq!(s1.header.sample_rate, 11_025);
    assert_eq!(s1.pcm.len(), 96);

    let s2 = audio.table_sample(0, 2).expect("sample 2");
    assert!(s2.header.is_looped());
    assert!(s2.header.is_ping_pong());

    let song = &audio.songs()[0];
    assert_eq!(song.format, SongFormat::RevB);
    assert_eq!(song.bpm, 120);
    assert_eq!(song.speed, 6);
    assert_eq!(song.order_count, 1);
    assert_eq!(song.pattern_count, 1);
    assert_eq!(audio.song_orders(song), Some(&[0u8][..]));

    let mut iter = audio.song_pattern_events(song, 0).expect("pattern 0");
    let e0 = iter.next().expect("event 0");
    assert_eq!(e0.row, 0);
    assert_eq!(e0.channel, 0);
    assert_eq!(e0.note, Some(60));
    assert_eq!(e0.instrument, Some(1));
    assert_eq!(e0.volume, Some(64));
    assert_eq!(e0.effect, None);

    let e1 = iter.next().expect("event 1");
    assert_eq!(e1.row, 1);
    assert_eq!(e1.channel, 1);
    assert_eq!(e1.note, Some(0xFF));
    assert_eq!(e1.effect, Some((20, 125)));
    assert_eq!(effect_letter(20), Some('T'));
    assert!(iter.next().is_none());
    assert!(iter.next().is_none()); // FusedIterator
}

#[test]
fn detects_and_parses_reva_and_dualrev() {
    let reva = build_synthetic_reva_rom();
    assert_eq!(WebfootVersion::detect_from_bytes(&reva), Some(Revision::RevA));
    let audio_a = parse(&reva).expect("should parse RevA");
    assert_eq!(audio_a.revision(), Revision::RevA);
    assert_eq!(audio_a.songs().len(), 1);
    assert_eq!(audio_a.songs()[0].format, SongFormat::RevA);
    assert_eq!(audio_a.songs()[0].sample_table_offset, Some(0x0500));
    assert_eq!(audio_a.sample_tables()[0].kind, SampleTableKind::Music);

    // Combine RevB + a RevA song header into a single DualRev ROM.
    let mut dual = build_synthetic_revb_rom();
    dual[0x0A00..0x0A04].copy_from_slice(&(GBA_ROM_BASE + 0x0740).to_le_bytes());
    dual[0x0A04..0x0A08].copy_from_slice(&(GBA_ROM_BASE + 0x0750).to_le_bytes());
    dual[0x0A08] = 130;
    dual[0x0A09] = 4;
    dual[0x0A0A..0x0A0C].copy_from_slice(&0u16.to_le_bytes());

    assert_eq!(
        WebfootVersion::detect_from_bytes(&dual),
        Some(Revision::DualRev)
    );
    let audio_dual = parse(&dual).expect("should parse DualRev");
    assert_eq!(audio_dual.revision(), Revision::DualRev);
    assert_eq!(audio_dual.total_songs(), 2);
}

#[test]
fn rejects_empty_and_non_webfoot_roms() {
    assert!(!detect(&[]));
    assert!(!detect(&[0u8; 1024]));
    assert_eq!(WebfootVersion::detect_from_bytes(&[0u8; 1024]), None);
    let err = parse(&[0u8; 1024]).unwrap_err();
    assert_eq!(err, Error::NotDetected);
    // Verify Display + core::error::Error
    let _: &dyn core::error::Error = &err;
}

#[test]
fn pattern_iter_modes_bounds_and_dos_cap() {
    let lut = [0x0F; 14];
    // Mode 0 (explicit mask 0x01) + Mode 1 (reuse last_mask 0x01) + latch mask 0x10 + empty row.
    let stream = [3u8, 0x01, 0x01, 60, 0x11, 64, 0x00, 0x00, 0x02, 0x10, 0x00];
    let events: Vec<_> = PatternIter::new(&stream, lut).collect();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].row, 0);
    assert_eq!(events[0].note, Some(60));
    assert_eq!(events[1].row, 0);
    assert_eq!(events[1].note, Some(64));
    assert_eq!(events[2].row, 2);
    assert_eq!(events[2].mask, 0x10);
    assert_eq!(events[2].note, None);

    // Truncated stream terminates cleanly.
    let bad = [4u8, 0x21, 60];
    assert!(PatternIter::new(&bad, lut).next().is_none());

    // Invalid channel nibble (0x10 has ch_raw = 0) terminates cleanly.
    let bad_ch = [1u8, 0x10, 0x00];
    assert!(PatternIter::new(&bad_ch, lut).next().is_none());

    // Adversarial DoS stream: 255 rows, repeated 0x11 (mode 1 reuse 0x00 mask) with no row end.
    let mut dos = vec![0x11u8; 512];
    dos[0] = 255;
    let count = PatternIter::new(&dos, lut).count();
    assert_eq!(count, MAX_ROW_EVENTS);
}

#[cfg(feature = "alloc")]
#[test]
fn exports_valid_wav16_sf2_and_rejects_invalid_inputs() {
    let rom = build_synthetic_revb_rom();
    let audio = parse(&rom).expect("should parse");
    let sample = audio.table_sample(0, 1).expect("sample 1");

    let wav = webfoot_audio::export_wav_native(&sample).expect("wav export");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + sample.pcm.len() * 2);
    let wav_rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    assert_eq!(wav_rate, 11_025);

    // Reject excessive sample rate.
    assert_eq!(
        webfoot_audio::export_wav(&sample, 500_000).unwrap_err(),
        Error::InvalidSampleRate(500_000)
    );

    let sf2 = webfoot_audio::build_sf2(&audio, "TestBank").expect("sf2 export");
    assert_eq!(&sf2[0..4], b"RIFF");
    assert_eq!(&sf2[8..12], b"sfbk");
    assert!(sf2
        .windows(12)
        .any(|w| w == [b'i', b'f', b'i', b'l', 4, 0, 0, 0, 2, 0, 4, 0]));

    // Very long INAM is cleanly truncated to <= 255 bytes without error.
    let long_name = "A".repeat(400);
    let sf2_long = webfoot_audio::build_sf2(&audio, &long_name).expect("long INAM");
    assert_eq!(&sf2_long[0..4], b"RIFF");
}

#[cfg(feature = "alloc")]
#[test]
fn sf2_deduplicates_aliased_samples() {
    // Build a ROM where 20 descriptors point to the same 32-byte PCM payload (plus 2 contiguous
    // neighbors so scan_sample_tables accepts the table).
    let mut rom = [0u8; 4096];
    for (i, &val) in PITCH_TABLE.iter().enumerate() {
        let off = 0x0100 + i * 4;
        rom[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    for i in 0..96usize {
        rom[0x0400 + i] = 0x22;
    }
    let tbl_off = 0x0500usize;
    let base_ptrs = [
        GBA_ROM_BASE + 0x0400,
        GBA_ROM_BASE + 0x0420,
        GBA_ROM_BASE + 0x0440,
    ];
    for i in 0..20usize {
        let ptr = if i < 3 { base_ptrs[i] } else { base_ptrs[0] };
        let d = tbl_off + i * 12;
        rom[d..d + 4].copy_from_slice(&ptr.to_le_bytes());
        rom[d + 4] = 0;
        rom[d + 5] = 0;
        rom[d + 6..d + 8].copy_from_slice(&0u16.to_le_bytes());
        rom[d + 8..d + 10].copy_from_slice(&32u16.to_le_bytes());
        rom[d + 10..d + 12].copy_from_slice(&16_000u16.to_le_bytes());
    }

    let audio = parse(&rom).expect("should parse aliased table");
    assert_eq!(audio.total_samples(), 20);
    let sf2 = webfoot_audio::build_sf2(&audio, "DedupTest").expect("dedup sf2");
    // Only 3 unique samples in smpl: 3 * (32 + 46) * 2 = 468 bytes (instead of 20 * 156 = 3120).
    let smpl_pos = sf2
        .windows(4)
        .position(|w| w == b"smpl")
        .expect("smpl chunk");
    let smpl_size = u32::from_le_bytes([
        sf2[smpl_pos + 4],
        sf2[smpl_pos + 5],
        sf2[smpl_pos + 6],
        sf2[smpl_pos + 7],
    ]);
    assert_eq!(smpl_size, 3 * (32 + 46) * 2);
}

#[test]
fn accuracy_synth_stereo_loop_pingpong_and_clamping() {
    assert_eq!(samples_per_tick(125), 320);
    assert_eq!(samples_per_tick(0), 0);

    // 18.14 pitch step at 16,000 Hz, note 60 (unity 0x4000) -> ~0x4003
    let step = compute_pitch_step(16_000, 60);
    assert!((step as i32 - FP14_ONE as i32).abs() <= 4);

    // Stereo gain panning
    assert_eq!(compute_stereo_gains(64, 64, 0), (256, 256));
    assert_eq!(compute_stereo_gains(64, 64, -64), (512, 0));
    assert_eq!(compute_stereo_gains(64, 64, 64), (0, 512));

    // DirectSound 8-bit clamping
    assert_eq!(finalize_sample_dma8(i16::MAX), 127);
    assert_eq!(finalize_sample_dma8(i16::MIN), -128);
    assert_eq!(finalize_sample_dma8(0), 0);

    // Forward loop + hard-left pan
    let pcm: [u8; 8] = [16, 32, 48, 64, 80, 96, 112, 127];
    let sample_fwd = Sample {
        header: SampleHeader {
            pcm_ptr: GBA_ROM_BASE,
            flags: 0x01,
            reserved: 0,
            loop_start: 2,
            length: 8,
            sample_rate: 16_000,
        },
        rom_offset: 0,
        pcm: &pcm,
    };

    let mut synth = AccuracySynth::new(HARDWARE_SAMPLE_RATE_HZ);
    assert!(synth.trigger_music(0, &sample_fwd, 60, 64, -64));
    assert_eq!(synth.trigger_sfx(&sample_fwd, 60, 64, 64), 0);
    assert_eq!(synth.active_voice_count(), 2);

    let mut voice = WebfootVoice::trigger(&sample_fwd, 60, 64, -64);
    let mut left = [0i16; 32];
    let mut right = [0i16; 32];
    synth.render_voice_stereo_i16(&sample_fwd, &mut voice, &mut left, &mut right);
    assert!(voice.active);
    assert!(left.iter().any(|&s| s != 0));
    assert!(right.iter().all(|&s| s == 0));

    // Ping-pong bidirectional loop
    let sample_pp = Sample {
        header: SampleHeader {
            pcm_ptr: GBA_ROM_BASE,
            flags: 0x03,
            reserved: 0,
            loop_start: 2,
            length: 8,
            sample_rate: 16_000,
        },
        rom_offset: 0,
        pcm: &pcm,
    };
    let mut pp_voice = WebfootVoice::with_raw_params(FP14_ONE, 64, 0, 2, true, true);
    let mut acc_l = [0i16; 24];
    let mut acc_r = [0i16; 24];
    synth.mix_voice(&sample_pp, &mut pp_voice, &mut acc_l, &mut acc_r, true);
    assert!(pp_voice.active);
    assert_eq!(acc_l, acc_r);
    assert!(acc_l.iter().any(|&s| s != 0));

    // One-shot terminates cleanly
    let sample_oneshot = Sample {
        header: SampleHeader {
            pcm_ptr: GBA_ROM_BASE,
            flags: 0x00,
            reserved: 0,
            loop_start: 0,
            length: 8,
            sample_rate: 16_000,
        },
        rom_offset: 0,
        pcm: &pcm,
    };
    let mut os_voice = WebfootVoice::trigger(&sample_oneshot, 60, 64, 0);
    synth.mix_voice(&sample_oneshot, &mut os_voice, &mut acc_l, &mut acc_r, true);
    assert!(!os_voice.active);
}

#[test]
fn studio_synth_finite_stereo_and_pingpong() {
    let pcm: [u8; 16] = [0, 20, 40, 60, 80, 100, 120, 100, 80, 60, 40, 20, 0, 236, 216, 236];
    let sample = Sample {
        header: SampleHeader {
            pcm_ptr: GBA_ROM_BASE,
            flags: 0x03, // ping-pong
            reserved: 0,
            loop_start: 4,
            length: 16,
            sample_rate: 16_000,
        },
        rom_offset: 0,
        pcm: &pcm,
    };

    let studio = StudioSynth::new(48_000);
    let hz = note_to_playback_hz(sample.header.sample_rate, 60);
    assert!((hz - 16_000.0).abs() < 1.0);

    let mut pos = 0.0f64;
    let mut left = [0.0f32; 64];
    let mut right = [0.0f32; 64];
    studio.render_voice_f32(&sample, &mut pos, hz, 64, -64, &mut left, &mut right);
    assert!(left.iter().all(|s| s.is_finite()));
    assert!(right.iter().all(|s| s.is_finite()));
    assert!(left.iter().any(|&s| s != 0.0));
    assert!(right.iter().all(|&s| s.abs() < 1e-5));

    // Adversarial NaN / Inf / negative pos inputs produce zero change and remain finite.
    let mut nan_pos = f64::NAN;
    let mut out_l = [0.0f32; 8];
    let mut out_r = [0.0f32; 8];
    studio.render_voice_f32(&sample, &mut nan_pos, f64::INFINITY, 64, 0, &mut out_l, &mut out_r);
    assert!(out_l.iter().all(|&s| s == 0.0 && s.is_finite()));
    assert!(out_r.iter().all(|&s| s == 0.0 && s.is_finite()));
}
