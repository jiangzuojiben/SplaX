pub mod backend;
pub mod bus;
pub mod codec;
pub mod components;
pub mod driver;
pub mod dsp;
pub mod server;
pub mod synth;
pub mod types;
pub mod wwise;

pub use backend::{AudioDriverMode, AudioEngine, RtpcBindingRule, RtpcTargetKind};
pub use bus::{AudioBusDef, AudioBusLayout, BusMixer, MASTER_BUS_NAME};
pub use codec::{
    AudioEnergyMetrics, decode_audio_bytes, decode_audio_file, encode_wav_pcm16, measure_energy,
    render_waveform_spectrum_rgba8, resample_hermite, write_wav_file,
};
pub use components::{
    AudioBankComp, AudioBankRuntime, AudioListenerComp, AudioListenerRuntime, AudioReverbPreset,
    AudioRoomComp, AudioRoomRuntime, AudioRoomShape, AudioSourceComp, AudioSourceRuntime,
    default_gameplay_event_map,
};
pub use driver::{
    AudioDriver, CaptureAudioDriver, CpalAudioDriver, MixCallback, NullAudioDriver,
    open_best_hardware_or_null,
};
pub use dsp::{AudioEffectDef, AudioEffectInstance, DistortionMode, FilterMode};
pub use server::{
    AudioServerCore, NativeEventMapping, PlayVoiceRequest, VoiceSpatialParams,
    compute_3d_spatial_gains, muffle_to_cutoff_hz,
};
pub use synth::synthesize_preset;
pub use types::{
    ActiveBackendKind, AttenuationModel, AudioBackendKind, AudioBuffer, AudioBusTelemetry,
    AudioEventLogEntry, AudioFrame, AudioStreamSource, AudioTelemetrySnapshot, AudioTransform3D,
    AudioVoiceTelemetry, DEFAULT_MIX_RATE, MAX_NATIVE_VOICES, PlayingId, SILENCE_DB, SynthPreset,
    db_to_linear, linear_to_db,
};
pub use wwise::{
    SPLAX_WWISE_ABI_VERSION, SplaxWwiseCallbackEvent, SplaxWwisePortalParams, SplaxWwiseRoomParams,
    WaapiClient, WwiseBankInfo, WwiseDynamicBridge, WwiseEventInfo, WwiseManifest, wwise_fnv1_hash,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn wav_encode_symphonia_decode_resample_and_malformed_guards() {
        let synth = synthesize_preset(SynthPreset::BellToll, 24_000);
        let wav_bytes = encode_wav_pcm16(&synth.frames, 24_000);
        assert!(wav_bytes.len() > 44);
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");

        // Decode with symphonia & Hermite resample 24 kHz -> 48 kHz
        let decoded = decode_audio_bytes(&wav_bytes, Some("wav"), 48_000).expect("decode wav");
        assert_eq!(decoded.sample_rate, 48_000);
        assert!(
            (decoded.frames.len() as isize - (synth.frames.len() * 2) as isize).abs() <= 4,
            "Resampled frame count mismatch: got {} vs {}",
            decoded.frames.len(),
            synth.frames.len() * 2
        );
        let m_orig = measure_energy(&synth.frames);
        let m_dec = measure_energy(&decoded.frames);
        assert!(
            (m_orig.rms_total - m_dec.rms_total).abs() < 0.02,
            "Decoded RMS should closely match original ({} vs {})",
            m_orig.rms_total,
            m_dec.rms_total
        );

        // Malformed & empty inputs must error cleanly without panicking
        assert!(decode_audio_bytes(&[], Some("wav"), 48_000).is_err());
        assert!(decode_audio_bytes(b"NOT_A_WAV_FILE_12345", Some("wav"), 48_000).is_err());
        assert!(decode_audio_bytes(&wav_bytes[..20], Some("wav"), 48_000).is_err());
    }

    #[test]
    fn dsp_effects_chain_and_nan_guards() {
        let sr = 48_000;
        let bell = synthesize_preset(SynthPreset::BellToll, sr);
        let orig_metrics = measure_energy(&bell.frames);

        // 1. LowPass at 500 Hz must strongly attenuate high-frequency content
        let fountain = synthesize_preset(SynthPreset::AmbientFountainLoop, sr);
        let f_orig = measure_energy(&fountain.frames);
        let mut lp_frames = fountain.frames.clone();
        let mut lp = AudioEffectDef::Filter {
            mode: FilterMode::LowPass,
            cutoff_hz: 500.0,
            resonance: 0.707,
            enabled: true,
        }
        .instantiate(sr);
        lp.process(&mut lp_frames);
        let lp_metrics = measure_energy(&lp_frames);
        assert!(
            lp_metrics.high_freq_rms < f_orig.high_freq_rms * 0.25,
            "500 Hz LowPass must strongly reduce HF energy (orig={}, lp={})",
            f_orig.high_freq_rms,
            lp_metrics.high_freq_rms
        );
        let _ = orig_metrics;

        // 2. Reverb must create non-zero tail energy after an impulse
        let mut imp = vec![AudioFrame::ZERO; 12_000];
        imp[0] = AudioFrame::new(1.0, 1.0);
        let mut rev = AudioEffectDef::Reverb {
            room_size: 0.85,
            damping: 0.3,
            spread: 0.9,
            wet: 0.8,
            dry: 0.0,
            enabled: true,
        }
        .instantiate(sr);
        rev.process(&mut imp);
        let tail_metrics = measure_energy(&imp[2000..11_000]);
        assert!(
            tail_metrics.rms_total > 0.002,
            "Reverb must generate audible tail energy (got {})",
            tail_metrics.rms_total
        );

        // 3. All 6 DSP effects survive NaN/Inf inputs cleanly with 0 NaNs out
        let effects = [
            AudioEffectDef::Filter {
                mode: FilterMode::BandPass,
                cutoff_hz: f32::NAN,
                resonance: f32::INFINITY,
                enabled: true,
            },
            AudioEffectDef::Reverb {
                room_size: f32::NAN,
                damping: -5.0,
                spread: 99.0,
                wet: 0.5,
                dry: 0.5,
                enabled: true,
            },
            AudioEffectDef::Delay {
                delay_ms: f32::NAN,
                feedback: 5.0,
                wet: 0.4,
                ping_pong: true,
                enabled: true,
            },
            AudioEffectDef::Compressor {
                threshold_db: f32::NAN,
                ratio: -2.0,
                attack_ms: 0.0,
                release_ms: f32::INFINITY,
                makeup_db: 0.0,
                enabled: true,
            },
            AudioEffectDef::Distortion {
                mode: DistortionMode::Bitcrush,
                drive: f32::NAN,
                wet: 1.0,
                enabled: true,
            },
            AudioEffectDef::StereoEnhance {
                width: f32::INFINITY,
                enabled: true,
            },
        ];
        for fx_def in &effects {
            let mut fx = fx_def.instantiate(sr);
            // Feed NaN/Inf burst followed by > 2,500 valid samples (longer than Freeverb comb lines!)
            let mut buf = vec![AudioFrame::new(0.4, -0.4); 2_600];
            buf[0] = AudioFrame::new(f32::NAN, f32::INFINITY);
            buf[1] = AudioFrame::new(f32::NEG_INFINITY, f32::NAN);
            fx.process(&mut buf);
            assert!(
                buf.iter()
                    .all(|f| f.left.is_finite() && f.right.is_finite()),
                "DSP effect '{}' emitted non-finite samples after 2,600 frames!",
                fx_def.label()
            );
        }

        // Verify Compressor still reduces gain cleanly after recovering from a NaN/Inf burst!
        let mut comp = AudioEffectDef::Compressor {
            threshold_db: -12.0,
            ratio: 8.0,
            attack_ms: 1.0,
            release_ms: 40.0,
            makeup_db: 0.0,
            enabled: true,
        }
        .instantiate(sr);
        let mut cbuf = vec![AudioFrame::new(0.95, 0.95); 1_200];
        cbuf[0] = AudioFrame::new(f32::NAN, f32::INFINITY);
        comp.process(&mut cbuf);
        let tail_peak = cbuf[1_199].left.abs();
        assert!(
            tail_peak.is_finite() && tail_peak < 0.70,
            "Compressor must still compress loud signal after NaN/Inf burst (tail_peak={tail_peak})"
        );
    }

    #[test]
    fn bus_dag_cycle_rejection_and_solo_mute_semantics() {
        let mut layout = AudioBusLayout::default();
        assert!(layout.validate_acyclic().is_ok());

        // Route SFX -> Ambient (valid acyclic chain: SFX -> Ambient -> Master)
        assert!(layout.try_set_send("SFX", "Ambient").is_ok());
        // Now routing Ambient -> SFX would create a cycle and MUST be rejected!
        assert!(layout.try_set_send("Ambient", "SFX").is_err());
        assert!(layout.validate_acyclic().is_ok());

        // Test multi-hop Solo: SFX -> Ambient -> Master, soloing SFX MUST remain audible!
        let mut engine = AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
        engine.set_bus_layout(layout);
        engine
            .set_bus_params("SFX", None, None, Some(true), None)
            .unwrap();
        let _ = engine.play_native(PlayVoiceRequest {
            entity_id: Some(10),
            label: "SfxBell".into(),
            source: AudioStreamSource::Procedural {
                preset: SynthPreset::BellToll,
            },
            bus: "SFX".into(),
            volume_db: 0.0,
            pitch_scale: 1.0,
            looping: false,
            spatial: VoiceSpatialParams {
                is_3d: true,
                room_reverb_wet: 0.6,
                ..Default::default()
            },
        });
        let solo_chain = engine.step_and_capture(4096);
        assert!(
            measure_energy(&solo_chain).rms_total > 0.04,
            "Soloing child SFX on SFX->Ambient->Master chain must pass through Ambient cleanly!"
        );

        // Solo "Music" instead (un-solo SFX) -> both direct SFX AND its room reverb send must go silent!
        engine
            .set_bus_params("SFX", None, None, Some(false), None)
            .unwrap();
        engine
            .set_bus_params("Music", None, None, Some(true), None)
            .unwrap();
        // Flush any pre-existing reverb tail first, then verify new voice sends zero wet reverb
        let _ = engine.step_and_capture(48_000 * 3 + 512);
        let _ = engine.play_native(PlayVoiceRequest {
            entity_id: Some(11),
            label: "MutedSfxReverb".into(),
            source: AudioStreamSource::Procedural {
                preset: SynthPreset::BellToll,
            },
            bus: "SFX".into(),
            volume_db: 0.0,
            pitch_scale: 1.0,
            looping: false,
            spatial: VoiceSpatialParams {
                is_3d: true,
                room_reverb_wet: 0.8,
                ..Default::default()
            },
        });
        let solo_other = engine.step_and_capture(4096);
        assert!(
            measure_energy(&solo_other).rms_total < 1e-4,
            "Soloing Music must silence both SFX direct AND SFX room reverb sends!"
        );

        // Un-solo Music & mute Master -> silent
        engine
            .set_bus_params("Music", None, None, Some(false), None)
            .unwrap();
        engine
            .set_bus_params("Master", None, Some(true), None, None)
            .unwrap();
        let master_muted = engine.step_and_capture(2048);
        assert!(measure_energy(&master_muted).rms_total < 1e-4);
    }

    #[test]
    fn spatial_3d_panning_doppler_and_obstruction_lpf_energy_drop() {
        // Sound strictly to the right (+X) of default listener (pos=0, fwd=-Z, right=+X)
        let mut sp = VoiceSpatialParams {
            is_3d: true,
            transform: AudioTransform3D {
                pos: [4.0, 0.0, 0.0],
                velocity: [-20.0, 0.0, 0.0], // moving toward listener -> Doppler pitch > 1.0
                ..Default::default()
            },
            min_distance: 1.0,
            max_distance: 25.0,
            doppler_factor: 1.0,
            ..Default::default()
        };
        let (gl, gr, doppler, _) = compute_3d_spatial_gains(&sp, Vec3::ZERO, Vec3::X, Vec3::ZERO);
        assert!(gr > gl * 5.0, "Source at +X must pan hard right (L={gl}, R={gr})");
        assert!(
            doppler > 1.03,
            "Approaching source must shift Doppler pitch upward (got {doppler})"
        );

        // Compare clear vs obstructed high-frequency energy in CaptureOffline engine
        let mut clear_eng =
            AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
        sp.transform.pos = [2.0, 0.0, -2.0];
        sp.transform.velocity = [0.0; 3];
        sp.obstruction = 0.0;
        clear_eng
            .play_native(PlayVoiceRequest {
                entity_id: Some(7),
                label: "FountainClear".into(),
                source: AudioStreamSource::Procedural {
                    preset: SynthPreset::AmbientFountainLoop,
                },
                bus: "SFX".into(),
                volume_db: 0.0,
                pitch_scale: 1.0,
                looping: true,
                spatial: sp.clone(),
            })
            .unwrap();
        let clear_pcm = clear_eng.step_and_capture(12_000);

        let mut occ_eng =
            AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
        sp.obstruction = 0.92;
        sp.occlusion = 0.85;
        occ_eng
            .play_native(PlayVoiceRequest {
                entity_id: Some(7),
                label: "FountainOccluded".into(),
                source: AudioStreamSource::Procedural {
                    preset: SynthPreset::AmbientFountainLoop,
                },
                bus: "SFX".into(),
                volume_db: 0.0,
                pitch_scale: 1.0,
                looping: true,
                spatial: sp,
            })
            .unwrap();
        let occ_pcm = occ_eng.step_and_capture(12_000);

        let e_clear = measure_energy(&clear_pcm);
        let e_occ = measure_energy(&occ_pcm);
        assert!(
            e_occ.high_freq_rms < e_clear.high_freq_rms * 0.35,
            "Obstructed emitter must exhibit strong HF rolloff (clear HF={}, occ HF={})",
            e_clear.high_freq_rms,
            e_occ.high_freq_rms
        );

        // Waveform + spectrum diagnostic RGBA8 image renders valid non-empty pixels
        let rgba = render_waveform_spectrum_rgba8(&clear_pcm, 48_000, 320, 200, &[0.5]);
        assert_eq!(rgba.len(), 320 * 200 * 4);
    }

    #[test]
    fn wwise_fnv1_golden_hashes_rh_to_lh_and_manifest_parsers() {
        // Audiokinetic Wwise official 32-bit FNV-1 golden vectors:
        // "Init" -> 1355168291, case-insensitive!
        assert_eq!(wwise_fnv1_hash("Init"), 1_355_168_291);
        assert_eq!(wwise_fnv1_hash("init"), 1_355_168_291);
        assert_eq!(wwise_fnv1_hash("INIT"), 1_355_168_291);
        assert_eq!(wwise_fnv1_hash(""), 0);

        // Right-Handed Y-Up (SplaX: fwd = -Z) -> Left-Handed Y-Up (Wwise: fwd = +Z)
        let tr = AudioTransform3D {
            pos: [2.5, 1.0, -3.5],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            velocity: [0.0; 3],
        };
        let (wpos, wfwd, wup) = tr.to_wwise_lh();
        assert_eq!(wpos, [2.5, 1.0, 3.5]);
        assert_eq!(wfwd, [0.0, 0.0, 1.0]);
        assert_eq!(wup, [0.0, 1.0, 0.0]);

        // Parse Wwise 2023+ SoundBanksInfo.json
        let sample_json = r#"{
            "SoundBanksInfo": {
                "Platform": "Windows",
                "BasePlatform": "Windows",
                "SchemaVersion": "16",
                "SoundBanks": [
                    {
                        "Id": "1355168291",
                        "ShortName": "Init",
                        "Path": "Init.bnk"
                    },
                    {
                        "Id": "3161908922",
                        "ShortName": "Main",
                        "Path": "Main.bnk",
                        "Events": [
                            { "Id": "12345", "Name": "Play_Fireball", "DurationMin": "0.6", "DurationMax": "0.9" }
                        ],
                        "GameParameters": [
                            { "Id": "999", "Name": "FireIntensity" }
                        ],
                        "SwitchGroups": [
                            { "Name": "Surface", "Switches": [{ "Id": "11", "Name": "Stone" }, { "Id": "12", "Name": "Wood" }] }
                        ],
                        "StateGroups": [
                            { "Name": "Environment", "States": [{ "Id": "21", "Name": "Cathedral" }] }
                        ],
                        "AuxBusses": [
                            { "Id": "77", "Name": "Reverb_Cathedral" }
                        ]
                    }
                ]
            }
        }"#;
        let parsed = WwiseManifest::parse_soundbanks_info_json(sample_json).expect("parse json");
        assert_eq!(parsed.banks.len(), 2);
        assert_eq!(parsed.events.len(), 1);
        assert_eq!(parsed.events[0].name, "Play_Fireball");
        assert_eq!(parsed.game_parameters.get("FireIntensity"), Some(&999));
        assert_eq!(parsed.switches["Surface"].get("Wood"), Some(&12));
        assert_eq!(parsed.states["Environment"].get("Cathedral"), Some(&21));
        assert_eq!(parsed.aux_buses.get("Reverb_Cathedral"), Some(&77));

        // Parse C++ Wwise_IDs.h
        let sample_header = r#"
        namespace AK {
            namespace EVENTS {
                static const AkUniqueID PLAY_BELL_TOLL = 555111U; // trailing comment!
            }
            namespace SWITCHES {
                namespace SURFACE {
                    namespace SWITCH {
                        static const AkUniqueID ICE = 888U;
                    }
                }
            }
            namespace BANKS {
                static const AkUniqueID MAIN = 3161908922U;
            }
        }
        "#;
        let h_parsed = WwiseManifest::parse_wwise_ids_header(sample_header).expect("parse header");
        assert_eq!(h_parsed.events[0].name, "PLAY_BELL_TOLL");
        assert_eq!(h_parsed.events[0].id, 555111);
        assert_eq!(h_parsed.switches["SURFACE"].get("ICE"), Some(&888));
        assert_eq!(h_parsed.banks[0].name, "MAIN");
    }

    #[test]
    fn ecs_audio_components_ron_json_roundtrip_and_wwise_emulation() {
        let mut src = AudioSourceComp {
            wwise_event: Some("Play_Footstep".into()),
            volume_db: f32::NAN,
            ..Default::default()
        };
        src.sanitize();
        assert!(src.volume_db.is_finite());

        let room = AudioRoomComp {
            reverb_preset: AudioReverbPreset::Cathedral,
            portal_enabled: true,
            portal_linked_door_name: Some("CrystalGate".into()),
            ..Default::default()
        };
        let bank = AudioBankComp::default();
        let listener = AudioListenerComp::default();

        // RON + JSON roundtrip for all 4 components
        let ron_s = ron::to_string(&(&listener, &src, &room, &bank)).expect("RON ser");
        let (l2, s2, r2, b2): (AudioListenerComp, AudioSourceComp, AudioRoomComp, AudioBankComp) =
            ron::from_str(&ron_s).expect("RON de");
        assert_eq!(l2.is_primary, listener.is_primary);
        assert_eq!(s2.wwise_event, src.wwise_event);
        assert_eq!(r2.portal_linked_door_name, room.portal_linked_door_name);
        assert_eq!(b2.bus_layout.buses.len(), bank.bus_layout.buses.len());

        let json_s = serde_json::to_string(&(&listener, &src, &room, &bank)).expect("JSON ser");
        let _: (AudioListenerComp, AudioSourceComp, AudioRoomComp, AudioBankComp) =
            serde_json::from_str(&json_s).expect("JSON de");

        // Wwise Semantic Emulation: Switch Surface=Ice + PostEvent("Play_Footstep") -> real PCM!
        let mut eng = AudioEngine::new(AudioBackendKind::Auto, AudioDriverMode::CaptureOffline);
        assert!(eng.event_map.is_empty(), "Fresh AudioEngine must start with empty event map");
        eng.seed_sample_defaults();
        eng.set_switch("Surface", "Ice", 42).unwrap();
        let pid = eng.post_event("Play_Footstep", Some(42), None).unwrap();
        assert!(pid.0 > 0);
        let pcm = eng.step_and_capture(4096);
        assert!(
            measure_energy(&pcm).rms_total > 0.01,
            "Emulated Wwise Play_Footstep must render audible PCM!"
        );
    }
}
