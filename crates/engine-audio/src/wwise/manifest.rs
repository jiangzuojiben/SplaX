use crate::wwise::fnv::wwise_fnv1_hash;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// One Wwise Event entry discovered from `SoundBanksInfo.json` or `Wwise_IDs.h`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WwiseEventInfo {
    pub id: u32,
    pub name: String,
    pub bank_name: String,
    pub duration_min: Option<f32>,
    pub duration_max: Option<f32>,
}

/// One Wwise SoundBank metadata entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WwiseBankInfo {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub event_names: Vec<String>,
    pub media_count: usize,
}

/// Parsed Audiokinetic Wwise project metadata manifest (`SoundBanksInfo.json` or `Wwise_IDs.h`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WwiseManifest {
    pub platform: String,
    pub base_platform: String,
    pub schema_version: Option<String>,
    pub banks: Vec<WwiseBankInfo>,
    pub events: Vec<WwiseEventInfo>,
    pub game_parameters: BTreeMap<String, u32>,
    pub switches: BTreeMap<String, BTreeMap<String, u32>>,
    pub states: BTreeMap<String, BTreeMap<String, u32>>,
    pub aux_buses: BTreeMap<String, u32>,
    pub triggers: BTreeMap<String, u32>,
}

impl WwiseManifest {
    /// Load from either a `SoundBanksInfo.json` or a C++ `Wwise_IDs.h` file.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read Wwise manifest '{}': {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "h" || ext == "hpp" {
            Self::parse_wwise_ids_header(&text)
        } else {
            Self::parse_soundbanks_info_json(&text)
        }
    }

    /// Parse Audiokinetic Wwise `SoundBanksInfo.json` (compatible with Wwise 2021, 2022, 2023 & 2024 schemas).
    pub fn parse_soundbanks_info_json(json_text: &str) -> Result<Self, String> {
        let root: serde_json::Value = serde_json::from_str(json_text)
            .map_err(|e| format!("Invalid SoundBanksInfo.json: {e}"))?;
        let info = root.get("SoundBanksInfo").unwrap_or(&root);

        let mut manifest = Self {
            platform: info
                .get("Platform")
                .and_then(|v| v.as_str())
                .unwrap_or("Windows")
                .to_string(),
            base_platform: info
                .get("BasePlatform")
                .and_then(|v| v.as_str())
                .unwrap_or("Windows")
                .to_string(),
            schema_version: info
                .get("SchemaVersion")
                .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string()))),
            ..Default::default()
        };

        let parse_u32_id = |obj: &serde_json::Value, name: &str| -> u32 {
            obj.get("Id")
                .and_then(|v| {
                    v.as_u64()
                        .map(|n| n as u32)
                        .or_else(|| v.as_str().and_then(|s| s.parse::<u32>().ok()))
                })
                .unwrap_or_else(|| wwise_fnv1_hash(name))
        };

        let parse_f32_opt = |obj: &serde_json::Value, key: &str| -> Option<f32> {
            obj.get(key).and_then(|v| {
                v.as_f64()
                    .map(|f| f as f32)
                    .or_else(|| v.as_str().and_then(|s| s.parse::<f32>().ok()))
            })
        };

        if let Some(banks) = info.get("SoundBanks").and_then(|v| v.as_array()) {
            for bank in banks {
                let bank_name = bank
                    .get("ShortName")
                    .or_else(|| bank.get("Name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown")
                    .to_string();
                let bank_id = parse_u32_id(bank, &bank_name);
                let bank_path = bank
                    .get("Path")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&bank_name)
                    .to_string();

                let mut bank_events = Vec::new();
                // Wwise 2022+ uses `Events`, Wwise 2021 uses `IncludedEvents`
                let events_arr = bank
                    .get("Events")
                    .or_else(|| bank.get("IncludedEvents"))
                    .and_then(|v| v.as_array());
                if let Some(ev_list) = events_arr {
                    for ev in ev_list {
                        let Some(ev_name) = ev.get("Name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let ev_id = parse_u32_id(ev, ev_name);
                        bank_events.push(ev_name.to_string());
                        manifest.events.push(WwiseEventInfo {
                            id: ev_id,
                            name: ev_name.to_string(),
                            bank_name: bank_name.clone(),
                            duration_min: parse_f32_opt(ev, "DurationMin"),
                            duration_max: parse_f32_opt(ev, "DurationMax"),
                        });
                    }
                }

                // GameParameters (RTPCs)
                if let Some(gps) = bank.get("GameParameters").and_then(|v| v.as_array()) {
                    for gp in gps {
                        if let Some(n) = gp.get("Name").and_then(|v| v.as_str()) {
                            manifest
                                .game_parameters
                                .insert(n.to_string(), parse_u32_id(gp, n));
                        }
                    }
                }

                // SwitchGroups
                if let Some(sgs) = bank.get("SwitchGroups").and_then(|v| v.as_array()) {
                    for sg in sgs {
                        if let Some(gname) = sg.get("Name").and_then(|v| v.as_str()) {
                            let entry = manifest.switches.entry(gname.to_string()).or_default();
                            if let Some(vals) = sg.get("Switches").and_then(|v| v.as_array()) {
                                for val in vals {
                                    if let Some(vname) = val.get("Name").and_then(|v| v.as_str()) {
                                        entry.insert(vname.to_string(), parse_u32_id(val, vname));
                                    }
                                }
                            }
                        }
                    }
                }

                // StateGroups
                if let Some(stgs) = bank.get("StateGroups").and_then(|v| v.as_array()) {
                    for stg in stgs {
                        if let Some(gname) = stg.get("Name").and_then(|v| v.as_str()) {
                            let entry = manifest.states.entry(gname.to_string()).or_default();
                            if let Some(vals) = stg.get("States").and_then(|v| v.as_array()) {
                                for val in vals {
                                    if let Some(vname) = val.get("Name").and_then(|v| v.as_str()) {
                                        entry.insert(vname.to_string(), parse_u32_id(val, vname));
                                    }
                                }
                            }
                        }
                    }
                }

                // AuxBusses
                if let Some(aux) = bank.get("AuxBusses").and_then(|v| v.as_array()) {
                    for ab in aux {
                        if let Some(n) = ab.get("Name").and_then(|v| v.as_str()) {
                            manifest
                                .aux_buses
                                .insert(n.to_string(), parse_u32_id(ab, n));
                        }
                    }
                }

                // Triggers
                if let Some(trigs) = bank.get("Triggers").and_then(|v| v.as_array()) {
                    for tr in trigs {
                        if let Some(n) = tr.get("Name").and_then(|v| v.as_str()) {
                            manifest
                                .triggers
                                .insert(n.to_string(), parse_u32_id(tr, n));
                        }
                    }
                }

                let media_count = bank
                    .get("Media")
                    .or_else(|| bank.get("IncludedMemoryFiles"))
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);

                manifest.banks.push(WwiseBankInfo {
                    id: bank_id,
                    name: bank_name,
                    path: bank_path,
                    event_names: bank_events,
                    media_count,
                });
            }
        }

        Ok(manifest)
    }

    /// Parse Audiokinetic's generated C++ `Wwise_IDs.h` header (`namespace AK { namespace EVENTS { ... } }`).
    pub fn parse_wwise_ids_header(header_text: &str) -> Result<Self, String> {
        let mut manifest = Self {
            platform: "Header".to_string(),
            base_platform: "Generic".to_string(),
            ..Default::default()
        };

        let mut ns_stack: Vec<String> = Vec::new();
        for raw_line in header_text.lines() {
            let line = raw_line.trim();
            if let Some(rest) = line.strip_prefix("namespace ") {
                let name = rest
                    .trim_end_matches('{')
                    .trim()
                    .to_string();
                if !name.is_empty() {
                    ns_stack.push(name);
                }
                continue;
            }
            if line.starts_with('}') {
                ns_stack.pop();
                continue;
            }
            if let Some(eq_pos) = line.find('=') {
                if line.contains("AkUniqueID") {
                    let lhs = line[..eq_pos].trim();
                    let sym_name = lhs.split_whitespace().last().unwrap_or("").trim();
                    let rhs_stmt = line[eq_pos + 1..]
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim();
                    let rhs = rhs_stmt
                        .trim_end_matches('U')
                        .trim_end_matches('u')
                        .trim();
                    let Ok(id) = rhs.parse::<u32>() else {
                        continue;
                    };
                    if sym_name.is_empty() {
                        continue;
                    }
                    let ns_path: Vec<&str> = ns_stack.iter().map(String::as_str).collect();
                    if ns_path.contains(&"EVENTS") {
                        manifest.events.push(WwiseEventInfo {
                            id,
                            name: sym_name.to_string(),
                            bank_name: "Wwise_IDs.h".to_string(),
                            duration_min: None,
                            duration_max: None,
                        });
                    } else if ns_path.contains(&"BANKS") {
                        manifest.banks.push(WwiseBankInfo {
                            id,
                            name: sym_name.to_string(),
                            path: format!("{sym_name}.bnk"),
                            event_names: Vec::new(),
                            media_count: 0,
                        });
                    } else if ns_path.contains(&"GAME_PARAMETERS") {
                        manifest.game_parameters.insert(sym_name.to_string(), id);
                    } else if ns_path.contains(&"AUX_BUSSES") {
                        manifest.aux_buses.insert(sym_name.to_string(), id);
                    } else if ns_path.contains(&"TRIGGERS") {
                        manifest.triggers.insert(sym_name.to_string(), id);
                    } else if let Some(pos) = ns_path.iter().position(|&s| s == "SWITCHES") {
                        if ns_path.get(pos + 2) == Some(&"SWITCH") {
                            if let Some(&group) = ns_path.get(pos + 1) {
                                manifest
                                    .switches
                                    .entry(group.to_string())
                                    .or_default()
                                    .insert(sym_name.to_string(), id);
                            }
                        }
                    } else if let Some(pos) = ns_path.iter().position(|&s| s == "STATES") {
                        if ns_path.get(pos + 2) == Some(&"STATE") {
                            if let Some(&group) = ns_path.get(pos + 1) {
                                manifest
                                    .states
                                    .entry(group.to_string())
                                    .or_default()
                                    .insert(sym_name.to_string(), id);
                            }
                        }
                    }
                }
            }
        }

        Ok(manifest)
    }

    /// Built-in sample manifest mirroring the events/RTPCs/switches used by `audio_showcase` & `gameplay_arena`.
    pub fn gameplay_sample() -> Self {
        let mut m = Self {
            platform: "Windows".to_string(),
            base_platform: "Windows".to_string(),
            schema_version: Some("16".to_string()),
            ..Default::default()
        };
        let events = [
            "Play_Footstep",
            "Play_SwordSlash",
            "Play_Fireball",
            "Play_FrostNova",
            "Play_Lightning",
            "Play_HealShrine",
            "Play_GateOpen",
            "Play_Bell_Toll",
            "Play_Fountain_Loop",
            "Play_Campfire_Loop",
            "Play_Wind_Loop",
        ];
        m.banks.push(WwiseBankInfo {
            id: wwise_fnv1_hash("Init"),
            name: "Init".to_string(),
            path: "Init.bnk".to_string(),
            event_names: Vec::new(),
            media_count: 0,
        });
        m.banks.push(WwiseBankInfo {
            id: wwise_fnv1_hash("Main"),
            name: "Main".to_string(),
            path: "Main.bnk".to_string(),
            event_names: events.iter().map(|s| s.to_string()).collect(),
            media_count: events.len(),
        });
        for ev in events {
            m.events.push(WwiseEventInfo {
                id: wwise_fnv1_hash(ev),
                name: ev.to_string(),
                bank_name: "Main".to_string(),
                duration_min: Some(0.2),
                duration_max: Some(2.0),
            });
        }
        for gp in [
            "PlayerSpeed",
            "FireIntensity",
            "PortalOpening",
            "MasterVolume",
            "SFXVolume",
        ] {
            m.game_parameters
                .insert(gp.to_string(), wwise_fnv1_hash(gp));
        }
        let mut surface = BTreeMap::new();
        for s in ["Stone", "Wood", "Water", "Ice"] {
            surface.insert(s.to_string(), wwise_fnv1_hash(s));
        }
        m.switches.insert("Surface".to_string(), surface);

        let mut env_state = BTreeMap::new();
        for s in ["Outdoor", "Cathedral", "Combat"] {
            env_state.insert(s.to_string(), wwise_fnv1_hash(s));
        }
        m.states.insert("Environment".to_string(), env_state);

        for aux in ["Reverb_Cathedral", "Reverb_StoneHall", "Reverb_Courtyard"] {
            m.aux_buses.insert(aux.to_string(), wwise_fnv1_hash(aux));
        }
        m
    }
}
