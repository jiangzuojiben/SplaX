use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Optional entry assigning an `InputMappingContext` with explicit priority on Play start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ContextBindingEntry {
    pub context: String,
    #[serde(default)]
    pub priority: i32,
}

/// Open ECS component (`type_id = "player_input"`) binding an entity (hero, vehicle, turret)
/// to a specific local player index (`0..3`) and its default Input Mapping Contexts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlayerInputComp {
    /// Local player slot (`0` = Player 1, `1` = Player 2, ... up to `3`).
    #[serde(default)]
    pub player_index: u8,
    /// Mapping contexts automatically activated for this player when entering Play mode.
    #[serde(default)]
    pub default_contexts: Vec<ContextBindingEntry>,
    /// Automatically possess / bind input when spawned in Play mode.
    #[serde(default = "default_true")]
    pub auto_possess: bool,
    /// Suppress gameplay actions when `engine-ui` captures pointer/focus.
    #[serde(default = "default_true")]
    pub block_when_ui_focused: bool,
    /// Optional explicit gamepad slot pairing (`None` = auto-pair `player_index`).
    #[serde(default)]
    pub paired_gamepad_slot: Option<u8>,
}

impl Default for PlayerInputComp {
    fn default() -> Self {
        Self {
            player_index: 0,
            default_contexts: vec![ContextBindingEntry {
                context: "IMC_Gameplay".into(),
                priority: 0,
            }],
            auto_possess: true,
            block_when_ui_focused: true,
            paired_gamepad_slot: None,
        }
    }
}
