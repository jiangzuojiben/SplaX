-- SplaX Studio Editor Script: Scene <-> Contents Documentation Sync
-- Decoupled from engine core so projects can freely customize doc paths and sync behavior.

local M = {}

local DOC_PREFIX = "Contents/scenes/"
local SCENE_PREFIX = "scenes/"

local function scene_stem_from_uri(uri: string): string?
	local clean = uri:gsub("^res://", ""):gsub("^preset://", "")
	local name = clean:match("([^/\\]+)$")
	if not name or name == "" then
		return nil
	end
	local stem = name:gsub("%.ron$", ""):gsub("%.json$", "")
	if stem == "" then
		return nil
	end
	return stem
end

local function doc_for_scene(editor, uri: string): string?
	local clean = uri:gsub("^res://", ""):gsub("^preset://", "")
	-- Only map scene files (or preset URIs), not arbitrary assets
	if not uri:match("^preset://") and not clean:match("%.ron$") and not clean:match("%.json$") then
		return nil
	end
	local stem = scene_stem_from_uri(uri)
	if not stem then
		return nil
	end
	local candidate = DOC_PREFIX .. stem .. ".md"
	if editor.asset_exists("res://" .. candidate) then
		return candidate
	end
	return nil
end

local function scene_for_doc(editor, rel_path: string): string?
	local clean = rel_path:gsub("^res://", "")
	if clean:sub(1, #DOC_PREFIX) ~= DOC_PREFIX or clean:sub(-3) ~= ".md" then
		return nil
	end
	local stem = clean:sub(#DOC_PREFIX + 1, #clean - 3)
	if stem == "" then
		return nil
	end
	for _, ext in ipairs({ ".ron", ".json" }) do
		local candidate = SCENE_PREFIX .. stem .. ext
		if editor.asset_exists("res://" .. candidate) then
			return candidate
		end
	end
	return nil
end

-- Strategy A: Switching scenes never steals Viewport focus; if Asset Viewer already has
-- a scene doc tab open under `Contents/scenes/`, silently swap it to the newly loaded scene's doc.
function M.on_scene_loaded(editor, scene_uri: string)
	local next_doc = doc_for_scene(editor, scene_uri)
	if not next_doc then
		return
	end

	local active = editor.active_viewer_asset()
	if active and active:sub(1, #DOC_PREFIX) == DOC_PREFIX then
		if active ~= next_doc then
			editor.replace_viewer_asset(active, next_doc, false)
		end
		return
	end

	for _, tab in ipairs(editor.open_viewer_assets()) do
		if tab:sub(1, #DOC_PREFIX) == DOC_PREFIX then
			if tab ~= next_doc then
				editor.replace_viewer_asset(tab, next_doc, false)
			end
			return
		end
	end
end

-- Generic related-asset links surfaced in Studio Status Bar, Scene Viewer, and Markdown Viewer.
function M.related_assets(editor, rel_path: string)
	local clean = rel_path:gsub("^res://", "")
	local doc = doc_for_scene(editor, rel_path)
	if doc and clean ~= doc then
		return {
			{ label = "Scene Doc", path = doc, action = "view" },
		}
	end

	local scene = scene_for_doc(editor, clean)
	if scene then
		return {
			{ label = "Open Scene", path = scene, action = "load_scene" },
		}
	end

	return nil
end

return M
