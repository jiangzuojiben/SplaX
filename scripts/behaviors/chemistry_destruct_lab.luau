--!strict
-- Chemistry & Destructibles Lab interactive controller (`chemistry_destruct_lab.ron`):
-- Starts completely quiet on Play so manual Chem Brush / Destruct painting and automated
-- tests see a clean baseline. Hotkeys trigger isolated stations or a guided tour:
--   `1`     : Bay 1 Pyro-Oil Trench ignition (OilFlash -> OilBarrelA -> OilBarrelB chain blast)
--   `2`     : Bay 2 Downwind Wildfire ignition (DryGrassMeadow -> ThermalUpdraft + State.Burning)
--   `3`     : Bay 2 Water Quench (SteamBurst extinguish -> K.ecology char fade & fuel regrowth)
--   `4`     : Bay 3 Cryo-Thermal toggle (Fire melts IceBlock <-> Frost refreezes basin & pool)
--   `5`     : Bay 4 Electro-Hydro Zap (WaterPoolA -> MetalConductor -> ChemDummy_Conductor; stops at Dry Gap)
--   `6`     : Bay 4 Water Bridge over Dry Insulator Gap + Re-Zap (arcs into WaterPoolB & ChemDummy_Insulated)
--   `7`     : Bay 5 Destructibles demo (CantileverBridge anchor sever + Glass vs Metal low-power blast)
--   `W`     : Cycle 3D Wind Field mode (+X Breeze 2.2 -> +X Gale 5.5 -> Calm 0.0)
--   `C`     : Cycle station cameras (MainCamera -> Cam_PyroOil -> Cam_CryoElectro -> Cam_DestructRow)
--   `Space` : Toggle automated timed demo sequence across all chemistry stations
local M = {}

local CAMERA_NAMES = {
	"MainCamera",
	"Cam_PyroOil",
	"Cam_CryoElectro",
	"Cam_DestructRow",
}

local cam_index = 1
local wind_mode = 1
local cryo_melt_next = true
local demo_running = false
local demo_timer = 0.0
local demo_stage = 0

local function pressed_digit(ctx, digit: string): boolean
	return ctx.input.just_pressed(digit) or ctx.input.just_pressed("num" .. digit)
end

local function trigger_bay1_pyro_oil(ctx)
	-- Ignite west end of the recessed oil trench so OilFlash races downwind (+X) into OilBarrelA & OilBarrelB
	ctx.chem.inject_fire(-3.1, -0.9, 0.95, 1.65)
	ctx.chem.inject_fire(-2.1, -0.9, 0.85, 1.50)
	ctx.log("[ChemLab] Bay 1: Ignited Oil Trench -> OilFlash & OilBarrel chain detonation")
end

local function trigger_bay2_wildfire(ctx)
	-- Ignite upwind west edge of DryGrassMeadow so wind drives wildfire east across ChemDummy_Fire
	ctx.chem.inject_fire(-4.0, 1.8, 0.95, 1.55)
	ctx.log("[ChemLab] Bay 2: Ignited DryGrassMeadow -> Downwind wildfire & ThermalUpdraft")
end

local function trigger_bay2_water_quench(ctx)
	-- Douse the burning meadow with Water -> SteamBurst + clean quench + K.ecology regrowth
	ctx.chem.inject_water(-3.4, 1.8, 1.85, 1.70)
	ctx.chem.inject_water(-2.2, 1.8, 1.60, 1.65)
	ctx.log("[ChemLab] Bay 2: Water quench -> SteamBurst extinguish & K.ecology regrowth")
end

local function trigger_bay3_cryo_toggle(ctx)
	if cryo_melt_next then
		ctx.chem.inject_fire(-0.35, 1.65, 1.20, 1.65)
		ctx.log("[ChemLab] Bay 3: Applied Fire -> Melting FrostIceBasin & IceBlock (IceMelted)")
	else
		ctx.chem.inject_frost(-0.35, 1.65, 1.20, 1.70)
		ctx.chem.inject_frost(1.45, 1.70, 1.10, 1.70)
		ctx.log("[ChemLab] Bay 3: Applied Frost -> Refreezing FrostIceBasin & WaterPoolA edge (Frozen)")
	end
	cryo_melt_next = not cryo_melt_next
end

local function trigger_bay4_electro_zap(ctx)
	-- Zap west edge of WaterPoolA: arcs across wet pool + MetalConductorPillar + MetalConduitBar -> ChemDummy_Conductor
	-- Stops strictly at InsulatorStoneRock so WaterPoolB stays uncharged
	ctx.chem.inject_electricity(1.15, 1.70, 0.75, 1.60)
	ctx.log("[ChemLab] Bay 4: Electric pulse -> Conducts across Water+Metal, blocked by Dry Insulator Gap")
end

local function trigger_bay4_bridge_and_zap(ctx)
	-- Pour a conductive water strip across InsulatorStoneRock, then zap WaterPoolA so lightning reaches WaterPoolB!
	ctx.chem.inject_water(3.75, 1.70, 0.95, 1.70)
	ctx.chem.inject_electricity(1.15, 1.70, 0.75, 1.70)
	ctx.log("[ChemLab] Bay 4: Bridged Dry Insulator with Water + Electric pulse -> Reaches WaterPoolB!")
end

local function trigger_bay5_destruct_demo(ctx)
	-- Sever CantileverBridge near left abutment (ExplicitCoords collapse) + compare Glass vs Metal at power 1.4
	local bridge_id = ctx.world.find_by_name("CantileverBridge")
	local glass_id = ctx.world.find_by_name("GlassScreen")
	local metal_id = ctx.world.find_by_name("MetalConductorPillar")
	ctx.destruct.blast({ -0.60, 0.64, -3.10 }, 0.85, 4.0, bridge_id)
	ctx.destruct.blast({ 2.40, 0.55, -0.90 }, 0.70, 1.4, glass_id)
	ctx.destruct.blast({ 2.35, 0.55, 1.70 }, 0.70, 1.4, metal_id)
	ctx.log("[ChemLab] Bay 5: Severed CantileverBridge & ran Glass (shatter) vs Metal (intact) hardness blast")
end

local function apply_wind_mode(ctx)
	if wind_mode == 1 then
		ctx.wind.set_global(1.0, 0.0, 0.0, 2.2)
		ctx.log("[ChemLab] Wind Mode: +X East Breeze (2.2 m/s)")
	elseif wind_mode == 2 then
		ctx.wind.set_global(1.0, 0.0, 0.15, 5.5)
		ctx.log("[ChemLab] Wind Mode: +X Strong Gale (5.5 m/s)")
	else
		ctx.wind.set_global(1.0, 0.0, 0.0, 0.0)
		ctx.log("[ChemLab] Wind Mode: Calm (0.0 m/s)")
	end
end

local function select_camera(ctx, idx)
	local cam_name = CAMERA_NAMES[idx]
	if cam_name ~= nil then
		local cam_id = ctx.world.find_by_name(cam_name)
		if cam_id ~= nil then
			ctx.camera.set_active(cam_id)
		end
	end
end

function M.on_ready(_ctx, _self)
	-- Strictly zero world mutations on Play entry so manual Chem Brush & regression tests start clean.
	cam_index = 1
	wind_mode = 1
	cryo_melt_next = true
	demo_running = false
	demo_timer = 0.0
	demo_stage = 0
end

function M.on_tick(ctx, _self, dt)
	if pressed_digit(ctx, "1") then
		trigger_bay1_pyro_oil(ctx)
	end
	if pressed_digit(ctx, "2") then
		trigger_bay2_wildfire(ctx)
	end
	if pressed_digit(ctx, "3") then
		trigger_bay2_water_quench(ctx)
	end
	if pressed_digit(ctx, "4") then
		trigger_bay3_cryo_toggle(ctx)
	end
	if pressed_digit(ctx, "5") then
		trigger_bay4_electro_zap(ctx)
	end
	if pressed_digit(ctx, "6") then
		trigger_bay4_bridge_and_zap(ctx)
	end
	if pressed_digit(ctx, "7") then
		trigger_bay5_destruct_demo(ctx)
	end
	if ctx.input.just_pressed("w") then
		wind_mode = (wind_mode % 3) + 1
		apply_wind_mode(ctx)
	end
	if ctx.input.just_pressed("c") then
		cam_index = (cam_index % #CAMERA_NAMES) + 1
		select_camera(ctx, cam_index)
	end
	if ctx.input.just_pressed("space") then
		demo_running = not demo_running
		demo_timer = 0.0
		demo_stage = 0
		if demo_running then
			ctx.log("[ChemLab] Auto-Demo STARTED (press Space again to stop)")
		else
			ctx.log("[ChemLab] Auto-Demo STOPPED")
		end
	end

	if demo_running then
		demo_timer += dt
		if demo_timer >= 3.5 then
			demo_timer = 0.0
			demo_stage += 1
			if demo_stage == 1 then
				trigger_bay2_wildfire(ctx)
			elseif demo_stage == 2 then
				trigger_bay1_pyro_oil(ctx)
			elseif demo_stage == 3 then
				trigger_bay2_water_quench(ctx)
			elseif demo_stage == 4 then
				cryo_melt_next = true
				trigger_bay3_cryo_toggle(ctx)
			elseif demo_stage == 5 then
				trigger_bay4_electro_zap(ctx)
			elseif demo_stage == 6 then
				trigger_bay4_bridge_and_zap(ctx)
			else
				demo_running = false
				ctx.log("[ChemLab] Auto-Demo COMPLETE")
			end
		end
	end
end

return M
