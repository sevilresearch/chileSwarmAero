# Unreal farm setup

## 1. Install the Blocks project and copy the farm level

Use the **editable Blocks project** from [Cosys-AirSim v3.3 for Unreal Engine 5.5](https://github.com/Cosys-Lab/Cosys-AirSim/releases/tag/5.5-v3.3) with the matching AirSim plugin. The editable project opens through `Blocks.uproject`. Enable AirSim, Python Editor Script Plugin, and Editor Scripting Utilities in **Edit → Plugins**, then restart the editor if prompted. [Unreal Engine 5.5 editor scripting setup](https://dev.epicgames.com/documentation/en-us/unreal-engine/scripting-the-unreal-editor-using-python?application_version=5.5)

Copy the included [`Content/MasterFarm/`](Content/MasterFarm/) folder from this guide's directory into the Blocks project's `Content/` directory. Keep the folder and asset names so their Unreal references resolve.

| Included file | Destination within Blocks |
| --- | --- |
| `FarmEnvironment.umap` | `Content/MasterFarm/FarmEnvironment.umap` |
| `M_FarmSoil.uasset` | `Content/MasterFarm/M_FarmSoil.uasset` |
| `M_FarmGrass.uasset` | `Content/MasterFarm/M_FarmGrass.uasset` |

The level contains the ground, 15 soil rows, launch pad, lighting, and player start. It uses the cube at `/Game/Geometry/Meshes/1M_Cube` from the Blocks project and Unreal's built-in shapes, sky, and display materials. Install the tomato meshes before opening `FarmEnvironment`.

## 2. Download and import the tomato meshes

The final field uses all three plant stages from [Free Pack - Stylized Tomato by PolyOne Studio on Fab](https://www.fab.com/listings/24d53823-a668-4181-8d5d-302a1279d947). The original import record identifies `free_pack_stylized_tomato.fbx` from that listing.

1. Download the FBX format from Fab and extract the files.
2. In the Blocks project's Unreal Content Browser, open or create `Content/Fab/Stylized_Tomato_Stages`. This corresponds to `/Game/Fab/Stylized_Tomato_Stages` in Unreal and `Blocks/Content/Fab/Stylized_Tomato_Stages/` on disk.
3. Import `free_pack_stylized_tomato.fbx` as static meshes with **Combine Meshes** cleared. For the presentation setup, clear **Import Materials**, **Import Textures**, and **Import Animations**. The builder applies the display materials when it places the crops. [Unreal Engine 5.5 FBX Static Mesh Pipeline](https://dev.epicgames.com/documentation/en-us/unreal-engine/fbx-static-mesh-pipeline-in-unreal-engine?application_version=5.5)
4. Check the asset names after import. Rename the three plant meshes to the exact names below if the importer adds a filename prefix. Save the assets.

| Task | Expected mesh in `/Game/Fab/Stylized_Tomato_Stages/` | Built-in display material applied by the builder |
| --- | --- | --- |
| Planting | `SM_Tomato_Lv1` | `/Engine/EngineDebugMaterials/VertexColorViewMode_GreenOnly` |
| Watering | `SM_Tomato_Lv2` | `/Engine/ArtTools/RenderToTexture/Materials/Debug/M_Emissive_Color_127-127-0` |
| Inspection | `SM_Tomato_Lv3` | `/Engine/EngineDebugMaterials/VertexColorViewMode_RedOnly` |

## 3. Select a layout and build the crop stations

Choose the CSV that matches the validation case.

- [`standard_full_field_15x12.csv`](layouts/standard_full_field_15x12.csv) provides the mixed crop layout for full-field and failure validation.
- [`unequal_workload_visualization_15x12.csv`](layouts/unequal_workload_visualization_15x12.csv) provides the task-structured layout for the controlled workload demonstration.

Copy the chosen CSV and [`build_presentation_farm.py`](build_presentation_farm.py) to `Blocks/Content/Python/`. Rename the copied CSV to `presentation_crop_layout.csv`. In Unreal Editor, open `Content/MasterFarm/FarmEnvironment`. Open the Output Log in **Cmd** mode and run the following, replacing the example with your absolute script path. [Unreal Engine 5.5 Python console](https://dev.epicgames.com/documentation/en-us/unreal-engine/scripting-the-unreal-editor-using-python?application_version=5.5#the-py-console-command)

```text
py "/path/to/Blocks/Content/Python/build_presentation_farm.py"
```

The builder places the crops and 180 corresponding scan anchors. Wait for `PRESENTATION FARM COMPLETE` and save the level. Rebuild with the matching CSV each time you switch validation layouts.

The layout is also used as ground truth by the AirSim full-field and failure runners. Their default location is `~/Cosys-AirSim/Unreal/Environments/Blocks/Content/Python/presentation_crop_layout.csv`. If Blocks is installed elsewhere, update `UNREAL_GROUND_TRUTH` in the two full-field runners and `airsim_midmission_failure_validation.py` to point to the same CSV.

## 4. Connect and run a mission

Complete the [Python setup](../README.md#python-setup) and save a copy of [`airsim_settings.example.json`](../config/airsim_settings.example.json) as `Documents/AirSim/settings.json`. Open `FarmEnvironment` and press **Play**. From a separate terminal with the repository's Python environment active, check the connection:

```bash
python -c "import cosysairsim as a; c = a.MultirotorClient(); c.confirmConnection(); print(c.listVehicles())"
```

You should see `Drone1`, `Drone2`, and `Drone3`. With the mixed crop layout, start a PCP full-field mission from the repository root:

```bash
python airsim_pcp_full_field_validation.py
```

The mission records results and downward-camera images under the repository's `logs/` directory. Use the [validation commands](../README.md#running-the-final-airsim-validations) to select a different mission.
