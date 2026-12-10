"""Build the proposal's 15-row tomato layout in Unreal Editor.

Run with the FarmEnvironment level open. The script removes the old random
wheat foliage and adds one deliberate tomato plant at each of the 180 logical
stations used by the AirSim full-field validation mission. The three imported
tomato growth stages visually distinguish planting, watering, and inspection.
"""

import csv
from pathlib import Path

import unreal


LEVEL_PATH = "/Game/MasterFarm/FarmEnvironment"
CROP_ACTOR_PREFIX = "CropStation_"
SCAN_POINT_PREFIX = "CropScanPoint_"
# The soil-row cubes end at Z=10 cm. Setting the crop's lowest bound to Z=6
# embeds the stem by 4 cm so every plant visibly grows from the soil.
CROP_BASE_Z_CM = 6.0
# Keep the selected layout beside this script. This makes the repository
# portable and lets Unreal Editor rebuild either supplied farm without a
# machine-specific absolute path.
LAYOUT_PATH = Path(__file__).resolve().with_name(
    "presentation_crop_layout.csv"
)
CROP_MESH_PATHS = {
    "planting": "/Game/Fab/Stylized_Tomato_Stages/SM_Tomato_Lv1",
    "watering": "/Game/Fab/Stylized_Tomato_Stages/SM_Tomato_Lv2",
    "inspection": "/Game/Fab/Stylized_Tomato_Stages/SM_Tomato_Lv3",
}
# These are existing, compiled, unlit Engine materials.  Using them directly
# avoids the unreliable editor-time material-instance creation that previously
# stopped the script after creating only the green seedling material.
CROP_MATERIAL_PATHS = {
    "planting": (
        "/Engine/EngineDebugMaterials/VertexColorViewMode_GreenOnly"
    ),
    "watering": (
        "/Engine/ArtTools/RenderToTexture/Materials/Debug/"
        "M_Emissive_Color_127-127-0"
    ),
    "inspection": (
        "/Engine/EngineDebugMaterials/VertexColorViewMode_RedOnly"
    ),
}
CROP_DISPLAY_SCALES = {
    "planting": 3.00,
    "watering": 2.20,
    "inspection": 2.50,
}


def _load_layout():
    if not LAYOUT_PATH.exists():
        raise RuntimeError(f"Crop layout CSV was not found: {LAYOUT_PATH}")

    with LAYOUT_PATH.open(newline="") as input_file:
        records = list(csv.DictReader(input_file))

    rows = {int(record["row_label"]) for record in records}
    stations = {int(record["station_label"]) for record in records}
    if len(records) != 180 or rows != set(range(1, 16)):
        raise RuntimeError(
            "Expected the proposal layout: 15 rows and 180 total stations."
        )
    if stations != set(range(1, 13)):
        raise RuntimeError("Expected 12 crop stations in every row.")
    return records


def _load_meshes():
    meshes = {
        task_type: unreal.load_asset(path)
        for task_type, path in CROP_MESH_PATHS.items()
    }
    missing = [
        CROP_MESH_PATHS[task_type]
        for task_type, mesh in meshes.items()
        if mesh is None
    ]
    if missing:
        raise RuntimeError(f"Could not load crop meshes: {missing}")

    return meshes


def _load_materials():
    materials = {
        task_type: unreal.load_asset(path)
        for task_type, path in CROP_MATERIAL_PATHS.items()
    }
    missing = [
        CROP_MATERIAL_PATHS[task_type]
        for task_type, material in materials.items()
        if material is None
    ]
    if missing:
        raise RuntimeError(f"Could not load crop display materials: {missing}")
    return materials


def _actor_subsystem():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def _prepare_level(actor_subsystem):
    prior_presentation_actors = []
    legacy_foliage_actors = []

    for actor in actor_subsystem.get_all_level_actors():
        label = actor.get_actor_label()
        class_name = actor.get_class().get_name()

        if (
            label.startswith(CROP_ACTOR_PREFIX)
            or label.startswith(SCAN_POINT_PREFIX)
        ):
            prior_presentation_actors.append(actor)
        elif class_name == "InstancedFoliageActor":
            legacy_foliage_actors.append(actor)

    if prior_presentation_actors:
        actor_subsystem.destroy_actors(prior_presentation_actors)
        unreal.log(
            f"Removed {len(prior_presentation_actors)} prior presentation "
            "crop actors before rebuilding."
        )

    if legacy_foliage_actors:
        actor_subsystem.destroy_actors(legacy_foliage_actors)
        unreal.log(
            f"Removed {len(legacy_foliage_actors)} legacy random wheat "
            "foliage actors from the presentation level."
        )


def _spawn_crop(
        actor_subsystem,
        mesh,
        material,
        record,
        instance_index,
        offset_x_cm,
        offset_y_cm,
):
    row = int(record["row"])
    column = int(record["column"])
    task_type = record["task_type"]
    target_location = unreal.Vector(
        float(record["world_x_m"]) * 100.0 + offset_x_cm,
        float(record["world_y_m"]) * 100.0 + offset_y_cm,
        CROP_BASE_Z_CM,
    )
    actor = actor_subsystem.spawn_actor_from_class(
        unreal.StaticMeshActor,
        target_location,
        unreal.Rotator(0.0, 0.0, 0.0),
    )
    actor.set_actor_label(
        f"{CROP_ACTOR_PREFIX}R{row + 1:02d}_S{column + 1:02d}_"
        f"{task_type}_{instance_index + 1}"
    )
    actor.set_folder_path(f"MasterFarm/PresentationCrops/{task_type.title()}")
    display_scale = CROP_DISPLAY_SCALES[task_type]
    actor.set_actor_scale3d(
        unreal.Vector(display_scale, display_scale, display_scale)
    )
    actor.set_actor_enable_collision(False)
    actor.set_editor_property(
        "tags",
        [
            unreal.Name("PresentationCrop"),
            unreal.Name(f"Task_{task_type}"),
            unreal.Name(f"Row_{row + 1}"),
            unreal.Name(f"Station_{column + 1}"),
        ],
    )

    component = actor.get_editor_property("static_mesh_component")
    component.set_static_mesh(mesh)
    component.set_material(0, material)
    component.set_editor_property("mobility", unreal.ComponentMobility.STATIC)

    # The source FBX growth stages were laid out side-by-side for a showcase,
    # so their geometry is not centered on each mesh pivot. Recenter from the
    # actual scaled/rotated actor bounds and place the lowest point on the soil.
    bounds_origin, bounds_extent = actor.get_actor_bounds(False, False)
    current_location = actor.get_actor_location()
    actor.set_actor_location(
        unreal.Vector(
            current_location.x + target_location.x - bounds_origin.x,
            current_location.y + target_location.y - bounds_origin.y,
            current_location.z
            + CROP_BASE_Z_CM
            - (bounds_origin.z - bounds_extent.z),
        ),
        False,
        False,
    )
    return actor


def _spawn_scan_point(actor_subsystem, record):
    """Save an invisible anchor at the exact center of a crop station."""
    row = int(record["row"])
    column = int(record["column"])
    anchor_name = (
        f"{SCAN_POINT_PREFIX}R{row + 1:02d}_S{column + 1:02d}"
    )
    target_location = unreal.Vector(
        float(record["world_x_m"]) * 100.0,
        float(record["world_y_m"]) * 100.0,
        CROP_BASE_Z_CM,
    )
    actor = actor_subsystem.spawn_actor_from_class(
        unreal.TargetPoint,
        target_location,
        unreal.Rotator(0.0, 0.0, 0.0),
    )
    actor.set_actor_label(anchor_name)
    actor.set_folder_path("MasterFarm/CropScanPoints")
    actor.set_editor_property(
        "tags",
        [
            unreal.Name("CropScanPoint"),
            unreal.Name(anchor_name),
            unreal.Name(f"Row_{row + 1}"),
            unreal.Name(f"Station_{column + 1}"),
        ],
    )
    return actor


def build_presentation_farm():
    level_subsystem = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not level_subsystem.load_level(LEVEL_PATH):
        raise RuntimeError(f"Could not load level: {LEVEL_PATH}")

    records = _load_layout()
    meshes = _load_meshes()
    materials = _load_materials()
    actor_subsystem = _actor_subsystem()
    _prepare_level(actor_subsystem)

    created = 0
    created_scan_points = 0
    seedling_stations = 0
    for record in records:
        _spawn_scan_point(actor_subsystem, record)
        created_scan_points += 1
        cluster_size = int(record["cluster_size"])
        if record["task_type"] == "planting":
            seedling_stations += 1

        for instance_index in range(cluster_size):
            _spawn_crop(
                actor_subsystem,
                meshes[record["task_type"]],
                materials[record["task_type"]],
                record,
                instance_index,
                0.0,
                0.0,
            )
            created += 1

    if not level_subsystem.save_current_level():
        raise RuntimeError("Unreal could not save the FarmEnvironment level.")

    unreal.log(
        "PRESENTATION FARM COMPLETE: "
        f"15 rows, 180 logical stations, {created} visible crop meshes, "
        f"{created_scan_points} exact scan-point anchors, including "
        f"{seedling_stations} small planting seedlings."
    )


build_presentation_farm()
