"""YCB 物体目录（Python 回退，与 object_catalog.yaml 同步）。"""

OBJECTS = {
    "005_tomato_soup_can": {
        "display_name": "Tomato Soup Can",
        "symmetric": True,
        "primitive": {"type": "cylinder", "radius": 0.033, "height": 0.1016},
        "mesh": "meshes/005_tomato_soup_can.obj",
        "mass": 0.349,
    },
    "006_mustard_bottle": {
        "display_name": "Mustard Bottle",
        "symmetric": False,
        "primitive": {"type": "box", "size": [0.05, 0.08, 0.175]},
        "mesh": "meshes/006_mustard_bottle.obj",
        "mass": 0.603,
    },
    "025_mug": {
        "display_name": "Mug",
        "symmetric": False,
        "primitive": {"type": "cylinder", "radius": 0.04, "height": 0.08},
        "mesh": "meshes/025_mug.obj",
        "mass": 0.118,
    },
    "011_banana": {
        "display_name": "Banana",
        "symmetric": False,
        "primitive": {"type": "box", "size": [0.04, 0.04, 0.18]},
        "mesh": "meshes/011_banana.obj",
        "mass": 0.066,
    },
    "003_cracker_box": {
        "display_name": "Cracker Box",
        "symmetric": False,
        "primitive": {"type": "box", "size": [0.06, 0.158, 0.21]},
        "mesh": "meshes/003_cracker_box.obj",
        "mass": 0.411,
    },
    "wire_clamp_1mm": {
        "display_name": "接触线线夹组合（1mm间隙）",
        "symmetric": False,
        "primitive": {
            "type": "scene",
            "scene": "dropper_1mm",
            "size": [0.0452, 0.0196, 0.0378],
        },
        "mass": 0.12,
        "grasp_axis": "y",
    },
}
