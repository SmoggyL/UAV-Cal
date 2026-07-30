import os, numpy as np
from scipy.spatial.transform import Rotation as R
from utils import qvec2rotmat, rotmat2qvec, wgs84_to_cgcs2000


def convert_exif(exif, name, output_dir, intrinsics=None):
    os.makedirs(output_dir, exist_ok=True)

    if intrinsics is None:
        intrinsics = {"f_mm": 8.8, "sensor_width": 13.2, "sensor_height": 8.8,
                      "width": 5472, "height": 3648}

    x, y, z = wgs84_to_cgcs2000(exif["gps_lon"], exif["gps_lat"], exif["gps_alt"])

    rotation = R.from_euler("zxy",
        [exif["yaw"], 90.0 - exif["pitch"], exif["roll"]], degrees=True)
    qw, qx, qy, qz = rotmat2qvec(rotation.as_matrix())

    with open(os.path.join(output_dir, "pose.txt"), "w") as f:
        f.write(f"{name} {qw} {qx} {qy} {qz} {x} {y} {z}\n")

    iw = int(intrinsics["width"])
    ih = int(intrinsics["height"])
    fx = intrinsics["f_mm"] * iw / intrinsics["sensor_width"]
    fy = intrinsics["f_mm"] * ih / intrinsics["sensor_height"]
    cx = iw / 2.0
    cy = ih / 2.0
    with open(os.path.join(output_dir, "intrinsic.txt"), "w") as f:
        f.write(f"{name} PINHOLE {iw} {ih} {fx:.1f} {fy:.1f} {cx:.1f} {cy:.1f}\n")


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 4:
        print("Usage: python convert_exif.py <exif_json> <name> <output_dir>")
        sys.exit(1)
    exif = json.loads(sys.argv[1])
    convert_exif(exif, sys.argv[2], sys.argv[3])
    print("Done")
