import exifread
from pyexiv2 import Image as PyexivImage


def read_exif(image_path):
    with open(image_path, "rb") as f:
        exif_data = exifread.process_file(f, details=False)

    gps_lat_tag = "GPS GPSLatitude"
    gps_lon_tag = "GPS GPSLongitude"
    gps_alt_tag = "GPS GPSAltitude"
    gps_lat_ref_tag = "GPS GPSLatitudeRef"
    gps_lon_ref_tag = "GPS GPSLongitudeRef"

    if gps_lat_tag not in exif_data or gps_lon_tag not in exif_data:
        return None

    lat_v = exif_data[gps_lat_tag].values
    lat_ref = exif_data[gps_lat_ref_tag].values
    lon_v = exif_data[gps_lon_tag].values
    lon_ref = exif_data[gps_lon_ref_tag].values
    alt_v = exif_data[gps_alt_tag].values

    gps_lat = (float(lat_v[0].num) / float(lat_v[0].den) +
               float(lat_v[1].num) / float(lat_v[1].den) / 60.0 +
               float(lat_v[2].num) / float(lat_v[2].den) / 3600.0)
    gps_lon = (float(lon_v[0].num) / float(lon_v[0].den) +
               float(lon_v[1].num) / float(lon_v[1].den) / 60.0 +
               float(lon_v[2].num) / float(lon_v[2].den) / 3600.0)
    gps_alt = float(alt_v[0].num) / float(alt_v[0].den)

    if lat_ref != "N":
        gps_lat = -gps_lat
    if lon_ref != "E":
        gps_lon = -gps_lon

    create_time = str(exif_data.get("EXIF DateTimeOriginal", "").values) if "EXIF DateTimeOriginal" in exif_data else ""

    try:
        img = PyexivImage(image_path)
        xmp = img.read_xmp()
        img.close()
        yaw = float(eval(xmp.get("Xmp.drone-dji.GimbalYawDegree", "0")))
        pitch = float(eval(xmp.get("Xmp.drone-dji.GimbalPitchDegree", "0")))
        roll = float(eval(xmp.get("Xmp.drone-dji.GimbalRollDegree", "0")))
    except Exception:
        yaw = pitch = roll = 0.0

    return {
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "gps_alt": gps_alt,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "create_time": create_time,
    }


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print('Usage: python read_exif.py <image_path>')
        sys.exit(1)
    result = read_exif(sys.argv[1])
    print(json.dumps(result, indent=2))
