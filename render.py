import subprocess, os


def render(pose_file, intrinsic_file, blender_path="blender",
           model_file="", origin=(0, 0, 0),
           output_dir="", output_name="render",
           f_mm=8.8, exposure=5, sensor_width=13.2, sensor_height=8.8,
           engine="EEVEE"):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "backend", "blender_render.py")
    is_blend = model_file.lower().endswith(".blend") if model_file else False

    cmd = [blender_path, "-b"]
    if is_blend:
        cmd.append(model_file)
    cmd += [
        "-P", script, "--",
        "--pose_file", pose_file,
        "--intrinsic_file", intrinsic_file,
        "--origin_x", str(origin[0]),
        "--origin_y", str(origin[1]),
        "--origin_z", str(origin[2]),
        "--output_dir", output_dir,
        "--output_name", output_name,
        "--f_mm", str(f_mm),
        "--exposure", str(exposure),
        "--sensor_width", str(sensor_width),
        "--sensor_height", str(sensor_height),
        "--engine", engine,
    ]
    if model_file and not is_blend:
        cmd += ["--model", model_file]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        cwd=os.path.dirname(os.path.abspath(__file__)))
    for line in proc.stdout:
        line = line.strip()
        if line:
            print(line)
    proc.wait()
    return proc.returncode


def render_depth(pose_file, intrinsic_file,
                 blender_path="blender", model_file="",
                 origin=(0, 0, 0), output_dir="", output_name="depth",
                 f_mm=8.8, engine="EEVEE"):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "backend", "depth_render.py")
    is_blend = model_file.lower().endswith(".blend") if model_file else False

    cmd = [blender_path, "-b"]
    if is_blend:
        cmd.append(model_file)
    cmd += [
        "-P", script, "--",
        "--pose_file", pose_file,
        "--intrinsic_file", intrinsic_file,
        "--origin_x", str(origin[0]),
        "--origin_y", str(origin[1]),
        "--origin_z", str(origin[2]),
        "--output_dir", output_dir,
        "--output_name", output_name,
        "--f_mm", str(f_mm),
        "--engine", engine,
    ]
    if model_file and not is_blend:
        cmd += ["--model", model_file]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        cwd=os.path.dirname(os.path.abspath(__file__)))
    for line in proc.stdout:
        line = line.strip()
        if line:
            print(f"[depth] {line}")
    proc.wait()
    return proc.returncode


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("pose_file")
    p.add_argument("intrinsic_file")
    p.add_argument("--model", default="")
    p.add_argument("--origin_x", type=float, default=0)
    p.add_argument("--origin_y", type=float, default=0)
    p.add_argument("--origin_z", type=float, default=0)
    p.add_argument("--output_dir", default="")
    p.add_argument("--output_name", default="render")
    p.add_argument("--f_mm", type=float, default=8.8)
    p.add_argument("--blender", default="blender")
    a = p.parse_args()
    rc = render(a.pose_file, a.intrinsic_file,
                blender_path=a.blender, model_file=a.model,
                origin=(a.origin_x, a.origin_y, a.origin_z),
                output_dir=a.output_dir, output_name=a.output_name,
                f_mm=a.f_mm)
    exit(rc)
