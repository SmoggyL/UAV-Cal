import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import cv2


def find_depth_file(out_dir, base):
    """在输出目录中查找实际深度 EXR 文件，兼容 0001 后缀。"""
    if not os.path.isdir(out_dir):
        return None
    candidates = [
        os.path.join(out_dir, f"{base}_depth.exr"),
        os.path.join(out_dir, f"{base}_depth0001.exr"),
    ]
    for p in candidates:
        if os.path.isfile(p) and os.path.getsize(p) < 50 * 1024 * 1024:
            return p
    try:
        for f in os.listdir(out_dir):
            if f.startswith(base + "_depth") and f.endswith(".exr"):
                return os.path.join(out_dir, f)
    except Exception:
        pass
    return None


def read_depth(exr_path):
    """读取 EXR 深度文件，返回 float32 深度矩阵 (h, w)。"""
    try:
        import OpenEXR
        f = OpenEXR.File(exr_path)
        part = f.parts[0]
        ch_map = part.channels
        ch_name = next(iter(ch_map))
        pixels = ch_map[ch_name].pixels
        if len(pixels.shape) == 3:
            depth = pixels[:, :, 0].astype(np.float32)
        else:
            depth = pixels.astype(np.float32)
        return depth
    except Exception:
        depth = cv2.imread(exr_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            return None
        if len(depth.shape) == 3:
            depth = depth[:, :, 0]
        return depth


def depth_to_image(exr_path, output_png=None, colormap="grayscale"):
    """
    读取 EXR 深度文件，生成可视化 PNG。

    参数:
        exr_path: EXR 文件路径
        output_png: 输出 PNG 路径（为 None 时不保存）
        colormap: "grayscale"（黑近白远）/ "jet"（红近蓝远）

    返回:
        (canvas, depth_min, depth_max)
        canvas: RGB numpy 数组 (h, w, 3)，不包含色条
        depth_min, depth_max: 实际深度范围
        失败时返回 (None, None, None)
    """
    depth = read_depth(exr_path)
    if depth is None:
        return None, None, None

    valid = depth[(depth > 0) & (depth < 1e8)]
    if len(valid) == 0:
        return None, None, None

    # 检测无效深度数据（全零或全 NaN/Inf）
    if valid.min() > 1e8 or not np.isfinite(valid.min()):
        return None, None, None

    d_min, d_max = float(np.percentile(valid, 2)), float(np.percentile(valid, 98))
    if d_max <= d_min:
        d_max = d_min + 1

    norm = np.clip((depth - d_min) / (d_max - d_min), 0, 1)
    norm_8u = (norm * 255).astype(np.uint8)

    if colormap == "jet":
        viz = cv2.applyColorMap(norm_8u, cv2.COLORMAP_JET)
        viz = cv2.cvtColor(viz, cv2.COLOR_BGR2RGB)
    else:
        viz = np.stack([norm_8u, norm_8u, norm_8u], axis=2)

    if output_png:
        bar_w = 24
        bar_h = depth.shape[0]
        bar = np.zeros((bar_h, bar_w, 3), dtype=np.uint8)
        for i in range(bar_h):
            v = int(255 * (1.0 - i / bar_h))
            if colormap == "jet":
                px = cv2.applyColorMap(np.uint8([[v]]), cv2.COLORMAP_JET)[0, 0]
                bar[i, :] = [int(px[2]), int(px[1]), int(px[0])]
            else:
                bar[i, :] = [v, v, v]

        font = cv2.FONT_HERSHEY_SIMPLEX
        label_near, label_far = f"{d_min:.1f}m", f"{d_max:.1f}m"
        (fw, fh), _ = cv2.getTextSize(label_far, font, 0.4, 1)
        out_w = depth.shape[1] + bar_w + max(fw, 30) + 10
        canvas = np.zeros((depth.shape[0], out_w, 3), dtype=np.uint8)
        canvas[:, :depth.shape[1]] = viz
        canvas[:, depth.shape[1]:depth.shape[1] + bar_w] = bar
        cv2.putText(canvas, label_far, (depth.shape[1] + bar_w + 4, 12), font, 0.4, (255, 255, 255), 1)
        cv2.putText(canvas, label_near, (depth.shape[1] + bar_w + 4, depth.shape[0] - 6), font, 0.4, (255, 255, 255), 1)
        cv2.imwrite(output_png, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    return viz, d_min, d_max


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python depth_viz.py <input.exr> [output.png] [colormap]")
        sys.exit(1)
    out = sys.argv[2] if len(sys.argv) > 2 else None
    cmap = sys.argv[3] if len(sys.argv) > 3 else "grayscale"
    canvas, dmin, dmax = depth_to_image(sys.argv[1], out, cmap)
    if canvas is not None:
        print(f"Depth: {dmin:.1f} ~ {dmax:.1f}m, viz shape={canvas.shape}")
    else:
        print("Failed")
