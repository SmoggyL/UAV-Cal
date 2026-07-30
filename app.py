import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os, json, threading, time
from PIL import Image, ImageTk
import numpy as np

from read_exif import read_exif
from convert_exif import convert_exif
from render import render, render_depth
from backend.depth_viz import find_depth_file, depth_to_image

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
RECENT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recent.json")
def _get_output_dir():
    base = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.path.join(base, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            out = cfg.get("save_path", cfg.get("output_path", "output"))
            if os.path.isabs(out):
                return out
            return os.path.join(base, out)
        except:
            pass
    return os.path.join(base, "output")

OUTPUT_DIR = _get_output_dir()
MAX_RECENT = 5


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV 影像位姿计算工具")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}+0+0")
        self.state("zoomed")

        self.image_path = None
        self.model_path = None
        self.exif_data = None
        self.converted = False
        self._rendering = False

        self._build_ui()

    def _load_config(self):
        if os.path.isfile(CONFIG_PATH):
            with open(CONFIG_PATH) as f:
                return json.load(f)
        return {}

    def _load_recent(self):
        if os.path.isfile(RECENT_PATH):
            try:
                with open(RECENT_PATH) as f:
                    return json.load(f)
            except:
                pass
        return {"images": [], "models": []}

    def _save_recent(self, data):
        with open(RECENT_PATH, "w") as f:
            json.dump(data, f, indent=2)

    def _push_recent(self, key, path):
        data = self._load_recent()
        if path in data[key]:
            data[key].remove(path)
        data[key].insert(0, path)
        if len(data[key]) > MAX_RECENT:
            data[key] = data[key][:MAX_RECENT]
        self._save_recent(data)
        if key == "images":
            self._rebuild_img_menu()
        else:
            self._rebuild_model_menu()

    def _rebuild_img_menu(self):
        menu = self.btn_img.menu
        menu.delete(0, "end")
        menu.add_command(label="📂 浏览...", command=self._select_image)
        menu.add_separator()
        data = self._load_recent()
        paths = [p for p in data.get("images", []) if os.path.isfile(p)]
        if paths:
            for p in paths:
                name = os.path.basename(p)
                menu.add_command(label=name, command=lambda p=p: self._select_image_by_path(p))
        else:
            menu.add_command(label="(无最近文件)", state="disabled")

    def _rebuild_model_menu(self):
        menu = self.btn_model.menu
        menu.delete(0, "end")
        menu.add_command(label="📂 浏览...", command=self._select_model)
        menu.add_separator()
        data = self._load_recent()
        paths = [p for p in data.get("models", []) if os.path.isfile(p)]
        if paths:
            for p in paths:
                name = os.path.basename(p)
                menu.add_command(label=name, command=lambda p=p: self._select_model_by_path(p))
        else:
            menu.add_command(label="(无最近文件)", state="disabled")

    def _meta_path(self, base):
        return os.path.join(OUTPUT_DIR, base, "_meta.json")

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        btn_frame = ttk.Frame(self, padding=(8, 6))
        btn_frame.grid(row=0, column=0, sticky="ew")
        for i in range(6):
            btn_frame.columnconfigure(i, weight=1)

        self.btn_img = tk.Menubutton(btn_frame, text="  📷 选择图片 ▾  ", relief="raised", direction="below")
        self.btn_img.menu = tk.Menu(self.btn_img, tearoff=False)
        self.btn_img.configure(menu=self.btn_img.menu)
        self._rebuild_img_menu()
        self.btn_img.grid(row=0, column=0, padx=4, pady=2, sticky="ew")

        self.btn_model = tk.Menubutton(btn_frame, text="  🏛 选择模型 ▾  ", relief="raised",
                                       direction="below", state="disabled")
        self.btn_model.menu = tk.Menu(self.btn_model, tearoff=False)
        self.btn_model.configure(menu=self.btn_model.menu)
        self._rebuild_model_menu()
        self.btn_model.grid(row=0, column=1, padx=4, pady=2, sticky="ew")
        self.btn_model.grid(row=0, column=1, padx=4, pady=2, sticky="ew")

        self.btn_convert = ttk.Button(btn_frame, text="  🔄 转换  ", command=self._do_convert, state="disabled")
        self.btn_convert.grid(row=0, column=2, padx=4, pady=2, sticky="ew")

        self.btn_render = ttk.Button(btn_frame, text="  🎬 渲染  ", command=self._do_render, state="disabled")
        self.btn_render.grid(row=0, column=3, padx=4, pady=2, sticky="ew")

        self.btn_config = ttk.Button(btn_frame, text="  ⚙ 设置  ", command=self._show_config)
        self.btn_config.grid(row=0, column=4, padx=4, pady=2, sticky="ew")

        self.btn_clear = ttk.Button(btn_frame, text="  🧹 清除  ", command=self._clear)
        self.btn_clear.grid(row=0, column=5, padx=4, pady=2, sticky="ew")

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))
        self.rowconfigure(1, weight=1)

        left = ttk.Frame(main_pane, padding=6)
        right = ttk.Frame(main_pane, padding=6)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=3)
        left.rowconfigure(1, weight=0)
        left.rowconfigure(2, weight=0)
        right.columnconfigure(0, weight=1)

        # ====== 左侧：预览（三栏） ======
        preview_lf = ttk.LabelFrame(left, text="  预览  ", padding=4)
        preview_lf.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        preview_lf.columnconfigure(0, weight=1, uniform="preview")
        preview_lf.columnconfigure(1, weight=1, uniform="preview")
        preview_lf.columnconfigure(2, weight=0, uniform="preview")
        preview_lf.rowconfigure(0, weight=1)

        for col, (key, text, weight) in enumerate([
                ("_orig", "  原始图片  ", 1),
                ("_render", "  渲染结果  ", 1),
                ("_depth", "  深度图  ", 0)]):
            frm = ttk.LabelFrame(preview_lf, text=text, padding=3)
            frm.grid(row=0, column=col, sticky="nsew", padx=1)
            frm.columnconfigure(0, weight=1)
            frm.rowconfigure(0, weight=1)
            canvas = tk.Canvas(frm, bg="#f0f0f0", highlightthickness=0)
            canvas.grid(row=0, column=0, sticky="nsew")
            setattr(self, "canvas" + key, canvas)
            if weight == 0:
                frm.grid_remove()
                setattr(self, "_depth_frm", frm)

        # ====== 左侧：图片信息 ======
        info_lf = ttk.LabelFrame(left, text="  图片信息  ", padding=6)
        info_lf.grid(row=1, column=0, sticky="ew")
        info_lf.columnconfigure(1, weight=1)
        self.info = {}
        for i, (label, key) in enumerate([
            ("文件名:", "name"), ("尺寸:", "size"),
            ("EXIF:", "exif"), ("GPS:", "gps"),
            ("姿态:", "att"), ("时间:", "time")]):
            ttk.Label(info_lf, text=label, font=("", 9, "bold")).grid(row=i, column=0, sticky="w", padx=(0, 8))
            v = tk.StringVar(value="-")
            self.info[key] = v
            ttk.Label(info_lf, textvariable=v).grid(row=i, column=1, sticky="w")

        self.depth_var = tk.BooleanVar(value=False)

        # ====== 右侧：模型 + 转换 + 选项 ======
        model_lf = ttk.LabelFrame(right, text="  模型信息  ", padding=6)
        model_lf.grid(row=0, column=0, sticky="ew")
        model_lf.columnconfigure(1, weight=1)
        self.minfo = {}
        for i, (label, key) in enumerate([("文件:", "file"), ("格式:", "fmt"), ("大小:", "size")]):
            ttk.Label(model_lf, text=label, font=("", 9, "bold")).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            v = tk.StringVar(value="-")
            self.minfo[key] = v
            ttk.Label(model_lf, textvariable=v).grid(row=i, column=1, sticky="w")

        convert_lf = ttk.LabelFrame(right, text="  转换结果  ", padding=6)
        convert_lf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        convert_lf.columnconfigure(1, weight=1)
        self.cvinfo = {}
        for i, (label, key) in enumerate([
            ("状态:", "status"), ("CGCS2000:", "cgcs"),
            ("四元数:", "quat"), ("Intrinsic:", "intr"),
            ("深度范围:", "depth")]):
            ttk.Label(convert_lf, text=label, font=("", 9, "bold")).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            v = tk.StringVar(value="-")
            self.cvinfo[key] = v
            ttk.Label(convert_lf, textvariable=v, wraplength=250).grid(row=i, column=1, sticky="w")

        ttk.Checkbutton(right, text=" 生成深度图 (Depth)", variable=self.depth_var).grid(row=2, column=0, sticky="w", pady=(6, 0))

        main_pane.add(left, weight=3)
        main_pane.add(right, weight=2)

        sep = ttk.Separator(self, orient=tk.HORIZONTAL)
        sep.grid(row=2, column=0, sticky="ew", padx=8, pady=2)

        log_lf = ttk.LabelFrame(self, text="  日志  ", padding=4)
        log_lf.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 4))
        log_lf.columnconfigure(0, weight=1)
        log_lf.rowconfigure(0, weight=1)
        self.log = tk.Text(log_lf, height=7, font=("Consolas", 9), state="disabled", wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_lf, orient="vertical", command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)

        self.status = ttk.Label(self, text="就绪", relief=tk.SUNKEN, anchor="w", padding=(8, 3))
        self.status.grid(row=4, column=0, sticky="ew")

    def _log(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.update()

    def _show_on_canvas(self, canvas, path, margin=6):
        canvas.delete("all")
        if not path or not os.path.isfile(path):
            self._log(f"显示失败: 文件不存在 {path}")
            return
        try:
            canvas.update_idletasks()
            cw = max(canvas.winfo_width(), 50)
            ch = max(canvas.winfo_height(), 50)
            img = Image.open(path)
            scale = min((cw - margin * 2) / img.width, (ch - margin * 2) / img.height, 1)
            nw, nh = int(img.width * scale), int(img.height * scale)
            if nw < img.width:
                img = img.resize((nw, nh), Image.LANCZOS)
            tk_name = "_tk_" + str(hash(canvas))
            setattr(self, tk_name, ImageTk.PhotoImage(img))
            x = (cw - nw) // 2
            y = (ch - nh) // 2
            canvas.create_image(x, y, anchor="nw", image=getattr(self, tk_name))
        except Exception as e:
            self._log(f"显示失败: {e}")

    def _load_history(self, base):
        meta_path = self._meta_path(base)
        if not os.path.isfile(meta_path):
            return False
        with open(meta_path) as f:
            meta = json.load(f)
        self.cvinfo["status"].set("✅ 已转换（历史）")
        self.cvinfo["cgcs"].set(f"X={meta.get('x',0):.4f}  Y={meta.get('y',0):.4f}  Z={meta.get('z',0):.4f}")
        self.cvinfo["quat"].set(f"qw={meta.get('qw',0):.6f}  qx={meta.get('qx',0):.6f}  qy={meta.get('qy',0):.6f}  qz={meta.get('qz',0):.6f}")
        intr = meta.get("intrinsics", {})
        iw, ih = intr.get("width", 5472), intr.get("height", 3648)
        fx = intr.get("f_mm", 8.8) * iw / max(intr.get("sensor_width", 13.2), 1)
        fy = intr.get("f_mm", 8.8) * ih / max(intr.get("sensor_height", 8.8), 1)
        self.cvinfo["intr"].set(f"fx={fx:.1f}  fy={fy:.1f}  cx={iw/2:.1f}  cy={ih/2:.1f}")
        self.converted = True
        self.btn_render.configure(state="normal")

        out_dir = os.path.join(OUTPUT_DIR, base)
        # 查找渲染 JPEG
        for f in os.listdir(out_dir):
            if f.endswith(".jpg") and base in f and "depth" not in f:
                self._show_on_canvas(self.canvas_render, os.path.join(out_dir, f))
                break
        # 查找深度可视化 PNG
        depth_viz = os.path.join(out_dir, f"{base}_depth_viz.png")
        if os.path.isfile(depth_viz):
            self._show_on_canvas(self.canvas_depth, depth_viz)
        return True

    def _disable_ui(self):
        self._saved_states = {}
        for name in ["btn_img", "btn_model", "btn_convert", "btn_config", "btn_clear"]:
            btn = getattr(self, name)
            self._saved_states[name] = btn.cget("state")
            btn.configure(state="disabled")
        self._rendering = True

    def _enable_ui(self):
        for name, state in self._saved_states.items():
            getattr(self, name).configure(state=state)
        self._rendering = False

    def _select_image_by_path(self, path):
        if not os.path.isfile(path):
            messagebox.showwarning("提示", "文件不存在或已被移动")
            return
        self._clear_image_only()
        self.image_path = path
        self._push_recent("images", path)
        self._load_image(path)

    def _clear_image_only(self):
        self.image_path = None
        self.exif_data = None
        self.converted = False
        self.canvas_orig.delete("all")
        self.canvas_render.delete("all")
        self.canvas_depth.delete("all")
        try:
            self._depth_frm.grid_remove()
            self.canvas_orig.master.master.columnconfigure(2, weight=0)
        except:
            pass
        for v in self.info.values():
            v.set("-")
        for v in self.cvinfo.values():
            v.set("-")
        self.btn_convert.configure(state="disabled")
        self.btn_render.configure(state="disabled")
        self.status.configure(text="就绪")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _load_image(self, path):
        name = os.path.basename(path)
        base = os.path.splitext(name)[0]
        self.info["name"].set(name)
        try:
            self._show_on_canvas(self.canvas_orig, path)
            self.info["size"].set(f"{Image.open(path).width} x {Image.open(path).height}")
            exif = read_exif(path)
            if exif is None or exif["gps_lat"] is None:
                self.info["exif"].set("❌ 无GPS/IMU信息")
                self._log(f"无GPS: {name}")
                return
            self.exif_data = exif
            self.info["exif"].set("✅ 含GPS/IMU")
            self.info["gps"].set(f"lat={exif['gps_lat']:.6f}, lon={exif['gps_lon']:.6f}")
            self.info["att"].set(f"yaw={exif['yaw']:.1f}, pitch={exif['pitch']:.1f}, roll={exif['roll']:.1f}")
            self.info["time"].set(exif["create_time"])
            self.btn_convert.configure(state="normal")
            self.btn_model.configure(state="normal")
            if not self._load_history(base):
                self._log(f"新图片: {name}")
            else:
                self._log(f"已加载（含历史）: {name}")
        except Exception as e:
            self._log(f"读取失败: {e}")

    def _select_image(self):
        path = filedialog.askopenfilename(
            title="选择图片", filetypes=[("图像", "*.jpg *.jpeg *.png *.tif"), ("所有", "*.*")])
        if not path:
            return
        self._clear_image_only()
        self.image_path = path
        self._push_recent("images", path)
        self._load_image(path)

    def _select_model_by_path(self, path):
        if not os.path.isfile(path):
            messagebox.showwarning("提示", "文件不存在或已被移动")
            return
        self._do_select_model(path)

    def _select_model(self):
        exts = "*.obj *.ply *.fbx *.dae *.stl *.glb *.gltf *.blend *.abc *.usd"
        path = filedialog.askopenfilename(
            title="选择模型", filetypes=[("3D模型", exts), ("所有", "*.*")])
        if not path:
            return
        self._do_select_model(path)

    def _do_select_model(self, path):
        self.model_path = path
        self._push_recent("models", path)
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        self.minfo["file"].set(name)
        self.minfo["fmt"].set(ext.lstrip(".").upper())
        sz = os.path.getsize(path)
        self.minfo["size"].set(f"{sz/1024/1024:.1f} MB" if sz > 1024*1024 else f"{sz/1024:.1f} KB")
        self._log(f"模型已选: {name}")

    def _do_convert(self):
        if not self.exif_data:
            return
        t0 = time.time()
        cfg = self._load_config()
        base = os.path.splitext(os.path.basename(self.image_path))[0]
        out_dir = os.path.join(OUTPUT_DIR, base)
        intrinsics = {
            "f_mm": cfg.get("f_mm", 8.8),
            "sensor_width": cfg.get("sensor_width", 13.2),
            "sensor_height": cfg.get("sensor_height", 8.8),
            "width": cfg.get("width", 5472),
            "height": cfg.get("height", 3648),
        }
        try:
            from utils import wgs84_to_cgcs2000
            x, y, z = wgs84_to_cgcs2000(
                self.exif_data["gps_lon"], self.exif_data["gps_lat"], self.exif_data["gps_alt"])

            from scipy.spatial.transform import Rotation as R
            from utils import rotmat2qvec
            rot = R.from_euler("zxy",
                [self.exif_data["yaw"], 90.0 - self.exif_data["pitch"], self.exif_data["roll"]], degrees=True)
            qw, qx, qy, qz = rotmat2qvec(rot.as_matrix())

            convert_exif(self.exif_data, os.path.basename(self.image_path), out_dir, intrinsics=intrinsics)

            meta = {
                "image": os.path.basename(self.image_path),
                "time": self.exif_data["create_time"],
                "gps_lat": self.exif_data["gps_lat"],
                "gps_lon": self.exif_data["gps_lon"],
                "gps_alt": self.exif_data["gps_alt"],
                "yaw": self.exif_data["yaw"],
                "pitch": self.exif_data["pitch"],
                "roll": self.exif_data["roll"],
                "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                "x": x, "y": y, "z": z,
                "intrinsics": intrinsics,
            }
            with open(self._meta_path(base), "w") as f:
                json.dump(meta, f, indent=2)

            self.cvinfo["status"].set("✅ 已转换")
            self.cvinfo["cgcs"].set(f"X={x:.4f}  Y={y:.4f}  Z={z:.4f}")
            self.cvinfo["quat"].set(f"qw={qw:.6f}  qx={qx:.6f}  qy={qy:.6f}  qz={qz:.6f}")
            iw, ih = intrinsics["width"], intrinsics["height"]
            fx = intrinsics["f_mm"] * iw / intrinsics["sensor_width"]
            fy = intrinsics["f_mm"] * ih / intrinsics["sensor_height"]
            self.cvinfo["intr"].set(f"fx={fx:.1f}  fy={fy:.1f}  cx={iw/2:.1f}  cy={ih/2:.1f}")

            self.converted = True
            self.btn_render.configure(state="normal")
            elapsed = time.time() - t0
            self._log(f"转换完成 ({elapsed:.2f}s) → {out_dir}/")
            self.status.configure(text=f"已转换: {base}")
        except Exception as e:
            self._log(f"转换失败: {e}")
            messagebox.showerror("错误", str(e))

    def _do_render(self):
        cfg = self._load_config()
        blender = cfg.get("blender_path", "")
        if not blender or not os.path.isfile(blender):
            ret = messagebox.askyesno("提示", "Blender 路径未配置，是否设置？")
            if ret:
                self._show_config()
                cfg = self._load_config()
                blender = cfg.get("blender_path", "")
            if not blender or not os.path.isfile(blender):
                return

        if not self.model_path:
            messagebox.showwarning("提示", "请先「选择模型」设置三维模型路径")
            return

        base = os.path.splitext(os.path.basename(self.image_path))[0]
        out_dir = os.path.join(OUTPUT_DIR, base)
        pose_file = os.path.join(out_dir, "pose.txt")
        intrinsic_file = os.path.join(out_dir, "intrinsic.txt")

        for f in [pose_file, intrinsic_file]:
            if not os.path.isfile(f):
                messagebox.showwarning("提示", f"文件 {f} 不存在，请先转换")
                return

        meta_path = self._meta_path(base)
        if os.path.isfile(meta_path) and self.exif_data:
            with open(meta_path) as f:
                meta = json.load(f)
            changed = []
            if abs(meta.get("gps_lat", 0) - self.exif_data["gps_lat"]) > 1e-9:
                changed.append("GPS纬度")
            if abs(meta.get("gps_lon", 0) - self.exif_data["gps_lon"]) > 1e-9:
                changed.append("GPS经度")
            if abs(meta.get("yaw", 0) - self.exif_data["yaw"]) > 1e-9:
                changed.append("偏航角")
            if abs(meta.get("pitch", 0) - self.exif_data["pitch"]) > 1e-9:
                changed.append("俯仰角")
            if meta.get("image") != os.path.basename(self.image_path):
                changed.append("文件名")
            if changed:
                ret = messagebox.askyesno("数据已更新",
                    f"以下参数已变更: {', '.join(changed)}\n是否使用新数据重新渲染？")
                if not ret:
                    return

        if self.depth_var.get():
            pf = self.canvas_orig.master.master
            pf.columnconfigure(2, weight=1, uniform="preview")
            self._depth_frm.grid()
        else:
            self._depth_frm.grid_remove()
            pf = self.canvas_orig.master.master
            pf.columnconfigure(2, weight=0, uniform="preview")

        self._disable_ui()
        self.btn_render.configure(state="disabled", text="⏳ 渲染中...")
        self.status.configure(text="渲染中...")

        def find_render_jpg(d, base):
            for f in os.listdir(d):
                if f.startswith(base) and f.endswith(".jpg") and "depth" not in f:
                    return os.path.join(d, f)
            for f in os.listdir(d):
                if f.endswith(".jpg"):
                    return os.path.join(d, f)
            return ""

        def worker():
            t0 = time.time()
            try:
                rc = render(pose_file, intrinsic_file,
                            blender_path=blender, model_file=self.model_path or "",
                            origin=(cfg.get("origin_x", 0), cfg.get("origin_y", 0), cfg.get("origin_z", 0)),
                            output_dir=out_dir, output_name=base,
                            f_mm=cfg.get("f_mm", 8.8),
                            exposure=cfg.get("exposure", 5),
                            sensor_width=cfg.get("sensor_width", 13.2),
                            sensor_height=cfg.get("sensor_height", 8.8),
                            engine=cfg.get("render_engine", "EEVEE"))
                if rc == 0:
                    elapsed_jpg = time.time() - t0
                    actual_jpg = find_render_jpg(out_dir, base)
                    self.after(0, lambda p=actual_jpg: self._log(f"JPEG渲染完成 ({elapsed_jpg:.1f}s): {p}"))
                    self.after(0, lambda: self.status.configure(text="渲染完成"))
                    if actual_jpg:
                        self.after(100, lambda p=actual_jpg: self._show_on_canvas(self.canvas_render, p))
                    else:
                        self.after(0, lambda: self._log("警告: 未找到渲染输出的JPEG文件"))
                    if self.depth_var.get():
                        self.after(0, lambda: self._log("深度渲染中..."))
                        try:
                            rc2 = render_depth(
                                pose_file, intrinsic_file,
                                blender_path=blender, model_file=self.model_path or "",
                                origin=(cfg.get("origin_x", 0), cfg.get("origin_y", 0), cfg.get("origin_z", 0)),
                                output_dir=out_dir, output_name=base,
                                f_mm=cfg.get("f_mm", 8.8),
                                engine=cfg.get("render_engine", "EEVEE"))
                            real_depth = find_depth_file(out_dir, base)
                            self.after(0, lambda d=real_depth: self._log(f"查找深度文件: {d}"))
                            if rc2 == 0:
                                elapsed_depth = time.time() - t0 - elapsed_jpg
                            if rc2 == 0 and real_depth:
                                depth_png = os.path.join(out_dir, f"{base}_depth_viz.png")
                                viz, dmin, dmax = depth_to_image(real_depth, depth_png, colormap="grayscale")
                                if dmin is not None:
                                    self.after(0, lambda mn=dmin, mx=dmax: self.cvinfo["depth"].set(f"{mn:.1f} ~ {mx:.1f} m"))
                                    self.after(200, lambda d=depth_png: self._show_on_canvas(self.canvas_depth, d))
                                else:
                                    self.after(0, lambda: self._log("深度数据无效（EEVEE 引擎不支持深度输出，请在设置中切换 Cycles）"))
                            else:
                                self.after(0, lambda r=rc2, d=out_dir: self._log(f"深度渲染 rc={r}, 文件查找失败, out_dir={d}"))
                                self.after(0, lambda: self._log(str(os.listdir(out_dir) if os.path.isdir(out_dir) else "目录不存在")))
                        except Exception as e3:
                            self.after(0, lambda e3=e3: self._log(f"深度渲染出错: {e3}"))
                else:
                    self.after(0, lambda r=rc: self._log(f"渲染失败, 返回码 {r}"))
                    self.after(0, lambda r=rc: messagebox.showerror("错误", f"Blender 返回码 {r}"))
            except Exception as e4:
                self.after(0, lambda e4=e4: self._log(f"渲染出错: {e4}"))
                self.after(0, lambda e4=e4: messagebox.showerror("错误", str(e4)))
            finally:
                self.after(0, lambda: [self._enable_ui(), self.btn_render.configure(state="normal", text="  🎬 渲染  ")])

        threading.Thread(target=worker, daemon=True).start()

    def _show_config(self):
        cfg = self._load_config()
        win = tk.Toplevel(self)
        win.title("设置")
        win.geometry("560x480+400+200")
        win.transient(self)
        win.grab_set()
        frm = ttk.Frame(win, padding=16)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="Blender 路径:", font=("", 9, "bold")).grid(row=0, column=0, sticky="w", pady=4)
        bp = tk.StringVar(value=cfg.get("blender_path", ""))
        pf = ttk.Frame(frm)
        pf.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        pf.columnconfigure(0, weight=1)
        ttk.Entry(pf, textvariable=bp).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(pf, text="浏览", command=lambda: bp.set(
            filedialog.askopenfilename(title="选择 blender.exe", filetypes=[("可执行文件", "*.exe"), ("所有", "*.*")])
            or bp.get())).grid(row=0, column=1)

        ttk.Label(frm, text="保存路径:", font=("", 9, "bold")).grid(row=2, column=0, sticky="w", pady=4)
        sf = ttk.Frame(frm)
        sf.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        sf.columnconfigure(0, weight=1)
        sv = tk.StringVar(value=str(cfg.get("save_path", "output")))
        ttk.Entry(sf, textvariable=sv).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(sf, text="浏览", command=lambda: sv.set(
            filedialog.askdirectory(title="选择保存根目录") or sv.get())).grid(row=0, column=1)

        ttk.Label(frm, text="模型原点 (CGCS2000 偏移):", font=("", 9, "bold")).grid(row=4, column=0, sticky="w", pady=4)
        of = ttk.Frame(frm)
        of.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        ox = tk.StringVar(value=str(cfg.get("origin_x", 0)))
        oy = tk.StringVar(value=str(cfg.get("origin_y", 0)))
        oz = tk.StringVar(value=str(cfg.get("origin_z", 0)))
        ttk.Label(of, text="X:").pack(side="left")
        ttk.Entry(of, textvariable=ox, width=18).pack(side="left", padx=(0, 6))
        ttk.Label(of, text="Y:").pack(side="left")
        ttk.Entry(of, textvariable=oy, width=18).pack(side="left", padx=(0, 6))
        ttk.Label(of, text="Z:").pack(side="left")
        ttk.Entry(of, textvariable=oz, width=10).pack(side="left")

        cam_lf = ttk.LabelFrame(frm, text="  相机参数  ", padding=10)
        cam_lf.grid(row=6, column=0, sticky="ew", pady=8)
        cam_lf.columnconfigure(1, weight=1)

        fields = [("焦距 f_mm:", "f_mm", "8.8"), ("传感器宽 (mm):", "sensor_width", "13.2"),
                  ("传感器高 (mm):", "sensor_height", "8.8"), ("输出宽度 (px):", "width", "5472"),
                  ("输出高度 (px):", "height", "3648"), ("曝光补偿:", "exposure", "5"),
                  ("渲染引擎:", "render_engine", "EEVEE")]
        cvars = {}
        for i, (label, key, default) in enumerate(fields):
            ttk.Label(cam_lf, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
            v = tk.StringVar(value=str(cfg.get(key, default)))
            if key == "render_engine":
                cb = ttk.Combobox(cam_lf, textvariable=v, values=["EEVEE", "Cycles"], state="readonly", width=10)
                cb.grid(row=i, column=1, sticky="w")
            else:
                ttk.Entry(cam_lf, textvariable=v).grid(row=i, column=1, sticky="ew")
            cvars[key] = v

        def save():
            cfg["blender_path"] = bp.get()
            cfg["save_path"] = sv.get()
            cfg["origin_x"] = float(ox.get())
            cfg["origin_y"] = float(oy.get())
            cfg["origin_z"] = float(oz.get())
            str_keys = {"render_engine"}
            for k, v in cvars.items():
                cfg[k] = v.get() if k in str_keys else float(v.get())
            with open(CONFIG_PATH, "w") as f:
                json.dump(cfg, f, indent=4)
            win.destroy()
        ttk.Button(frm, text="保存", command=save).grid(row=7, column=0, pady=8)

    def _clear(self):
        self.image_path = None
        self.model_path = None
        self.exif_data = None
        self.converted = False
        self.canvas_orig.delete("all")
        self.canvas_render.delete("all")
        self.canvas_depth.delete("all")
        try:
            self._depth_frm.grid_remove()
            self.canvas_orig.master.master.columnconfigure(2, weight=0)
        except:
            pass
        for v in self.info.values():
            v.set("-")
        for v in self.minfo.values():
            v.set("-")
        for v in self.cvinfo.values():
            v.set("-")
        self.btn_convert.configure(state="disabled")
        self.btn_render.configure(state="disabled")
        self.btn_model.configure(state="disabled")
        self.status.configure(text="就绪")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    app = App()
    app.mainloop()
