import bpy
import numpy as np
import mathutils
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.blender_utils import parse_pose_list, parse_render_image_list, qvec2rotmat,add_camera

# ==================== 参数解析 ====================
# 通过 Blender 命令行 -P 脚本 -- key1 val1 key2 val2 ... 传入
#
# 必填:
#   --pose_file        # pose.txt 路径（格式: name qw qx qy qz x y z）
#   --intrinsic_file   # intrinsic.txt 路径（格式: name PINHOLE w h fx fy cx cy）
#   --output_dir       # 输出目录
#   --output_name      # 输出文件名（不含扩展名，脚本内拼接）
#
# 可选（来自 config.json，通过 render.py 透传）:
#   --origin_x         # 模型原点偏移 X (default: 966278.144673426)
#   --origin_y         # 模型原点偏移 Y (default: 3565472.9717542585)
#   --origin_z         # 模型原点偏移 Z (default: 0.0)
#   --f_mm             # 镜头焦距 mm (default: 8.8)
#   --sensor_width     # 传感器宽度 mm (default: 13.2)
#   --sensor_height    # 传感器高度 mm (default: 8.8)
#   --exposure         # 曝光补偿 (default: 5)
#   --engine           # 渲染引擎 EEVEE / CYCLES (default: EEVEE)
#   --model            # 模型文件路径（非 .blend 格式）
#   --depth_output     # 深度图输出路径（勾选深度时传入）


argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
args = {}
for i in range(0, len(argv), 2):
    args[argv[i].lstrip("-")] = argv[i + 1]

pose_file = args.get("pose_file", "")
intrinsic_file = args.get("intrinsic_file", "")
output_dir = args.get("output_dir", "")
output_name = args.get("output_name", "")
output_file = os.path.join(output_dir, output_name) if output_dir and output_name else args.get("output", "")

if not pose_file or not intrinsic_file or not output_file:
    print("ERROR: --pose_file, --intrinsic_file and --output required")
    sys.exit(1)

# ==================== 从参数中读取配置 ====================
origin_coord = [
    float(args.get("origin_x", "966278.144673426")),
    float(args.get("origin_y", "3565472.9717542585")),
    float(args.get("origin_z", "0.0")),
]
f_mm = float(args.get("f_mm", "8.8"))
sensor_width = float(args.get("sensor_width", "13.2"))
sensor_height = float(args.get("sensor_height", "8.8"))
exposure_val = float(args.get("exposure", "5"))
engine = args.get("engine", "EEVEE")
model_file = args.get("model", "")

# ==================== 数据读取 ====================
poses = parse_pose_list(pose_file, origin_coord)
intrinsics = parse_render_image_list(intrinsic_file)

# ==================== 渲染逻辑 ====================
# 可用变量:
#   poses            # dict: {name: 4x4 pose matrix}
#   intrinsics       # dict: {name: [w, h, fx, fy, cx, cy]}
#   f_mm             # 焦距 (mm)
#   sensor_width     # 传感器宽度 (mm)
#   sensor_height    # 传感器高度 (mm)
#   exposure_val     # 曝光补偿
#   model_file       # 模型路径
#   output           # 输出路径

# xml_path = str(sys.argv[-4])
# get origin
# file_object = open(xml_path, encoding='utf-8')
# all_the_xmlStr = file_object.read()
# dictdata = dict(xmltodict.parse(all_the_xmlStr))
# origin = dictdata['ModelMetadata']['SRSOrigin']
# x, y, z = origin.split(',')[0], origin.split(',')[1], origin.split(',')[2]
# origin_coord = [float(x), float(y), float(z)]

# GET pose
poses = parse_pose_list(pose_file, origin_coord)
intrinsics = parse_render_image_list(intrinsic_file)

bpy.context.scene.render.engine = 'BLENDER_' + engine.upper()
bpy.context.scene.render.image_settings.file_format = 'JPEG'
# 调整曝光设置
bpy.context.scene.view_settings.exposure = 5  # 增加曝光值

names = list(poses.keys())
for name in names:
    ################ load pose
    pose_frame = poses[name]
    intrinsic = intrinsics[name]

    R = pose_frame[:3, :3]
    t = list(pose_frame[:3, 3])

    rot_mat = mathutils.Matrix(list(R))
    rot_eulr = rot_mat.to_euler()
    #################initial camera

    w = int(intrinsic[0])
    h = int(intrinsic[1])
    f_x = np.float32(intrinsic[2])
    f_y = np.float32(intrinsic[3])
    cx = np.float32(intrinsic[4])
    cy = np.float32(intrinsic[5])

    camera_obj = add_camera(xyz=t, rot_vec_degree=rot_eulr, f=f_mm, sensor_fit='HORIZONTAL', sensor_width=sensor_width,
                            sensor_height=sensor_height, clip_end=10000)
    # w/intrin_factor  h/intrin_factor
    bpy.context.scene.camera = camera_obj
    bpy.context.scene.render.resolution_x = w
    bpy.context.scene.render.resolution_y = h
    bpy.context.scene.render.filepath = output_file
    bpy.ops.render.render(write_still=True)
