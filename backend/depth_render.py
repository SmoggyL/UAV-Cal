import bpy
import numpy as np
import mathutils
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.blender_utils import parse_pose_list, parse_render_image_list,add_camera


def prepare_scene(resolution=[760, 760], device='GPU'):
    """
    设置渲染场景的分辨率和设备。
    参数:
        resolution (list): 渲染分辨率。
        device (str): 使用的设备（默认GPU）。
    """
    bpy.data.scenes["Scene"].render.resolution_x = resolution[0]
    bpy.data.scenes["Scene"].render.resolution_y = resolution[1]
    # 注释掉的行可以用于选择GPU设备
    # bpy.data.scenes["Scene"].cycles.device = device
    try:
        # 尝试删除默认光源
        delete_object('Light')
    except:
        pass

def delete_object(label):
    """
    删除场景中的指定对象。
    参数:
        label (str): 要删除的对象名称。
    """
    bpy.data.objects.remove(bpy.context.scene.objects[label], do_unlink=True)


def prepare_world(image_save_path):
    """
    配置渲染世界设置和输出节点，输出单通道 BW EXR 深度图。
    EEVEE / CYCLES 均适用。
    参数:
        image_save_path (str): 图像保存路径。
    """
    bpy.context.scene.use_nodes = True
    tree = bpy.context.scene.node_tree
    links = tree.links

    bpy.context.scene.render.image_settings.color_mode = 'BW'
    bpy.context.scene.render.image_settings.file_format = "OPEN_EXR"
    bpy.context.scene.view_layers["ViewLayer"].use_pass_z = True

    for n in tree.nodes:
        tree.nodes.remove(n)

    render_layers = tree.nodes.new('CompositorNodeRLayers')

    depth_source = render_layers.outputs['Depth']

    depth_file_output = tree.nodes.new(type="CompositorNodeOutputFile")
    depth_file_output.label = 'Depth Output'
    depth_file_output.base_path = ''
    links.new(depth_source, depth_file_output.inputs[0])

    scene = bpy.context.scene
    scene.render.filepath = image_save_path
    depth_file_output.file_slots[0].path = image_save_path
    bpy.ops.render.render(write_still=True)


argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
args = {}
for i in range(0, len(argv), 2):
    args[argv[i].lstrip("-")] = argv[i + 1]

pose_file = args.get("pose_file", "")
intrinsic_file = args.get("intrinsic_file", "")
origin_x = float(args.get("origin_x", "0"))
origin_y = float(args.get("origin_y", "0"))
origin_z = float(args.get("origin_z", "0"))
output_dir = args.get("output_dir", "")
output_name = args.get("output_name", "")
output = os.path.join(output_dir, output_name + "_depth") if output_dir and output_name else args.get("output", "")
f_mm = float(args.get("f_mm", "8.8"))
model_file = args.get("model", "")
engine = args.get("engine", "EEVEE")

if not output:
    print("ERROR: --output required"); sys.exit(1)
if not os.path.isfile(pose_file) or not os.path.isfile(intrinsic_file):
    print("ERROR: pose_file or intrinsic_file not found"); sys.exit(1)

origin_coord = [origin_x, origin_y, origin_z]

# ==================== 数据读取 ====================
poses = parse_pose_list(pose_file, origin_coord)
intrinsics = parse_render_image_list(intrinsic_file)

names = list(intrinsics.keys())
for name in names:
    pose_frame = poses[name]
    intrinsic = intrinsics[name]

    R = pose_frame[:3, :3]
    t = list(pose_frame[:3, 3])

    rot_mat = mathutils.Matrix(list(R))
    rot_eulr = rot_mat.to_euler()

    # 图像宽高和焦距
    # [4056.0, 3040.0, 2835.693115234375, 2834.475341796875, 2029.7470098174817, 1521.552014986417]
    w = int(intrinsic[0])
    h = int(intrinsic[1])
    f_x = np.float32(intrinsic[2])
    f_y = np.float32(intrinsic[3])
    cx = np.float32(intrinsic[4])
    cy = np.float32(intrinsic[5])

    intrin_factor_fx = f_x / f_mm
    # intrin_factor_fx=81.01980329241071
    intrin_factor_fy = f_y / f_mm
    # intrin_factor_fy=80.985009765625
    # 创建相机并设置参数
    camera_obj = add_camera(xyz=t, rot_vec_degree=rot_eulr, f=f_mm, sensor_fit='HORIZONTAL',
                            sensor_width=w / intrin_factor_fx, sensor_height=h / intrin_factor_fy, clip_end=10000)

    # 设置渲染参数并准备渲染世界
    prepare_scene(resolution=[w, h], device='GPU')
    bpy.context.scene.render.engine = 'BLENDER_'+engine  # 渲染引擎
    bpy.context.scene.camera = camera_obj  # 设置相机场景
    prepare_world(output)
