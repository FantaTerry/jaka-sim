# 节卡 S5 双臂固定工位仿真

在 MuJoCo 中对比邻箱占位和移开邻箱两种情况。仅运行离线仿真，使用位置伺服和标称质量前馈。未接入 EDG、真实力反馈或导纳控制。仿真参数不能直接用于实体机器人。

## 三相机图样

先看 [四组工位拼图](samples/onboard/comparison.png) 或 [近景和收臂姿态](samples/onboard/detail.png)。下表是同一组仿真状态的三路 1280 × 720 渲染图，可用于多图输入测试，无需安装仿真环境。实机定位和标定仍需现场数据。

| 场景 | 顶部 | 左腕 | 右腕 |
|---|---|---|---|
| 货架 A · 上层 | [顶部](samples/onboard/upper_top_camera.png) | [左腕](samples/onboard/upper_left_wrist_camera.png) | [右腕](samples/onboard/upper_right_wrist_camera.png) |
| 货架 A · 纸箱 | [顶部](samples/onboard/cartons_top_camera.png) | [左腕](samples/onboard/cartons_left_wrist_camera.png) | [右腕](samples/onboard/cartons_right_wrist_camera.png) |
| 货架 A · 贴标层 | [顶部](samples/onboard/tags_top_camera.png) | [左腕](samples/onboard/tags_left_wrist_camera.png) | [右腕](samples/onboard/tags_right_wrist_camera.png) |
| 白台 B | [顶部](samples/onboard/table_top_camera.png) | [左腕](samples/onboard/table_left_wrist_camera.png) | [右腕](samples/onboard/table_right_wrist_camera.png) |
| 近景 · 敞口箱 | [顶部](samples/onboard/rim_top_camera.png) | [左腕](samples/onboard/rim_left_wrist_camera.png) | [右腕](samples/onboard/rim_right_wrist_camera.png) |
| 近景 · 周转箱 | [顶部](samples/onboard/tote_top_camera.png) | [左腕](samples/onboard/tote_left_wrist_camera.png) | [右腕](samples/onboard/tote_right_wrist_camera.png) |
| 对照 · 原始收臂 | [顶部](samples/onboard/home_top_camera.png) | [左腕](samples/onboard/home_left_wrist_camera.png) | [右腕](samples/onboard/home_right_wrist_camera.png) |

## 组装

1. 从组内取得 `JAKA_S5_Lab_assets.zip`，解压到仓库根目录。补件保留模型、网格、工位配置、带设备或场景参数的重建脚本及原预览，均不提交到仓库。
2. 确认根目录下同时有 `jaka_s5_lab/scene.xml`、`jaka_s5_sim/meshes/` 和 `research/lab_remap/study.py`。
3. 用本地 Python 环境运行。复验版本为 Python 3.10.10、MuJoCo 3.4.0、NumPy 2.2.6、SciPy 1.15.3、typing_extensions 4.15.0。原 `jaka_s5_sim/requirements.txt` 仅列基础依赖，搬箱对照还需 SciPy。

补件 SHA-256 为 `d1714fef42a21c187e820af9cdc251fca5151032a912612e6d099458b1ec61c3`。

## 邻箱对照

在仓库根目录运行以下指令，无需显示器。

```powershell
python -B -m jaka_s5_lab --check
python -B -c "from research.lab_remap import study as s; m=s.lab.load_model(); print(s.blocked(m)); print(s.run(m,'sealed',stock='cleared'))"
```

- 邻箱占位时，接近阶段约 1.02 秒出现 `right_finger_left_collision_2/open_front` 接触。
- 移开邻箱后，`transfer_ok` 为真，意外接触为空，终点平面误差约 1.074 mm。数值允许因环境略有差异。

交互查看可运行 `python -B -m jaka_s5_lab`。可选的三相机样例脚本 `python -B -m jaka_s5_lab.camera_samples` 需要 Pillow、带 aruco 的 OpenCV 和可用的图形环境。完整的离线相册和模拟位姿另见组内 JAKA_S5_Onboard_Views.zip。
