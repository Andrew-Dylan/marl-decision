# 05. 数据集、数据来源及预处理方式

## 5.1 原始数据来源

本项目全部道路几何、车道权限与信号灯配时来源于仓库 `Track_1/`（只读参考目录，不直接修改）：

| 文件 | 大小 / 规模 | 来源与内容说明 |
|---|---|---|
| [Track_1/map.xml](../../Track_1/map.xml) | 40 MB（604,666 行） | OpenStreetMap Overpass API 导出的法国贝尔福（Belfort）原始 OSM 地图（`lat: 47.6098–47.6567`, `lon: 6.8314–6.8780`），保留完整法语街道名称标签（已于 `.gitignore` 中忽略以避免大文件污染 Git） |
| [Track_1/map.net.xml](../../Track_1/map.net.xml) | 29 MB（18,115 条边） | 经 SUMO 1.16.0 编译的全城路网（约 `6.28 km × 7.39 km`），投影参数为 UTM Zone 32 / WGS84，固定偏移 `netOffset="-336852.11,-5273565.19"`，`offset.disable-normalization="true"` |
| [Track_1/map.rou.xml](../../Track_1/map.rou.xml) | 10 KB | Unity VR 联调既有车辆定义参考（含 `Playerbike` / `player_bike`、`av_car` 及背景交通流） |
| [Track_1/map.sumocfg](../../Track_1/map.sumocfg) | 397 B | `Track_1` 默认 SUMO 入口配置 |

---

## 5.2 路网预处理与可复现裁剪流水线

由 [scripts/crop_utbm_map.py](../../scripts/crop_utbm_map.py) 驱动 `netconvert` 完成全部子路网构建，核心预处理规则如下：

1. **坐标系与 Unity 绝对对齐（Hard Lock）**：
   - 直接以 `Track_1/map.net.xml` 为输入（而非从 `map.xml` 重编译），并强制 `--offset.disable-normalization true`，保证裁剪后的 `netOffset = [-336852.11, -5273565.19]`、节点 `(x, y)` 与所有原始边 ID **误差 $<1\text{ cm}$**，确保离线模型可无偏接入全城路网与 Unity `MoveToXY`。
2. **道路语义与连通性清洗**：
   - `--keep-edges.by-vclass passenger,bicycle,bus`：保留全部机动车道、专用自行车道、公交+自行车混行道及共享过街路径，剔除纯教学楼步行楼梯、纯人行道与铁路；
   - `--remove-edges.input-file`：剔除停车场内部通道（`highway.service`）、纯小径（`highway.path`）及边界无关残余支路（但在四路口完整版中白名单保留宿舍旁 `Rue Suzanne Noël` 的 11 条边）；
   - `--keep-edges.components 1`：仅保留最大弱连通分量，清除切框产生的孤立断头路。
3. **交叉口内部等待袋假碰撞修复（[configs/utbm_2int_con_fix.con.xml](../../configs/utbm_2int_con_fix.con.xml)）**：
   - 对 5 个狭窄 OSM 交叉口（`401529235`、`401529236`、`322634672`、`9873830132`、`9873830134`）的 8 条左转连接显式设置 `contPos="0"`，禁用与对向直行车道重叠的内部等待袋（`cont="1"`），使左转车辆/骑行者在停止线后方安全礼让。
4. **信号灯处理**：默认保留真实配时（`discard_tls: false`），支持 `--discard-tls` 一键导出无信号消融版。

### 生成路网版本对比

| 路网文件 | 配置文件 | 边数（机动 / 仅自行车） | 节点 / 信号灯 | 范围尺寸 | 用途定位 |
|---|---|---|---|---|---|
| `maps/utbm/utbm_2int.net.xml` | [configs/map_crop_2int.yaml](../../configs/map_crop_2int.yaml) | **86**（59 / 27） | 55 / **10** | ~400m × 400m | **主训练场（Phase 1/2）**：西侧 2 路口（SW 主干道口 + NW 混行口） |
| `maps/utbm/utbm_trimmed.net.xml` | [configs/map_crop_trimmed.yaml](../../configs/map_crop_trimmed.yaml) | **222**（145 / 77） | 126 / **19** | ~925m × 538m | **泛化与 VR 场**：4 路口闭环、东侧未见斜交汇口零样本测试、Unity VR |
| `maps/utbm/utbm.net.xml` | [configs/map_crop.yaml](../../configs/map_crop.yaml) | **297**（204 / 93） | 160 / **19** | ~937m × 1024m | 初版四路口参考备份 |

---

## 5.3 动态场景交通流生成与防溢流预处理（`RouteGenerator`）

由于仿真研究需要多随机种子与跨密度采样，训练/评估所用的交通流与路线在每局 `reset()` 时由 [src/marl_decision/envs/route_generator.py](../../src/marl_decision/envs/route_generator.py) 基于 `sumolib` 路网动态生成：

1. **车辆与骑行者异质性建模**：
   - `av_car` / `car`：均显式采用 `carFollowModel="IDM"`（`av_car`：`accel="2.5"`, `decel="4.5"`, `minGap="2.5"`, `maxSpeed="13.89"`）；
   - 骑行者（均为 `vClass="bicycle"`）：支持 `normal`（`bike`, maxSpeed `6.0 m/s`, 橙色）、`conservative`（`bike_conservative`, `4.8 m/s`, 绿色）与 `aggressive`（`bike_aggressive`, `7.5 m/s`, 红色），`mixed` 模式下按比例混合抽取。
2. **连接段防溢流错峰发车**：
   - 自动识别跨路口单车道瓶颈段（如连接 SW 与 NW 路口的 `57.8 m` 路段 `711422949#2` / `-711422949#2`）；
   - 将车辆在统一 `depart_window_s=28 s`（三档一致；总量 `12/24/36`）内分散投放到 6 个外部进口臂，强制单车道最小车头时距 `2.5 s`、瓶颈路段最小车头时距 `5.0 s`，并限制过瓶颈路线比例，确保 36 车 Hard 场景下瓶颈排队峰值不超过 4 辆（远低于 7 车物理上限）。
3. **短中央分隔带与无信号极短边死锁防护**：
   - `_detect_micro_median_pairs()` 仅针对纯机动车多向交叉口短边（`<5 m`，如 `29278782 / -29278782`）实施单局单向互斥，完整保留 SW/NW 双向主干交通流；
   - 同时由 `_detect_unsignalized_micro_mixed_stubs()` + `_uses_unsignalized_micro_bike_stub_turn()` **仅精准剔除**跨越无信号 `<1.0 m` 极短边做机非互转的骑行者路由（保留 56/80 条骑行路由与全部 30 条机动车双向路由），彻底消除 `322634672 ↔ 9873830132/9873830134` 的三车永久环锁，且避免误伤 SW 信号干道。
4. **进出加速缓冲截断**：
   - 自动裁剪超长边缘进口道起点（`max_approach_runway_m = 110 m`，骑行者 `65 m`）与出口终点（`90 m` / `60 m`），保证所有交通参与者能在有效回合窗内完成穿越并产生高密度交互。
