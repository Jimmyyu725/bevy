# Farlamp Engine · 远灯引擎

这是基于 Bevy 的独立整合分支。用同一条椭圆轨道驱动相机和行星地形：从远处飞近、经过近地点、再飞回远处。轨道和地形算法可以单独使用，只有接入层依赖 Bevy。

**这里公开的是引擎，不是《远灯》游戏。** 示例使用合成地形和测试轨道，无需游戏数据、私有仓库或额外子模块。本分支由社区成员独立维护，不是 Bevy 官方发行版。

## 直接运行

使用 Rust 1.101.0 或以上版本。安装 [Bevy 平台依赖](https://bevy.org/learn/quick-start/getting-started/setup/)，首次构建需要下载 Cargo 依赖。

```sh
git clone --branch farlamp --single-branch https://github.com/Jimmyyu725/bevy.git bevy-farlamp
cd bevy-farlamp/farlamp
cargo run --locked -p farlamp-bevy --example flyby
```

[飞掠示例](crates/bevy/examples/flyby.rs) 不开窗口。它输出五个采样点的距心距离（以半径 R 计）、可见网格数、最高细分级别和缓存量。距离按 16R → 4R → 1.1R → 4R → 16R 变化；接近地表时细分级别提高，远离时降低。异步构建过程中，缓存数量可能不同。

## 代码布局

仓库根目录是 Bevy，当前目录是单独的 Cargo 工作区。两个工作区共用同一个 Git 提交，路径依赖直接指向仓库里的 Bevy 源码。这里的锁文件仅锁定引擎工作区；在仓库根目录运行普通的 Bevy 构建不会自动启用 Farlamp。

| 包 | 主要接口 | 职责 |
|---|---|---|
| [farlamp-orbit](crates/orbit/src/lib.rs) | `Conic`、`lambert` | 二体轨道传播、转移与相遇计算 |
| [farlamp-camera](crates/camera/src/lib.rs) | `Camera`、`View`、`Lens` | 双精度位置、相机相对坐标、投影与拾取 |
| [farlamp-planet](crates/planet/src/lib.rs) | `Relief`、`tree::Tree` | 六面球形四叉树、按需生成、地形网格和阴影调度 |
| [farlamp-gpu](crates/gpu/src/lib.rs) | `Headless`、`Clock` | wgpu 离屏设备、像素读回和分阶段计时 |
| [farlamp-bevy](crates/bevy/src/lib.rs) | `PlanetLodPlugin`、`PlanetView`、`PlanetTile` | 将轨道视点和地形网格接入 Bevy ECS 和资产系统 |

## 接入游戏

1. 应用使用这个分支的 Bevy。若用路径依赖，将 Bevy 指向仓库根目录，将 `farlamp-bevy` 指向同一检出的 `farlamp/crates/bevy`。不要把其他来源的 Bevy 组件混入同一 App。
2. 在 Bevy 的任务池、资产与网格插件之后添加 `PlanetLodPlugin`。由宿主提供 `Globe`、实现 `Relief` 的地表采样器和线程池。见[最小配置](crates/bevy/examples/support/mod.rs)。
3. 在 `PlanetStreaming` 之前更新 `PlanetView`。位置使用米，时间使用秒。通过 `PlanetView::from_view` 传入引擎视图、浮动原点和预测位移；用 `camera_transform()` 同步 Bevy 相机。星球 +Z 指北，Bevy 相机局部 −Z 朝前。
4. 在该系统之后为新出现的 `PlanetTile` 网格实体挂上自己的材质。插件维护实体、网格和相对坐标。零尺寸视口暂停更新；移除 `PlanetView` 时回收可见实体。
5. 如需渲染器接入，启用 `farlamp-bevy/render`。引擎和 Bevy 使用同一版本的 wgpu；[GPU 接口](crates/bevy/src/gpu.rs)复用宿主设备和队列。读回接口是阻塞的，适合在提交绘制后做离线采集，不用于每帧同步。

当前接入层支持一颗行星和一个视点。测试覆盖投影、地块选择、资产回收和离屏读回，不涵盖游戏玩法、窗口材质效果或逐顶点地形渐变。

## 验证

在本目录运行：

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features --no-deps -- -D warnings
cargo test --locked --workspace --all-targets --all-features
```

有可用图形设备时，可另外执行真实设备测试（没有适配器时应报错）：

```sh
cargo test --locked -p farlamp-gpu --test readback -- --ignored --nocapture
cargo test --locked -p farlamp-bevy --features render --test device -- --ignored --nocapture
```

## 授权

本目录的自研代码按 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 授权，使用者任选其一。没有将软件包发布到 crates.io；`publish = false` 用于防止误发布。Bevy 与第三方依赖保留各自的[许可和署名要求](../README.md#license)。
