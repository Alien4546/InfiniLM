# Finals selected profile

The unified submission entry is https://github.com/Alien4546/songshan-h3-final at
`101a7f4261076df09daf5d21de193aa056f52bd9`. It includes the exact selected userspace
runtime and additional Python dependencies. Its official-platform full video
validation is recorded separately from source-builder validation.

This component branch now selects H3 D128 M128/N16 and VAE D64 M128/N32,
with four warps and one stage; D72 and CAST remain at the working profile.
The VAE processor resolves its launcher from the selected library filename.
`final_selected_profile.json` records the selected kernel names, numerical binary
hashes and source provenance. `selected_sources/` retains the actual DSL,
generated C++ launchers with embedded selected GPU code objects, and headers.

The source builder now registers the D128 launcher directly. The unified runtime
uses a small compatibility symbol adapter for its existing registrar; both invoke
the same selected numerical kernel. This source update does not replace the
pinned runtime. GPU regeneration/full source rebuild for this branch revision has
not been rerun; the following build instructions describe the source path.

The official `examples/minimax_h3.py` remains byte-for-byte unchanged in this
update. Width768, height928,50 steps,124 frames,seed42 and24FPS remain mandatory.

---

# 嵩山杯 MiniMax-H3 FL2VA 复现

这组脚本为单节点 8 张海光 `gfx936` 构建 FL2VA。模型、首帧、提示词和输出路径由评测输入指定。正式生成固定为宽 768、高 928、50 步、124 帧、seed 42。源码构建包含 InfiniCore、InfiniLM、九齿生成的 D72/D128/D64 注意力和 FP32/BF16 CAST，以及 InfiniCore 的注意力注册器。

官方入口 `examples/minimax_h3.py` 保持原样，基于官方提交 `65deb91f840ebaef752d028fad2f3217ce0950f4`；将换行统一为 LF 后的 SHA256 为 `d744878f26759bc090a3e2ed2650f9f503dc717efafe50ddf4336b93f179f69d`。启动脚本在加载模型和 GPU 库前核验该源码，并只提取其中的参数定义进行检查。过去的宽 576、高 384、10 步记录属于历史调试，不能作为官方规格的性能或正确性结果。

## 准备源码和依赖

在可访问 GitHub 的机器上，按报告中的公开链接和 commit 检出 `InfiniCore`、`InfiniLM`、`ninetoothed`。对 InfiniCore 和 InfiniLM 执行 `git submodule update --init --recursive`。构建器另外使用 [ntops](https://github.com/InfiniTensor/ntops) 的 `9ae4166ad342e4745f0eed13a5a20d069e994fc0`，检出该版本后将四个源码目录放到同一个可写工作区。

已测的组件为 DTK 26.04、Linux x86_64、Python 3.11、海光 PyTorch 2.9.0（HIP、C++ ABI=1）、海光 Triton 3.5.1、xmake 3.0.5 和 GCC/G++ 11.4。保留镜像提供的厂商 PyTorch 和基础包（含 SymPy 1.14.0）。把 `requirements-linux-cp311.txt` 中的 wheel 预置到本地目录。该文件固定了额外依赖和已验证的 wheel 哈希。

以下命令从四个源码目录的父目录运行。`WHEELHOUSE` 指向已准备好的离线 wheel 目录。

```bash
source /opt/dtk/env.sh
python3 -m venv --system-site-packages .h3-venv
source .h3-venv/bin/activate
python -m pip install --no-index --no-deps --require-hashes \
  --find-links "$WHEELHOUSE" \
  -r InfiniLM/examples/songshan_h3/requirements-linux-cp311.txt
```

## 在 CPU 工作区离线构建

`BUILD_DIR` 可以指向评测账号有写权限的持久目录。xmake 为 Core 和 LM 分别保存配置及中间文件。构建可能跨多个 CPU 工作区时长，重新进入同一环境后可用原来的 `BUILD_DIR` 继续该阶段。

```bash
BUILD_DIR="$PWD/h3-build"
BUILD_ARGS=(--core-dir "$PWD/InfiniCore" \
  --ninetoothed-dir "$PWD/ninetoothed" --ntops-dir "$PWD/ntops" \
  --build-dir "$BUILD_DIR" --dtk-root /opt/dtk --jobs 2)

python InfiniLM/examples/songshan_h3/build.py "${BUILD_ARGS[@]}" --stage check
```

环境检查输出 `H3_BUILD_ENVIRONMENT_OK` 后，依次执行以下四条命令。需要为 AOT 指定节点本地的临时目录时，在 `aot` 命令增加 `--scratch-dir`。

```bash
python InfiniLM/examples/songshan_h3/build.py "${BUILD_ARGS[@]}" --stage aot
python InfiniLM/examples/songshan_h3/build.py "${BUILD_ARGS[@]}" --stage core
python InfiniLM/examples/songshan_h3/build.py "${BUILD_ARGS[@]}" --stage lm
python InfiniLM/examples/songshan_h3/build.py "${BUILD_ARGS[@]}" --stage backend
```

最后一步写出 `$BUILD_DIR/manifest.json`，包含生成库的相对路径和 SHA256。Python 扩展安装在本次使用的 Core 和 LM 源码目录中。八卡作业需要能访问这两份源码、`BUILD_DIR` 和同一套 Python 依赖。

## 在八卡作业运行 FL2VA

加载同一套 DTK 和 Python 环境。`MODEL`、`FIRST_FRAME`、`PROMPT`、`OUTPUT` 必须使用评测提供的输入和目标路径。`768×928` 按宽×高解释，正式命令如下：

```bash
python InfiniLM/examples/songshan_h3/run_fl2va.py \
  --build-dir "$BUILD_DIR" \
  --model-path "$MODEL" --first-frame "$FIRST_FRAME" \
  --text "$PROMPT" --output "$OUTPUT" \
  --gpus 0,1,2,3,4,5,6,7 --width 768 --height 928 \
  --num-frames 124 --steps 50 --seed 42 \
  --profile-json "${OUTPUT}.profile.json"
```

启动脚本拒绝不符合上述规格的参数，并禁止缩写参数名和重复的规格参数；省略规格参数时会显式补齐官方值。已明确给出的正确参数保持原样，不追加同名参数。所有其他参数由官方解析器检查，随后交给本仓库的 `examples/minimax_h3.py fl2va`。

正式生成前校验构建清单及 AOT 库。每次运行在 `${OUTPUT}.run-spec.json` 保存完整生效参数、实际入口参数、官方源码哈希、首尾帧文件哈希、AOT 哈希及完成状态。可用 `--run-spec-json` 指定该记录路径；`--profile-json` 还保存同一配置和逐步计时。生成完成只表示入口执行完成，记录中的 `quality_validation` 始终为 `not_performed`，必须另外检查输出与官方参考结果。

## 仅在 CPU 核验正式参数

以下命令不需要构建产物，不加载模型、不启动 GPU。它检查参数策略及官方源码哈希，打印补齐后的实际参数；不检查模型、输入图像内容或视频质量。

```bash
python InfiniLM/examples/songshan_h3/run_fl2va.py --validate-only \
  --model-path "$MODEL" --first-frame "$FIRST_FRAME" \
  --text "$PROMPT" --output "$OUTPUT" --gpus 0,1,2,3,4,5,6,7
```

正式验收还需要在官方规格下实际生成视频，检查进程退出码、视频可解码、宽 768、高 928、124 帧、帧率和音视频流，并使用 `examples/minimax_h3_compare.py` 与指定的官方参考输出比较。参数核验通过不能替代该验收；此次修复没有执行 GPU 生成或宣称相似度达标。

## 修复已恢复的历史运行包

`h3-runtime-20261113_073746.tar.gz` 是历史备份，其中外围交接入口仍包含 576×384、10 步的调试参数。它不能直接作为正式评测入口。本仓库保留原始 `examples/minimax_h3.py`，修复交接程序和优化启动器；不修改算子动态库，不需要重新编译。

使用包含本修复的完整 commit SHA 下载对应修复文件，先在 CPU 上执行：

```bash
SOURCE_REF="$(git -C InfiniLM rev-parse HEAD)"
python3 InfiniLM/examples/songshan_h3/apply_official_defaults.py \
  --runtime-root "$IFAB_AFS_HOME/h3-finals-recovery/h3-runtime" \
  --source-ref "$SOURCE_REF"
```

脚本核验下载文件、原始官方入口、首帧及 5 个 AOT 库的哈希，备份被替换的旧文件，并检查实际解析出的正式参数。验证失败会尝试回滚。成功报告 `OFFICIAL_INPUT_DEFAULTS_PASS` 和 `AOT_LIBRARIES_UNCHANGED`，同时明确报告 `CPU_VALIDATION_ONLY no video generated`。它不安装驱动、不加载模型、不启动视频生成。

修复后的交接程序会在视频旁保存 `run_spec.json`。视频验收必须同时读取该记录，以核对仅靠视频元数据无法验证的步数和种子。原始压缩包及旧 Word/PDF 交接说明不会因此自动更新，旧调试耗时也不能作为正式规格下的性能结果。

如果新平台在导入 `httpcore` 时无法读取系统 `h2` 包，可离线运行 `fix_http2_support.py`。该文件内含经 PyPI SHA256 核验的 h2 4.3.0、hpack 4.1.0 和 hyperframe 6.1.0，只安装到已有运行包的 `deps/support_v1`，不修改生成入口、官方参数或 AOT 库。它随后启动独立进程，检查 HTTP/Hugging Face、Qwen3-VL 和 H3 的 Python 导入链，记录结果；通过后再运行原来的八卡入口。此检查不加载模型权重或生成视频。
