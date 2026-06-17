# Multi-Value Memristor Reservoir Computing Explorer

这是一个 **Biomemristor Reservoir Computing with Multi-Value Mask** 方向的小型软件 demo。

项目只回答一个问题：

> 如果 nonvolatile memristor 可以提供多值 temporal mask，而 volatile biomemristor 可以提供短时记忆和非线性动态，那么 multi-value mask 是否能让 reservoir computing 更好地识别 ECG / speech-like 时序信号？

它是一个用于邮件展示和研究交流的 **behavior-level simulator**。

## Data

默认任务是 `mitbih208`，优先使用公开真实 ECG 数据：

- **SciPy ECG sample**，来自 PhysioNet MIT-BIH Arrhythmia Database record 208。
- 该 ECG 是 5 分钟真实心电信号，采样率 360 Hz。
- Demo 按 SciPy 文档中描述的 normal-like、PVC-like、artifact-like 时间段切片，形成一个可解释的小型真实 ECG 分类任务。

下载数据：

```powershell
& 'C:\Anaconda\python.exe' download_data.py
```

下载后应出现：

```text
data/ecg.dat
```

如果没有这个文件，demo 会自动使用 synthetic ECG fallback，并在网页上提示，避免误以为正在跑真实数据。

## What It Shows

- **Nonvolatile memristor mask**：binary / ternary / 4-level / 8-level 多电导态 temporal mask。
- **Volatile biomemristor reservoir**：用 leaky nonlinear dynamics 模拟短时记忆和非线性响应。
- **Real-data priority**：优先使用 MIT-BIH 208 真实公开 ECG 数据。
- **Lightweight readout**：只训练 ridge regression readout，突出 reservoir computing 的低训练成本。
- **Paper-style visualization**：流程图、mask-level accuracy bar、noise robustness curve、confusion matrix、reservoir heatmap。

## Paper Connection

这份 demo 对应 biomemristor RC 论文里的三层思想：

```text
nonvolatile memristor  -> multi-value temporal mask
volatile biomemristor  -> physical reservoir with short-term memory
linear readout         -> low-cost temporal signal classifier
```


## Quick Start

推荐使用本机 Anaconda 环境：

```powershell
& 'C:\Anaconda\python.exe' run_experiment.py
```

运行后会生成：

- `reports/memristor_rc_report_<timestamp>.html`
- `reports/memristor_rc_results_<timestamp>.csv`

打开交互式网页：

```powershell
& 'C:\Anaconda\python.exe' -m streamlit run app.py
```

然后在浏览器打开 Streamlit 给出的 `Local URL`，通常是：

```text
http://localhost:8501
```

## How To Read The Demo

页面新增：

- `Project flow`：从公开 ECG 数据到 temporal mask、器件噪声、volatile reservoir、ridge readout 的流程图。
- `Paper Connection`：说明每一步如何对应 biomemristor RC 论文。
- `Paper-style result panels`：参考论文展示形式，用 accuracy bar、noise robustness curve、confusion matrix 组织结果。

左侧参数：

- `Task`：默认 `mitbih208`；如果 `data/ecg.dat` 不存在，会自动 fallback。
- `Mask conductance levels`：选择 mask 电导态数量，核心对比是 2/3/4/8 level。
- `Reservoir nodes`：reservoir 节点数，越大表达能力越强但计算更重。
- `Nonvolatile mask noise`：模拟 memristor mask 写入/电导误差。
- `Reservoir read noise`：模拟 reservoir 状态读出噪声。
- `Volatile memory decay`：模拟短时记忆强弱，越大表示状态保留更久。

主页面：

- `Accuracy`：测试集分类准确率。
- `Input temporal signal`：一个输入时序样本。
- `Nonvolatile memristor mask`：multi-value temporal mask 预览。
- `Volatile reservoir state`：输入经过 reservoir 后的状态热图。
- `Three compact sweeps`：自动比较 mask levels、read noise、reservoir size 对准确率的影响。

## Repository Layout

```text
app.py                    # Streamlit interactive demo
run_experiment.py         # one-command report generator
download_data.py          # download public ECG data
data/                     # public dataset cache
src/memristor_rc/         # core simulator package
tests/test_core.py        # smoke tests
docs/                     # environment notes and future project plan
reports/                  # generated HTML/CSV outputs
```

