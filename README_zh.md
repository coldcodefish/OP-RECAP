# OP-RECAP

**分子磷核算与生物响应引导的水质评价**

OP-RECAP 用于评价水体中的有机磷污染物及其实测转化产物。它在统一的摩尔磷基准上保留分子身份，量化不完整处理评价所带来的偏差，在固定检测预算下比较监测清单，并针对特定生物终点拟合模型，用于预测和筛查新水样。可将本工具用于自己的化学数据，以及在可得时配套的生物观测数据；使用过程不需要原始研究数据、历史分析脚本或网络服务。

[English README](README.md) · [计算方法](docs/METHODS.md) · [Python 模型 API](docs/MODEL_API.md) · [输入输出参考](docs/INPUT_OUTPUT.md)

## 快速开始

需要 Python 3.10 或更高版本。在仓库根目录运行：

```bash
python -m pip install .

python -m oprecap demo --out results/demo
```

demo 会依次运行磷核算、清单覆盖、处理评价、候选清单描述、留出清单选择、新水样排序、分组模型比较、模型拟合与预测，并生成明确标注的**模拟**数据。其中的预测值仅用于演示软件运行，不构成环境毒性证据。

## 工作流一览

`init` 生成空白输入模板，`demo` 用模拟数据端到端跑通下表中的分析命令；后续小节给出完整命令和适用条件。

| 任务 | 命令 | 输出 |
|---|---|---|
| 准备输入 | `init` | 空白 CSV 模板 |
| 已测目标磷核算 | `phosphorus`、`coverage` | 各样品分子磷；相对参照集的清单覆盖比例 |
| 处理评价 | `treatment` | 母体与母体+产物降幅；遗漏偏差 |
| 监测清单描述与选择 | `enumerate`、`screen` | 候选清单；相对随机与配额基准的留出命中收益 |
| 新水样筛查 | `fit-panel`、`rank` | 冻结的清单规则；生物测定的优先名单 |
| 生物响应比较与预测 | `compare-models`、`fit-model`、`predict` | 分组验证结果；可移植 JSON 模型；终点预测值与各终点优先序 |

## 用于自己的水样

```bash
python -m oprecap init --out my_data
```

在生成的 CSV 中填入自己的实测数据。两个化学文件始终必需，其余表格取决于所做的分析。对新水样，先运行 `python -m oprecap init --out future_data`，然后填写 `future_data/chemistry.csv`，仅在需要时填写 `future_data/samples.csv`。新水样应使用与训练相同的化合物元数据；预测不需要响应值和分组标签。

| 输入 | 必需字段 |
|---|---|
| `compounds.csv` | `compound`、`molecular_weight_g_mol`、`n_p` |
| `chemistry.csv` | `sample_id`、`compound`、`concentration`、`unit` |
| `samples.csv` | `sample_id`、实测终点、分组标识（例如 `region` 或 `batch`）、可选的实测背景变量 |
| `pairs.csv` | `comparison_id`、`influent_sample_id`、`effluent_sample_id` |

浓度为化合物质量浓度（`ng/L`、`ug/L`、`mg/L`）或化合物摩尔浓度（`nmol/L`），不是元素磷质量。对于显式未检出，应填写 `detected=false`，并在同一单位下给出 `reporting_limit`，同时一致地选择 `--nd-policy zero`、`half_rl` 或 `rl`；定量检出行填写 `detected=true`。缺测行不等于零。详见[输入参考](docs/INPUT_OUTPUT.md)。

### 1. 评价监测覆盖与处理

把示例化合物名称替换为自己数据中的实测名称。这些确定性计算不需要生物校准。

```bash
python -m oprecap phosphorus --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --out results/phosphorus

python -m oprecap coverage --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --panel TPHP,DPHP --out results/coverage

python -m oprecap treatment --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --pairs my_data/pairs.csv --parent TPHP --product DPHP --out results/treatment
```

覆盖率是相对于实测的参照目标集，而不是总水体磷。处理输出量化的是水相浓度下降，以及排除已测产物所导致的偏差，不是全系统的质量去除。

### 2. 选择监测清单并筛查未来水样

使用具有实测生物响应的队列进行选择与留出评价，并按研究需要设定清单规模与检测预算。`--mode leave_one_region_out` 评价向留出区域的外推；`screen` 默认在同区域内重复留出。

```bash
python -m oprecap screen --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --panel-size 4 --repeats 100 --test-budget 5 --out results/screen

python -m oprecap fit-panel --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --panel-size 4 --objective effect --out results/panel

python -m oprecap rank --chemistry future_data/chemistry.csv --compounds my_data/compounds.csv --model results/panel/selected_panel.json --budget 8 --out results/rank
```

`rank` 不需要新水样的生物观测，它把已选定并冻结的清单规则应用于新测化学数据。`enumerate` 用于在带标签队列上描述候选清单；不要把这类样本内结果当作独立验证。

### 3. 训练响应模型并预测新水样

用 `compare-models` 在分组外层验证下评价总分子磷、单个化合物、检出标志和实测背景变量各自的增量价值。应选择含义明确且前后一致的终点，并使用相互独立的训练/验证分组。

```bash
python -m oprecap compare-models --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --responses response --background toc,other_pollutant_sum --group-column region --budget 8 --out results/comparison

python -m oprecap fit-model --chemistry my_data/chemistry.csv --compounds my_data/compounds.csv --samples my_data/samples.csv --responses response --background toc,other_pollutant_sum --group-column region --feature-mode molecules_and_detection --out results/model

python -m oprecap predict --chemistry future_data/chemistry.csv --compounds my_data/compounds.csv --samples future_data/samples.csv --model results/model/response_model.json --budget 8 --out results/prediction
```

若输入包含未检出，请在所有适用的训练与预测命令中加上相同的 `--nd-policy` 选项。`--background` 中的列只是示例：训练时可替换或省略，预测时则须提供相同的变量、单位和预处理。新水样需要模型要求的化学测量值和已拟合的背景变量，不需要实测生物响应。Ridge 正则化通过分组交叉验证调参，模型保存为可移植 JSON。预测以原始终点尺度返回，并给出各终点的优先序。

所有命令都支持 `--help`；预测或排序时，`--nd-policy` 必须与已拟合模型一致。输出为 CSV/JSON 加运行元数据。分析命令请使用新的输出目录，或显式加上 `--overwrite`。

## 科学范围

- 不提供通用的预训练毒性或生态损害模型。应针对所关心的终点和环境域拟合并验证模型。只有化学输入时，可支持磷核算和处理评价，但不能据此校准生物响应模型。
- 筛查是为后续生物测定排序候选水样；它不诊断生态损害、不赋予法规状态，也不确立因果关系。
- 本版本是可复用的评价软件，不是论文全部分析的复现。研究特定的复现代码与数据另行保存。

## 仓库与联系

仓库：<https://github.com/coldcodefish/OP-RECAP>。有问题或 bug 请提交 issue。

## 测试与引用

```bash
python -m unittest discover -s tests -v
```

见[验证说明](VALIDATION.md)、[发布说明](CHANGELOG.md)、[引用元数据](CITATION.cff)、[作者](AUTHORS.md)、[MIT 软件许可](LICENSE) 与[数据范围](DATA_LICENSE.md)。v1.1.1 已归档，DOI：https://doi.org/10.5281/zenodo.24920199 。
