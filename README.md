# Literature Discovery & OA Download Pipeline

一套从“研究对象清单”出发，完成检索词扩展、PubMed 等数据库召回、SciBERT 相关性筛选、PMID/DOI 清单整理，并按合法开放获取（Open Access, OA）路径下载全文的可复现流程。

这个仓库最初用于鱼类物种文献收集，但核心方法并不依赖鱼类：把 `fishname.txt` 换成目标领域的对象清单，并调整标注规则，就可以迁移到植物、微生物、疾病、基因或其他专题。

## 流程概览

```text
研究问题
  -> 整理物种/主题词表
  -> DeepSeek 扩展学名、旧名、俗名和拼写变体
  -> PubMed / Europe PMC / OpenAlex 全量元数据召回
  -> DOI / PMID / PMCID / 标题+年份去重
  -> 构建标注集
  -> 训练 SciBERT 二分类模型
  -> 对全部候选文献筛选
  -> 导出 PMID / DOI 总表
  -> PMC OA 匹配与 XML/PDF 下载
  -> 输出缺失全文清单，供其他合法 OA 来源补充
```

检索阶段追求高召回，允许暂时带入噪声；SciBERT 阶段负责提高精度；下载阶段只处理 PMC OA 或其他明确可合法访问的 OA 全文。PMID 是题录编号，不代表一定存在开放全文。

## 代码结构

| 路径 | 作用 |
|---|---|
| `discovery/` | 检索词构造、多源检索、去重、标注、SciBERT 训练和推理核心代码 |
| `scripts/discover_fish_literature.py` | 从单个物种或对象清单召回文献元数据 |
| `scripts/export_scibert_inputs.py` | 合并并导出 SciBERT 输入 |
| `scripts/build_annotation_sample.py` | 抽取训练标注样本 |
| `scripts/auto_label_annotation_sample.py` | 可选：用 DeepSeek 预标注，之后仍应人工复核 |
| `scripts/validate_annotation_labels.py` | 校验标签并生成干净训练集 |
| `scripts/split_annotation_train_val_test.py` | 划分训练、验证和测试集 |
| `scripts/train_scibert_relevance.py` | 微调 SciBERT 相关性分类器 |
| `scripts/run_scibert_screening.py` | 对完整候选池执行模型筛选 |
| `scripts/build_final_manifest.py` | 合并旧 PMID 语料和新发现结果，生成最终清单 |
| `1.py` | PMID -> PubMed 元数据 -> PMC OA 匹配 -> XML/PDF 下载 |
| `2.py` | 只读汇总与覆盖率报告，不执行下载 |

详细中文说明见 [docs/WORKFLOW_ZH.md](docs/WORKFLOW_ZH.md)。检索模块的参数说明见 [docs/discovery_usage_zh.md](docs/discovery_usage_zh.md)。

## 安装

推荐 Python 3.10+。

```powershell
git clone https://github.com/runtoccc/Download.git
cd Download
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

训练和运行 SciBERT 时再安装机器学习依赖：

```powershell
python -m pip install -r requirements-ml.txt
```

## 1. 准备对象清单

`fishname.txt` 展示了批量输入格式，每行一个物种名，行首的 `- ` 可以省略：

```text
- Ameiurus melas
- Astyanax mexicanus
- Carassius auratus
```

单物种测试不需要文件，可直接使用 `--species`。

## 2. 可选：配置 DeepSeek 扩词

复制模板，并仅在本地填入密钥：

```powershell
Copy-Item deepseek_config.example.json deepseek_config.local.json
```

`deepseek_config.local.json` 已被 Git 忽略。DeepSeek 仅用于生成 accepted name、synonym、historical name、common name、拼写变体和缩写；调用失败时会自动退化为原始输入词检索。

## 3. 召回文献元数据

先用单个物种做冒烟测试：

```powershell
$env:NCBI_EMAIL="your_email@example.com"
python scripts/discover_fish_literature.py `
  --species "Ameiurus melas" `
  --sources pubmed,europepmc,openalex `
  --force
```

确认输出正常后运行整个清单：

```powershell
python scripts/discover_fish_literature.py --fishname-file fishname.txt
```

主要输出：

- `discovery_output/by_species/<slug>/search_terms.json`：实际使用的检索词；
- `*_raw.jsonl`：各数据源的原始召回；
- `metadata_candidates.csv`：单对象去重候选集；
- `discovery_output/discovery_metadata_candidates.csv`：全局候选集。

去重键优先级为 DOI -> PMID -> PMCID -> 规范化标题+年份。

## 4. 构建标注集并训练 SciBERT

```powershell
python scripts/export_scibert_inputs.py
python scripts/build_annotation_sample.py
python scripts/auto_label_annotation_sample.py --deepseek-config deepseek_config.local.json
```

DeepSeek 预标注不能替代人工判断。复核 `discovery_output/annotation_sample.csv` 中的 `label` 和 `note` 后继续：

```powershell
python scripts/validate_annotation_labels.py
python scripts/split_annotation_train_val_test.py
python scripts/train_scibert_relevance.py
python scripts/run_scibert_screening.py
```

筛选结果默认写入 `outputs/scibert_screened.csv`。模型给出的 `keep/review/drop` 应结合验证集指标和人工抽查解释，不应当作事实标签。

## 5. 生成最终 PMID / DOI 清单

```powershell
python scripts/build_final_manifest.py
```

主要结果：

- `data/final_manifest.csv`：最终文献总表；
- `data/doi/doi.csv`：去重 DOI；
- `outputs/reports/final_manifest_summary.md`：汇总报告。

如果只需要进入 PMID 下载阶段，可从 `final_manifest.csv` 的 `pmid` 列导出为 TXT、CSV 或 JSON。`1.py` 支持这三种输入。

## 6. 按 PMID 下载 PMC OA 全文

准备一个每行一个 PMID 的文件，例如 `data/input/pmids.txt`，然后先做小规模 dry run：

```powershell
python 1.py `
  --input data/input/pmids.txt `
  --stage all `
  --limit 100 `
  --manifest outputs/tmp/pmc_manifest_test.csv `
  --pmc-targets outputs/tmp/pmc_targets_test.csv `
  --cache-dir outputs/tmp/cache `
  --exports-dir outputs/tmp/exports `
  --download-dir outputs/tmp/raw_pmc `
  --email $env:NCBI_EMAIL `
  --dry-run-download
```

正式运行：

```powershell
python 1.py `
  --input data/input/pmids.txt `
  --stage all `
  --clean-rebuild `
  --email $env:NCBI_EMAIL
```

下载器会：

1. 补全 DOI、PMCID、题名、年份和期刊；
2. 对照官方 PMC OA 索引；
3. 建立 `data/pmc_targets.csv`；
4. 下载允许使用的 XML/tar.gz 和非商业 OA PDF；
5. 将未覆盖记录写入 `data/exports/fallback_uncovered.csv`。

## 合规与边界

- 本仓库的默认下载链只处理明确允许访问的 OA 内容；
- PubMed 命中、PMID、PMCID 或 DOI 都不等于全文开放；
- 付费文献只保留元数据或缺失清单，不绕过访问控制；
- 使用 NCBI E-utilities 时请提供邮箱、遵守速率限制，批量任务建议配置 `NCBI_API_KEY`；
- API Key、模型权重、PDF、缓存和大规模运行结果均不应提交到 Git。

## 复现建议

第一次迁移到新领域时，先用 5-10 个对象验证检索词质量，再跑全量召回；人工复核标注集；保存随机种子、模型版本、阈值和运行日期；最后随机抽查 `keep` 与 `drop` 两端，避免模型把“提到对象”误判成“研究对象”。

## License

仓库当前未声明许可证。公开复用前请由维护者补充合适的开源许可证。
