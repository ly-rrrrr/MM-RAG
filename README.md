# MM-RAG 多模态知识库问答系统

基于 FastAPI + Vue 3 + ChromaDB + MySQL 的多模态 RAG 知识库问答系统，支持 PDF、Markdown、图片、Office 文档等知识源接入，覆盖“离线解析建库 - 在线混合检索 - Reranker 精排 - 流式生成 - RAG 评估”的完整链路。

在基础文本 RAG 之上，本项目重点扩展了 Provider 化模型管理、OCR/VLM 视觉解析增强、父子分块检索、文档级增量索引等能力，用于提升图文混排文档、课程讲义和技术文档场景下的召回质量与上下文完整性。

## 系统架构

```text
用户请求
    │
    ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Query       │───▶│  混合检索         │───▶│  Cross-Encoder   │
│  改写(可选)  │    │  向量 + BM25      │    │  Reranker 精排   │
└──────────────┘    └──────────────────┘    └──────────────────┘
                                                    │
                                                    ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  LLM 生成    │◀───│  parent 上下文    │◀───│  Top-K 结果       │
│  流式回答    │    │  回填 + Prompt    │    │  筛选/去重        │
└──────────────┘    └──────────────────┘    └──────────────────┘
```

离线建库链路：

```text
文档上传
  -> Parser 解析正文/表格/图片
  -> OCR 提取图片文字
  -> VLM caption 生成图片/表格语义描述
  -> parent-child 分块
  -> child chunk 向量化
  -> ChromaDB + MySQL 入库
```

## 核心功能

### 文档解析

- **PDF**：正文提取、表格提取、嵌入图片 OCR、可选 VLM caption。
- **Word / Excel / CSV / TXT / Markdown**：统一解析为结构化文本块。
- **图片**：OCR 文字识别，可选 VLM 语义描述。
- **语音**：保留百度 / 阿里云 ASR 语音转文本能力。

### Provider 化模型管理

模型能力通过 Provider/Fatory 解耦，避免在业务流程中写死具体模型：

- **EmbeddingProvider**：支持本地/HuggingFace `SentenceTransformer`，也支持 OpenAI-compatible embedding API。
- **RerankerProvider**：封装本地 BGE Reranker 精排。
- **OCRProvider**：默认 RapidOCR，预留 DeepSeek-OCR 本地接入边界。
- **VLMCaptionProvider**：支持 OpenAI-compatible 视觉模型 API，例如 Qwen2.5-VL，用于图片/表格/页面截图描述。

当前支持的典型组合：

```env
EMBEDDING_PROVIDER=sentence_transformer
EMBEDDING_MODEL=./models/bge-m3
EMBEDDING_TRUST_REMOTE_CODE=false

RERANK_PROVIDER=local_bge
RERANK_MODEL=./models/bge-reranker-v2-m3

OCR_PROVIDER=rapidocr
VLM_CAPTION_ENABLED=false
```

### 父子分块检索

支持 `parent_child` 分块策略：

```text
parent chunk：较大上下文，存 MySQL，用于最终喂给 LLM
child chunk：较小片段，写入 ChromaDB，用于精准召回
```

检索阶段先命中 child，再通过 `parent_id` 回填 parent：

```text
用户问题 -> 检索 child chunk -> 查 parent chunk -> 组装完整上下文 -> LLM 生成
```

### 增量索引基础能力

- 上传时计算 `file_hash`，相同内容跳过重复入库。
- chunk 记录 `chunk_hash`、`pipeline_version`、`chunk_strategy`、`embedding_model` 等元数据。
- 当前实现是文档级 hash 去重；chunk 级 diff、局部删除旧向量、局部重建仍是后续扩展点。

### 检索体系

- **向量检索**：文本 embedding -> ChromaDB HNSW 索引。
- **BM25 检索**：jieba 分词 + rank-bm25，Redis 缓存语料。
- **动态权重融合**：根据精确引用、数量词、语义问句等特征调整向量/BM25 权重。
- **Cross-Encoder 精排**：BGE Reranker 重新排序候选结果。
- **parent 回填**：父子分块模式下，用 child 召回，用 parent 生成。

### 多轮对话

- **Query 改写**：无历史跳过、规则判断省略、必要时调用 LLM 改写为独立问题。
- **流式输出**：SSE 返回 LLM 生成内容。
- **会话管理**：MySQL 持久化对话历史。

### 评估体系

- RAGAS 风格指标：`context_precision`、`faithfulness`、`answer_relevancy`。
- 支持无 ground truth 场景下的 LLM Judge / embedding 降级评估。
- 支持不同检索版本、权重组合、rerank 参数的实验报告对比。

## 快速启动

### 前置条件

- Python 3.12
- MySQL 8.0+
- Redis，可选但建议开启，用于 BM25 语料和权限缓存
- Node.js 20+
- 本地 embedding/reranker 模型，或可用的 OpenAI-compatible API

### 1. 后端

```bash
cd RAG_Project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python main.py
```

API 文档：

```text
http://localhost:8000/docs
```

### 2. 前端

```bash
cd frontend
npm install
npm run dev
```

前端地址：

```text
http://localhost:5173
```

### 3. 推荐验证顺序

先验证父子分块：

```env
EMBEDDING_PROVIDER=sentence_transformer
EMBEDDING_MODEL=./models/bge-m3
OCR_PROVIDER=rapidocr
VLM_CAPTION_ENABLED=false
CHUNK_STRATEGY=parent_child
PIPELINE_VERSION=parent-child-v1
```

再打开 VLM caption：

```env
VLM_CAPTION_ENABLED=true
VLM_CAPTION_PROVIDER=openai_compatible
VLM_CAPTION_MODEL=Qwen/Qwen2.5-VL-32B-Instruct
VLM_CAPTION_BASE_URL=你的API站点base_url
VLM_CAPTION_API_KEY=你的API_KEY
```

## 目录结构

```text
RAG_Project/
├── app/
│   ├── api/
│   │   └── routes/              # FastAPI 路由：auth/kb/docs/chat/search/models 等
│   ├── core/
│   │   ├── config.py            # Pydantic 配置，映射 .env
│   │   ├── logger.py            # Loguru 日志
│   │   ├── redis_client.py      # Redis 异步客户端
│   │   └── security.py          # JWT 与密码安全
│   ├── db/
│   │   ├── session.py           # SQLAlchemy 异步/同步 session
│   │   └── vector_store.py      # ChromaDB 封装
│   ├── models/
│   │   ├── db.py                # ORM 模型
│   │   └── schemas.py           # Pydantic schema
│   ├── parsers/
│   │   ├── base.py              # 统一 ParsedDocument / ContentBlock
│   │   ├── pdf.py               # PDF 正文/表格/OCR/VLM caption 解析
│   │   ├── image.py             # 图片 OCR/VLM caption 解析
│   │   ├── word.py              # Word 解析
│   │   ├── excel.py             # Excel/CSV 解析
│   │   ├── text.py              # TXT/Markdown 解析
│   │   └── voice.py             # 语音解析
│   └── services/
│       ├── providers/           # Embedding/Reranker/OCR/VLM Provider
│       ├── chunking.py          # recursive 与 parent_child 分块
│       ├── indexing.py          # file_hash/chunk_hash/pipeline signature
│       ├── document.py          # 文档解析、分块、向量化、入库流水线
│       ├── retrieval.py         # 混合检索、rerank、parent 回填
│       ├── embedding.py         # Embedding 服务门面
│       ├── reranker.py          # Reranker 服务门面
│       ├── ocr.py               # OCR/VLM caption 服务门面
│       ├── llm.py               # LLM 调用
│       └── query_rewriter.py    # 多轮对话 Query 改写
├── frontend/                    # Vue 3 前端
├── Huggingface_Downloader/      # HuggingFace 模型下载脚本
├── tests/evaluation/            # RAG 评估脚本和版本报告
├── main.py                      # FastAPI 应用入口
├── requirements.txt             # Python 依赖
└── .env.example                 # 环境变量示例
```

## 配置说明

核心配置项：

| 配置项 | 说明 | 示例 |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | Embedding Provider：`sentence_transformer` / `openai` | `sentence_transformer` |
| `EMBEDDING_MODEL` | 本地或 HuggingFace 文本 embedding 模型 | `./models/bge-m3` |
| `EMBEDDING_TRUST_REMOTE_CODE` | 是否允许 HuggingFace 模型执行自定义代码 | `false` |
| `OPENAI_EMBEDDING_MODEL` | API embedding 模型 | `text-embedding-3-small` |
| `RERANK_PROVIDER` | Reranker Provider | `local_bge` |
| `RERANK_MODEL` | 本地 reranker 模型 | `./models/bge-reranker-v2-m3` |
| `OCR_PROVIDER` | OCR Provider | `rapidocr` |
| `OCR_MODEL` | OCR 模型路径，DeepSeek-OCR 等后续扩展使用 | 空 |
| `VLM_CAPTION_ENABLED` | 是否启用 VLM 图片描述 | `false` |
| `VLM_CAPTION_PROVIDER` | VLM caption Provider | `openai_compatible` |
| `VLM_CAPTION_MODEL` | VLM caption 模型 | `Qwen/Qwen2.5-VL-32B-Instruct` |
| `CHUNK_STRATEGY` | 分块策略：`recursive` / `parent_child` | `parent_child` |
| `PARENT_CHUNK_SIZE` | parent chunk 大小 | `1500` |
| `CHILD_CHUNK_SIZE` | child chunk 大小 | `350` |
| `PIPELINE_VERSION` | 索引流水线版本，模型/分块策略变化时应更新 | `parent-child-v1` |
| `VECTOR_WEIGHT` | 向量检索基础权重 | `0.7` |
| `BM25_WEIGHT` | BM25 检索基础权重 | `0.3` |
| `REDIS_URL` | Redis 连接地址 | `redis://127.0.0.1:6379/0` |

注意：

- 切换 embedding 模型后，应重新入库文档，避免不同向量维度混入同一 Chroma collection。
- `Qwen/Qwen3-VL-Embedding-2B` 属于多模态 embedding，当前项目尚未完整接入图片向量入库链路。
- DeepSeek-OCR 本地推理入口仍需按官方 processor/model class 继续适配，当前不写不可靠伪实现。

## 检索流程详解

```text
用户查询
    │
    ├─▶ Query 改写
    │     1. 无历史 -> 跳过
    │     2. 规则检测 -> 零成本过滤
    │     3. LLM 改写 -> 仅必要追问触发
    │
    ├─▶ 混合检索
    │     ├─ 向量检索：Embedding -> ChromaDB
    │     ├─ BM25 检索：jieba -> rank-bm25
    │     └─ 动态权重融合
    │         ① 单侧无结果 -> 另一侧兜底
    │         ② 精确引用词 -> BM25 加权
    │         ③ 数量词/术语 -> BM25 加权
    │         ④ 语义疑问句 -> 向量加权
    │         ⑤ 低重叠度 -> 权重均衡
    │
    ├─▶ Reranker 精排
    │     └─ BGE-Reranker -> sigmoid 归一化 -> Top-K
    │
    ├─▶ parent 回填
    │     └─ child 命中 -> parent_id 查大块上下文
    │
    └─▶ LLM 生成
          └─ 组装 Prompt -> SSE 流式输出
```

## RAGAS 评估体系

项目保留 RAGAS 风格的评估脚本，用于量化检索质量和生成质量，并支持版本对比。

### 主要指标

| 维度 | 指标 | 说明 |
| --- | --- | --- |
| 检索相关性 | `context_precision` | 检索到的 chunks 与 query 是否相关 |
| 生成忠实度 | `faithfulness` | 回答是否能被上下文支撑 |
| 回答相关性 | `answer_relevancy` | 回答整体是否贴合问题 |
| 检索命中 | `retrieval/recall@k` | 有 ground truth 时评估答案是否被召回 |
| 检索精度 | `retrieval/precision@k` | 有 ground truth 时评估 Top-K 相关比例 |

### 无 Ground Truth 评估

如果没有标准答案，可以使用 no-gt 评估脚本，依赖 LLM Judge 或 embedding 相似度对：

- context precision
- faithfulness
- answer relevancy

进行近似评估。

### 版本对比

推荐将不同检索策略保存为不同版本：

```text
V1: baseline recursive chunk
V2: BM25/向量权重调整
V3: parent_child + rerank_multiplier 调整
V4: OCR/VLM caption 增强
```

对比重点：

- `context_precision` 是否提升
- `faithfulness` 是否下降
- `avg_retrieval_ms` 是否过高
- VLM caption 是否带来更好的图文混排召回

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 后端框架 | FastAPI + Uvicorn |
| 前端 | Vue 3 + Element Plus + Vite |
| 向量库 | ChromaDB |
| 关系数据库 | MySQL 8.0 + SQLAlchemy 2.0 |
| 缓存 | Redis |
| 文本 Embedding | BGE-M3 / BGE-large-zh / Qwen3-Embedding / OpenAI-compatible embedding |
| 多模态扩展 | OCR + VLM caption，Qwen3-VL-Embedding 待完整接入 |
| Reranker | BGE-Reranker-V2-M3 |
| OCR | RapidOCR，DeepSeek-OCR 预留 |
| VLM | Qwen2.5-VL / OpenAI-compatible vision API |
| LLM | OpenAI-compatible / DeepSeek / 通义千问 / 文心一言 / Ollama |
| 检索 | ChromaDB 向量检索 + BM25 + 动态权重融合 |
| 评估 | RAGAS 风格指标 + LLM Judge + Embedding 相似度 |
| 认证权限 | JWT + bcrypt + RBAC |
| 日志 | Loguru |

## 当前边界

- 已实现 OCR + VLM caption 进入文本 RAG 链路。
- 已实现文本 embedding 的 Provider 化和本地/HuggingFace 路径兼容。
- 已实现父子分块与 parent 回填。
- 已实现文档级 hash 去重。
- 尚未完整实现 Qwen3-VL-Embedding 这类多模态 embedding 的图片向量入库。
- 尚未实现 chunk 级增量更新和强事务索引重建。
