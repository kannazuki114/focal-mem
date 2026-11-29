# FocalMem

[English](README.md) | 简体中文

**面向 AI Agent 的跨平台、本地优先分层上下文与因果指针记忆系统（MCP + CLI）。**

**FocalMem** 不强行堆叠百万 Token 的扁平历史窗口，而是借鉴计算机多级缓存（`L1 / L2 / L3`）与人脑记忆整理机制：将核心约束钉死在高清层，把历史对话压缩为高密度摘要，原文留在磁盘冷存储中仅挂接“自愈型行号指针”，主动隔离已被否决的废案，并在空闲间隙通过“微睡眠”守护任务离线整理记忆。

---

## 核心特性

1. **视觉焦距三级分辨率（`L1 / L2 / L3`）**
   - **`L1_PINNED`**：核心铁律与不可违背约束，开局对焦必加载，免疫遗忘衰减。
   - **`L2_GIST`**：高密度语义摘要卡，依据惊奇度（Surprise）与访问热度（LRU）动态升降级。
   - **`L3_ARCHIVE`**：冷存储索引；完整原文留在本地文件，不污染活跃上下文窗口。
2. **因果图谱 + 自愈型原文指针**
   - 图谱节点之间通过因果演化边（`causes`、`depends_on`、`supersedes`、`contradicts`、`related_to`）关联，默认检索仅返回精简摘要与指针索引，大幅节约 Token。
   - 指针同时记录 `uri`、`start_line:end_line`、`anchor_text`、`anchor_offset` 与片段指纹 `snippet_hash`。
   - 当文件编辑导致行号偏移时，`pointer_hydrate` 根据原文指纹和锚点校验新坐标，并在定位明确时回写。
3. **主动遗忘阀（防上下文腐烂与“翻旧账”）**
   - 当方案被推翻时，通过 `memory_supersede` 建立因果替代链，将旧方案标记为 `superseded` 并踢出默认召回，同时在开局注入“禁区提示”。
   - 写入或置顶时自动对 `L1_PINNED` 铁律执行双向约束与极性冲突检测。
4. **“微睡眠”离线整理引擎（`Dreamer`）**
   - 支持带租约代数锁保护的异步任务队列（`dream_queue`）、按类型和相同标题及正文合并 L2 重复记忆、冷门节点 L2->L3 降级，以及按文件分组缓存的活跃指针体检。
   - **双模运行**：零外部 API Key 时采用本地启发式规则稳定运行；配置后可接入轻量级小模型（支持 **OpenAI 兼容接口** 与 **Google Gemini 原生 REST API**）。
5. **跨平台通用与零外部数据库依赖**
   - 基于单文件 **SQLite（WAL + FTS5）**，结合 `trigram` 与防通配符注入的转义 `LIKE` 实现中英文混合检索。
   - 提供标准 **MCP v2（`stdio`）** 服务端、`focal` CLI，以及面向 **Google Antigravity**、**Claude Code**、**Cursor** 和通用 MCP 客户端的一键适配生成器（含适配网页版 AI 的纯净 Markdown 交接快照导出）。

---

## 整体架构

```text
+-------------------------------------------------------------------+
|          AI 客户端层（Google Antigravity / Claude Code / Cursor）  |
+-----------------------------+-------------------------------------+
                              |  标准 MCP v2 (stdio) / 生命周期 Hook
                              v
+-------------------------------------------------------------------+
|   MCPServer (mcp_server.py)   &   CLI / Hook 胶水层 (cli.py)      |
+-----------------------------+-------------------------------------+
                              |
                              v
+-------------------------------------------------------------------+
|  FocalEngine (engine.py)  |  自愈指针模块 (pointer.py)             |
|  FocalDreamer (dreamer.py)|  SQLite WAL + FTS5 内核 (db.py)       |
+-------------------------------------------------------------------+
```

---

## 快速开始

### 环境要求
- Python `>= 3.12`
- 推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理环境

### 安装与项目接入

```bash
# 克隆仓库
git clone https://github.com/kannazuki114/focal-mem.git
cd focal-mem

# 安装运行与测试依赖
uv sync --dev

# 在目标工作区初始化记忆库并生成对应客户端配置
uv run focal --workspace /path/to/your/project init --client antigravity
# 或针对 Claude Code / Cursor / 通用客户端：
uv run focal --workspace /path/to/your/project init --client claude
uv run focal --workspace /path/to/your/project init --client cursor
uv run focal --workspace /path/to/your/project init --client generic

# 若需提交配置至团队仓库，追加 --portable 生成不含本机绝对路径的可移植配置
uv run focal --workspace /path/to/your/project init --client antigravity --portable

# 或者作为全局动态路由 MCP 服务运行（通过 workspace_path 按项目懒建并落盘至各自 .focal/focal.db）
uv run focal mcp --workspace-routing
```

> **提示**：使用单项目接入命令（`focal init --client ...`）会立即初始化 `.focal/focal.db` 并激活 Hook 闭环；若仅启用 `--workspace-routing` 全局动态路由且配合懒加载 Hook，每个新项目需至少通过 `memory_commit`、`memory_ingest` 或 `focal commit` 写入首条记忆后，全局 Hook 的开局注入与收尾自动抓取才会对该目录激活（请以实际打开的仓库根目录作为 `workspace_path`）。

---

### Codex、DeepSeek Harness 和 Antigravity 共用项目记忆

三个客户端都通过本地 stdio 启动同一个 FocalMem 可执行文件。下面以 Windows 为例，替换两处绝对路径。切换客户端后，工具调用仍传入同一个项目绝对根目录 `workspace_path`，写入和检索使用相同的命名空间。默认命名空间是 `default`。

**Codex**  在已有 `config.toml` 的 `[mcp_servers.focal-mem]` 段中设置：

```toml
[mcp_servers.focal-mem]
command = "C:/tools/focal-mem/.venv/Scripts/focal.exe"
args = ["mcp", "--workspace-routing", "--allowed-roots", "D:/projects/my-project"]
```

**DeepSeek Harness**  在对应 profile 的 MCP 设置中新增本地 stdio 服务，名称设为 `focal-mem`，使用上面的 command 和 args。独立试点 profile 也可把以下条目合入其 Cordis 配置。若已有其他服务，建议用 MCP 设置追加，避免整个 `servers` 映射被覆盖。 [DSH MCP 配置](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-manager/README.md)

```yaml
- id: mcp-manager
  config:
    servers:
      focal-mem:
        transport: stdio
        command: C:/tools/focal-mem/.venv/Scripts/focal.exe
        args: ["mcp", "--workspace-routing", "--allowed-roots", "D:/projects/my-project"]
```

**Antigravity**  打开 MCP 配置，在已有 `mcpServers` 中合入服务。项目内的 Antigravity 适配器也可以继续使用。 [Antigravity MCP 文档](https://antigravity.google/docs/mcp?tab=ide)

```json
{
  "mcpServers": {
    "focal-mem": {
      "command": "C:/tools/focal-mem/.venv/Scripts/focal.exe",
      "args": ["mcp", "--workspace-routing", "--allowed-roots", "D:/projects/my-project"]
    }
  }
}
```

先让三端各自调用 `memory_bootstrap`，再在试点用 `memory_commit` 写入一条可识别的测试记录，并从另外两端用 `graph_query` 验证 ID 相同。替换已加载的 FocalMem 后，从新连接验证工具 schema 和结果。

### Codex 项目 Hook

```powershell
focal --workspace "D:/projects/my-project" init --client codex --preview
focal --workspace "D:/projects/my-project" init --client codex
focal --workspace "D:/projects/my-project" init --client codex --uninstall
```

安装后，在受信任的项目中用 Codex 的 `/hooks` 审核 FocalMem 条目。开局和压缩后的 `SessionStart` 恢复预算内记忆，`PreCompact` 和 `Stop` 把转录中识别出的用户与助手正文增量入本地 Dreamer 队列。项目内只需安装一次，Hook 自身不调用模型。整理队列可继续用 `focal dream`。卸载会停用此项目的 FocalMem Hook，保留项目库。 [Codex Hooks 文档](https://learn.chatgpt.com/docs/hooks)

### 离线编辑一条记忆

```powershell
focal --workspace "D:/projects/my-project" note export mem_xxxxxxxxxxxx --output decision.md
focal --workspace "D:/projects/my-project" note apply decision.md
focal --workspace "D:/projects/my-project" note apply decision.md --write
```

使用编辑器修改元数据注释下方的正文。相对文件路径按项目根目录解析。导出会保护现有文件，回写后继续编辑时请重新导出到新文件。预览显示差异，`--write` 更新正文及检索索引，兼容旧库的原有结构。修改 L1 铁律会重新检查同一命名空间的活跃 L1 和 L2 记忆。文件过期、属于其他项目或对应记忆已经废止时会被拒绝。整个流程仅使用本地文件和数据库。

## CLI 常用命令

```bash
# 查看 L1/L2/L3 记忆分布、待整理队列及未决冲突告警
uv run focal status

# 写入一条 L1 核心铁律并挂接自愈原文指针
uv run focal commit \
  --title "零外部数据库约束" \
  --content "本地运行时必须坚持单文件 SQLite，不强制依赖 Docker 服务。" \
  --tier L1_PINNED \
  --kind constraint \
  --file README.zh-CN.md \
  --lines 1-10

# 执行因果图谱轻量检索（仅返回摘要与指针 ID）
uv run focal search "SQLite" --depth 1

# 按指针按需拉回磁盘原文（行号漂移时自动触发自愈）
uv run focal hydrate ptr_xxxxxxxxxxxx --context 5 --max-lines 100 --max-chars 6000

# 废止过时方案并用新结论替代（旧废案自动隔离出默认召回）
uv run focal supersede mem_xxxxxxxxxxxx \
  --title "存储引擎最终定稿" \
  --content "改用内置 SQLite WAL + FTS5 方案。" \
  --reason "满足零外部依赖约束"

# 将观察文本或文件投递到微睡眠队列并立即运行一次整理周期
uv run focal ingest --file notes.md --run
uv run focal dream

# 导出纯净 Markdown 上下文交接快照（可复制粘贴至任意网页版 AI）
uv run focal export --snapshot --max-chars 10000

# 查看或迁移旧版全局中央库中的历史项目到对应工作区 .focal/focal.db
uv run focal list-legacy
uv run focal --workspace /path/to/your/project migrate-legacy
```

---

## MCP 工具与资源列表

通过标准 `stdio`（`focal mcp`，全局插件可传 `focal mcp --workspace-routing`）向任意支持 MCP 的客户端暴露以下工具与资源：

| 工具 / 资源 | 功能说明 |
| :--- | :--- |
| `memory_bootstrap` | 开局对焦：在预算内优先拉取 `L1_PINNED` 核心铁律，并返回未决冲突、`L2_GIST` 摘要卡及废案禁区（目标未建库时返回空结构）。 |
| `graph_query` | 混合全文 + N 跳因果图谱检索，仅返回精简节点和指针索引，不注入大段原文。 |
| `pointer_hydrate` | 顺指针拉回磁盘原文切片（支持漂移/段落伸缩自愈及输出上限防撑爆），并刷新热点与将归档 L3 记忆升回 L2。 |
| `memory_commit` | 写入新记忆节点，可选挂接原文指针、因果父节点并执行 L1 冲突初筛（首次写入时懒建 `<workspace_path>/.focal/focal.db`）。 |
| `memory_pin` | 将已有记忆升格并钉死为 `L1_PINNED` 核心铁律，自动检测 L1 冲突。 |
| `memory_forget` | 主动遗忘无效噪音或废弃记忆（踢出默认召回并联动清理关联未决冲突）。 |
| `memory_ingest` | 投递原始文本或按标题/段落自动分块后的项目文件进入微睡眠队列（支持可选立即整理）。 |
| `memory_supersede` | 主动遗忘阀：原子废止旧结论、关闭残余幽灵冲突并关联替代节点。 |
| `memory_resolve_conflict` | 将指定冲突告警标记为 `resolved` 或 `dismissed`。 |
| `dream_consolidate` | 手动触发微睡眠周期（支持 `max_tasks` 分批防超时，默认 10 条）：去重保留热度遗产、热度降级与全库活跃指针体检。 |
| `memory_export_snapshot` | 生成纯净 Markdown 跨会话交接快照。 |
| `focal://l1-pinned` | 暴露固定模式下默认项目快照的 MCP Resource（`text/markdown`）。 |
| `focal://snapshot/{project_id}` | 支持固定模式下多项目命名空间的 MCP Resource 资源模板。 |

> 全部 11 个 MCP 工具在动态模式（`--workspace-routing` 或 `FOCAL_MEM_WORKSPACE_ROUTING=1`）下都要求传入项目绝对根目录 `workspace_path`，固定模式可省略。动态模式下，工具路由到 `<workspace_path>/.focal/focal.db`，仅写入类操作（`memory_commit` / `memory_ingest`）在校验通过后懒建项目数据库。

`memory_bootstrap` 和 `memory_export_snapshot` 可按次传入正整数 `max_chars`，默认 8000。这个预算用于记忆条目，JSON 和 Markdown 的格式开销另计。只读调用保留旧库的原有结构。MCP 可写工具在打开旧库时按需升级。

`pointer_hydrate` 可按次传入正整数 `max_lines` 和 `max_chars`，默认 200 行、12000 字符。额度有限时优先返回指针正文，再填入上下文。命令行对应参数为 `--max-lines` 和 `--max-chars`。

---

## 可选：为 Dreamer 配置外部轻量模型

未配置任何 API Key 时，`Dreamer` 会自动走本地规则提取、去重防误伤、热度降级与指针体检。若需启用小模型深度语义归纳与冲突嗅探，可按需配置环境变量：

- **OpenAI 兼容端点**：
  ```bash
  export FOCAL_LLM_PROVIDER=openai
  export FOCAL_LLM_API_KEY="your-api-key"
  export FOCAL_LLM_BASE_URL="https://api.openai.com/v1"
  export FOCAL_LLM_MODEL="gpt-4o-mini"
  ```
- **Google Gemini 原生 REST 端点**：
  ```bash
  export FOCAL_LLM_PROVIDER=gemini
  export GEMINI_API_KEY="your-gemini-key"
  export FOCAL_LLM_MODEL="gemini-2.5-flash"
  ```

---

## 运行全量测试

```bash
uv run pytest -v
```

## 开源协议

本项目基于 MIT License 开源，详见 [LICENSE](LICENSE)。
