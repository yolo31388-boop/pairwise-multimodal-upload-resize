# pairwise-multimodal-upload-resize

## 领域

应用开发

## 主题

多模态上传压缩与分片续传

## 说明

尺寸按内容分块、上传按分片续传、方向按 EXIF 校正。

## 目录

- `ai/__init__.py`
- `ai/mmupload.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_mmupload.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。

## 实现（`ai/mmupload.py`）

仅依赖标准库，PIL/Pillow 惰性导入（缺失时几何/网络/进度类能力仍可用）。

六个修复点：

| 函数 | 修复的问题 | 关键设计 |
| --- | --- | --- |
| `mmu_content_split` | 长截图整体等比缩放导致文字不可读 | 逐行内容能量选低能量行切块；严格分区 + 独立 overlap 扩张；尾块过短调整边界而非无限合并；每块单独缩放 |
| `mmu_chunk_resume` | 超大图单次请求超时、重试从头开始 | 固定大小分片 + 每片 SHA-256；会话内指数重试，状态可原子落盘；带 state 续传只发未完成分片 |
| `mmu_exif_orient` | EXIF 方向未处理，图片横躺 | 支持 1–8 全部 orientation，transpose 校正并清除方向标签，支持路径/字节/PIL 与原地写回 |
| `mmu_progress_dedup` | 并发进度按总数算、重试导致回退 | 分片/图片 ID 去重，重复完成事件只计一次，失败不冲销，进度天然单调 |
| `mmu_temp_refcount` | 临时文件不清理、缓存膨胀 | 引用计数 acquire/release，归零即删；sweep 清理孤儿文件；删除被限制在临时根目录内 |
| `mmu_recoverable` | 失败处理不可恢复 | HTTP/异常分级（4xx 与参数错误致命，超时/5xx/429 可重试），确定性指数退避 |

生命周期：`build_mmupload` / `load_mmupload` / `validate_mmupload` /
`render_mmupload`（dict/json/markdown）/ `metrics_mmupload` / `audit_mmupload`
（哈希链，可检出篡改）/ `fallback_mmupload`（四级降级链）/
`determinism_mmupload`（规范 JSON 哈希比对）/ `replay_mmupload`（事件日志确定性重放）。

所有计划与状态均为可 JSON 序列化的普通对象；哈希统一 SHA-256，序列化统一排序键规范 JSON。

## 测试

- `tests/test_mmupload.py`：原有 15 个契约用例
- `tests/test_mmupload_functional.py`：37 个功能用例，覆盖六个修复点与完整生命周期，
  使用 `tmp_path` 生成的临时长截图/EXIF 图，不污染仓库

