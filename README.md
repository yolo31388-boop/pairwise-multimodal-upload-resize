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
