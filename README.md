# 照片人物美颜 Demo

基于技术方案实现的 10 大美颜功能 Demo，使用 Python + InsightFace + OpenCV，Gradio Web UI。

## 功能模块

| 模块 | 实现方式 | 需要模型 |
|------|---------|---------|
| 美肤 | CLAHE + 色彩归一化 | ❌ |
| 磨皮 | 频域分离 + 引导滤波 | ❌ |
| 美白 | LAB gamma + 色彩迁移 | ❌ |
| 瘦脸 | MLS 形变 | ❌ |
| 瘦身 | 局部 MLS 形变 | ❌ |
| 大眼 | 径向缩放 MLS | ❌ |
| 瘦鼻 | 局部 MLS | ❌ |
| 丰唇 | 局部 MLS + 色彩叠加 | ❌ |
| 祛痘祛斑 | LaMa 修复网络 | ✅ (可选) |
| 美牙 | LAB 去黄 + 提亮 | ❌ |

## 快速开始

### 环境要求

- Python 3.9+
- 建议有 GPU（CPU 也能跑，较慢）

### 安装

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 运行

```bash
python app.py
```

浏览器打开 http://127.0.0.1:7860 即可使用。

## 使用说明

1. 上传一张包含人脸的照片
2. 系统自动检测人脸和关键点
3. 调整各模块参数（0~100 滑块）
4. 实时预览效果
5. 下载处理后的图片

## 项目结构

```
beauty-photo-demo/
├── app.py                  # Gradio 主入口
├── pipeline.py             # Pipeline 编排
├── modules/
│   ├── __init__.py
│   ├── face_detect.py      # 人脸检测 & 关键点
│   ├── face_segment.py     # 人脸语义分割
│   ├── skin_beautify.py    # 美肤
│   ├── skin_smooth.py      # 磨皮
│   ├── skin_whiten.py      # 美白
│   ├── face_slim.py        # 瘦脸
│   ├── body_slim.py        # 瘦身
│   ├── eye_enlarge.py      # 大眼
│   ├── nose_slim.py        # 瘦鼻
│   ├── lip_enhance.py      # 丰唇
│   ├── blemish_remove.py   # 祛痘祛斑
│   └── teeth_whiten.py     # 美牙
├── utils/
│   ├── __init__.py
│   ├── mls.py              # MLS 形变算法
│   └── image_utils.py      # 图像工具函数
├── models/                 # 模型文件目录（自动下载）
├── requirements.txt
└── README.md
```

## 技术栈

- **人脸检测 & 关键点**: InsightFace (2D106点)
- **语义分割**: BiSeNet V2 (face parsing)
- **图像处理**: OpenCV + NumPy
- **形变算法**: Moving Least Squares (MLS)
- **Web UI**: Gradio

## License

MIT
