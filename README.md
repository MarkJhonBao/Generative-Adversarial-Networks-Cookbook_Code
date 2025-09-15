# Generative Adversarial Networks (GANs) Cookbook 🎨

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)

## 📖 什么是GAN？

生成对抗网络（Generative Adversarial Networks, GANs）是由Ian Goodfellow在2014年提出的一种深度学习架构。GAN通过让两个神经网络相互博弈的方式来生成新的、与训练数据相似的数据。

### 核心概念

GAN由两个关键组件组成：

1. **生成器（Generator）** 🎭
   - 接收随机噪声作为输入
   - 学习生成与真实数据相似的假数据
   - 目标：欺骗判别器，让其无法区分生成的数据和真实数据

2. **判别器（Discriminator）** 🔍
   - 接收真实数据或生成数据作为输入
   - 学习区分真实数据和生成的假数据
   - 目标：准确识别数据是真实的还是生成的

### 对抗训练过程

```
随机噪声 → [生成器] → 生成图像 → [判别器] → 真/假判断
                                ↑
                           真实图像
```

这个过程类似于：
- 🎨 **生成器**：一个试图制作假币的伪造者
- 👮 **判别器**：一个试图识别假币的警察
- 两者在对抗中不断提升各自的能力

## 🚀 仓库内容

本仓库包含《Generative Adversarial Networks Cookbook》一书的完整代码实现，涵盖从基础到高级的各种GAN架构。

### 章节概览

| 章节 | 内容 | 关键技术 |
|------|------|----------|
| Ch 2 | GAN基础实现 | Vanilla GAN, 损失函数设计 |
| Ch 3 | DCGAN深度卷积GAN | 卷积层, BatchNorm, 架构设计 |
| Ch 4 | 条件GAN (cGAN) | 标签条件生成, 可控生成 |
| Ch 5 | CycleGAN | 图像风格迁移, 循环一致性 |
| Ch 6 | Progressive GAN | 渐进式训练, 高分辨率生成 |
| Ch 7 | StyleGAN | 风格控制, 解耦表示学习 |
| Ch 8 | 应用案例 | 图像修复, 超分辨率, 文本生成图像 |

## 💻 环境要求

基于提供的配置表，运行本项目需要：

### 硬件要求
- **GPU**: NVIDIA显卡（建议10系列或20系列及以上，支持CUDA）
- **内存**: 16-32GB RAM
- **处理器**: Intel处理器

### 软件要求
- **操作系统**: Ubuntu Linux 16.04+
- **CUDA驱动**: 387或更高版本
- **Docker**: nvidia-docker-2（用于容器化部署）

### Python依赖
```bash
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
matplotlib>=3.3.0
pillow>=8.0.0
tensorboard>=2.4.0
```

## 🛠️ 安装指南

### 1. 克隆仓库
```bash
git clone https://github.com/MarkJhonBao/Generative-Adversarial-Networks-Cookbook_Code.git
cd Generative-Adversarial-Networks-Cookbook
```

### 2. 创建虚拟环境
```bash
python -m venv gan_env
source gan_env/bin/activate  # Linux/Mac
# 或
gan_env\Scripts\activate  # Windows
```

### 3. 安装依赖
```bash
pip install -r requirements.txt
```

### 4. 验证CUDA安装
```python
import torch
print(torch.cuda.is_available())  # 应输出 True
print(torch.cuda.get_device_name(0))  # 显示GPU名称
```

## 📚 使用示例

### 训练基础GAN
```python
from ch2_vanilla_gan import VanillaGAN

# 初始化模型
gan = VanillaGAN(
    latent_dim=100,
    img_shape=(1, 28, 28)
)

# 训练模型
gan.train(
    epochs=200,
    batch_size=64,
    sample_interval=400
)
```

### 生成新图像
```python
# 生成随机图像
generated_images = gan.generate(n_samples=16)

# 保存结果
gan.save_images(generated_images, 'output/generated.png')
```

## 🔬 GAN的主要变体

### 1. **DCGAN (Deep Convolutional GAN)**
- 使用卷积层替代全连接层
- 更稳定的训练过程
- 更高质量的图像生成

### 2. **Conditional GAN (cGAN)**
- 可控制生成内容的类别
- 应用：指定数字生成、特定风格生成

### 3. **CycleGAN**
- 无需配对数据的图像转换
- 应用：照片↔绘画、夏天↔冬天转换

### 4. **StyleGAN**
- 高质量人脸生成
- 精细的风格控制
- 解耦的潜在空间

### 5. **Pix2Pix**
- 成对图像转换
- 应用：草图→照片、黑白→彩色

## 🎯 常见应用场景

- **图像生成**: 人脸、艺术作品、动漫角色
- **图像编辑**: 修复、超分辨率、去噪
- **风格迁移**: 照片风格化、域适应
- **数据增强**: 生成训练数据、少样本学习
- **创意设计**: 服装设计、建筑设计、游戏素材

## ⚠️ 训练技巧与常见问题

### 训练技巧
1. **平衡G和D的训练**: 避免一方过强
2. **使用标签平滑**: 将1改为0.9，0改为0.1
3. **添加噪声**: 给判别器输入添加噪声
4. **特征匹配**: 匹配中间层特征而非最终输出
5. **谱归一化**: 稳定判别器训练

### 常见问题及解决方案

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| 模式崩塌 | 生成器只生成少数几种样本 | 使用mini-batch discrimination, unrolled GAN |
| 梯度消失 | 训练初期损失不下降 | 使用Wasserstein loss, 调整学习率 |
| 训练不稳定 | 损失剧烈波动 | 使用谱归一化, 梯度惩罚 |
| 生成质量差 | 图像模糊或有伪影 | 增加模型容量, 使用Progressive GAN |

## 📊 评估指标

- **Inception Score (IS)**: 评估生成图像的质量和多样性
- **Fréchet Inception Distance (FID)**: 比较真实和生成图像的特征分布
- **Precision & Recall**: 评估生成样本的质量和覆盖度
- **LPIPS**: 感知相似度度量

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 📝 许可证

本项目采用MIT许可证 - 查看[LICENSE](LICENSE)文件了解详情

## 🔗 相关资源

- [原始GAN论文](https://arxiv.org/abs/1406.2661)
- [GAN Lab - 交互式可视化](https://poloclub.github.io/ganlab/)
- [PyTorch GAN实现集合](https://github.com/eriklindernoren/PyTorch-GAN)
- [Awesome GANs](https://github.com/nightrome/really-awesome-gan)

## 📧 联系方式

如有问题或建议，请通过以下方式联系：
- 提交Issue
- Email: baoxf96@163.com

---

**注意**: 本项目仅用于学习和研究目的。在使用GAN技术时，请注意潜在的伦理问题，如深度伪造(Deepfake)等。

⭐ 如果这个项目对你有帮助，请给个Star支持一下！
