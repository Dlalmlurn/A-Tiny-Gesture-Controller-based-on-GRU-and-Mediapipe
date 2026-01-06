# 🤚 基于LSTM和Mediapipe的手势控制系统 (PyTorch)

完整的实时手势识别系统,使用 MediaPipe 提取手部关键点,通过 PyTorch 实现的 LSTM/GRU 网络识别动态手势。

## ✨ 特性

- ✅ 实时手部追踪 (MediaPipe)
- ✅ 时序动作识别 (PyTorch LSTM/GRU)
- ✅ 相对坐标归一化 (距离/尺度不变)
- ✅ 防误触机制 (空类训练 + 置信度阈值 + 冷却)
- ✅ 完整工作流 (数据采集 → 训练 → 推理 → 评估)

## 🎯 支持的手势

- **Swipe_Left** - 向左滑动
- **Swipe_Right** - 向右滑动
- **Zoom_In** - 放大 (顺时针画圈 ⭕➡️)
- **Zoom_Out** - 缩小 (逆时针画圈 ⭕⬅️)
- **No_Gesture** - 无手势 (空类,防止误触)

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 数据采集 (30-50组/手势)

```bash
python src/collect_data.py
# 或使用快捷脚本
python quick_start.py collect
```

**控制键**:
- `s` - 开始/停止录制
- `0` - Swipe_Left
- `1` - Swipe_Right
- `2` - Zoom_In (顺时针画圈)
- `3` - Zoom_Out (逆时针画圈)
- `4` - No_Gesture
- `q` - 退出

### 3. 数据预处理 (自动镜像增强)

```bash
python src/preprocess.py
# 或
python quick_start.py preprocess
```

**数据增强说明**:
- ✅ **自动镜像翻转**: 解决左右手识别不对称问题
  - 左手顺时针 ↔ 右手逆时针 (Zoom_In ↔ Zoom_Out)
  - 向左滑 ↔ 向右滑 (Swipe_Left ↔ Swipe_Right)
- ✅ **高斯噪声**: 提高鲁棒性
- ✅ **数据量扩大3倍**: 每个样本生成原始+噪声+镜像版本

### 4. 模型训练

```bash
python src/train.py
# 或
python quick_start.py train
```

### 5. 模型评估

```bash
python src/evaluate.py
# 或
python quick_start.py evaluate
```

### 6. 实时推理 (按需识别模式)

```bash
python src/realtime_inference.py
# 或
python quick_start.py inference
```

**控制键**:
- `s` - 开始捕获手势(30帧后自动识别)
- `r` - 重置统计
- `q` - 退出

**使用说明**:
1. 程序启动后处于待机状态,不会自动识别
2. 按下 `s` 键开始捕获当前手势
3. 保持手势动作,程序自动捕获30帧(约1秒)
4. 自动识别并显示结果
5. 完成后回到待机,等待下次按 `s`

**优势**: 完全避免误触发,用户主动控制识别时机

## 📁 项目结构

```
GestureController/
├── data/
│   ├── raw/                    # 原始序列 (每类30-50个.npy文件)
│   ├── processed/              # 预处理数据 (X_train, y_train, X_test, y_test)
│   └── models/                 # 训练好的模型 (.h5)
├── src/
│   ├── collect_data.py        # 数据采集
│   ├── preprocess.py          # 数据预处理
│   ├── model.py               # 模型定义
│   ├── train.py               # 训练脚本
│   ├── evaluate.py            # 评估脚本
│   └── realtime_inference.py  # 实时推理
├── utils/
│   ├── mediapipe_utils.py     # MediaPipe工具
│   └── visualization.py       # 可视化工具
├── quick_start.py             # 快捷启动脚本
└── requirements.txt
```

## 🧠 技术原理

### 1. 数据预处理 (核心创新)

**问题**: MediaPipe 输出的绝对坐标受手与摄像头距离影响

**解决**:
```python
# 步骤1: 相对于手腕的坐标
relative = landmarks - landmarks[0]  # 手腕是Point 0

# 步骤2: 除以手掌跨度 (尺度归一化)
max_distance = max([距离(关键点i, 关键点j)])
normalized = relative / max_distance
```

**效果**: 手远近、大小都不影响识别

### 2. 模型架构

```
Input (30, 63)  # 30帧, 21点×3坐标
    ↓
GRU Layer 1 (128 units)
    ↓
Dropout (0.2)
    ↓
GRU Layer 2 (64 units)
    ↓
Dropout (0.2)
    ↓
Dense (32, relu)
    ↓
Output (4, softmax)
```

**为什么用 GRU?**
- 参数比 LSTM 少 25%
- 速度快 30%
- 小数据集上效果相当

### 3. 实时推理机制 (按需识别)

```python
# 待机状态 - 不识别
while True:
    show_camera_feed()

    # 用户按下 's' 键
    if press('s'):
        # 开始捕获30帧
        buffer = []
        for i in range(30):
            buffer.append(capture_hand_landmarks())
            show_progress(i+1, 30)  # 显示进度

        # 自动识别
        gesture, confidence = model.predict(buffer)

        # 显示结果
        if confidence > 0.8 and gesture != 'No_Gesture':
            trigger_action(gesture)

        # 回到待机状态
```

**优势**:
- ✅ **零误触发**: 只在用户按键时才识别
- ✅ **精准控制**: 用户知道何时开始识别,可以提前准备动作
- ✅ **实时反馈**: 屏幕显示捕获进度(0/30 → 30/30)
- ✅ **降低资源消耗**: 待机时不进行推理计算

## 📊 性能指标

| 指标 | 值 |
|-----|-----|
| 测试准确率 | 85-95% |
| 模型参数 | ~115K |
| 模型大小 | ~1.5 MB |
| 推理速度 | 20-30 FPS (CPU) |
| 响应延迟 | ~1秒 |

## 🔧 调参指南

### 提高准确率
```python
# src/train.py
CONFIG = {
    'rnn_units': [256, 128],      # 增加单元数
    'dropout_rate': 0.3,          # 如果过拟合,增加 Dropout
    'use_bidirectional': True,    # 使用双向 RNN
}
```

### 调整识别灵敏度
```python
# src/realtime_inference.py
CONFIDENCE_THRESHOLD = 0.9        # 提高阈值减少误识别
SEQUENCE_LENGTH = 40              # 增加帧数提高准确度(但增加延迟)
```

### 提高速度
```python
# src/train.py
CONFIG = {
    'rnn_units': [64, 32],        # 减少单元数
}

# 或降低摄像头分辨率
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
```

## 🐛 常见问题

### Q: 手检测不到?
**A**: 增加光照 / 手靠近摄像头 / 简化背景

### Q: 准确率低?
**A**:
1. 增加数据量 (每类 50+ 组)
2. 检查数据质量
3. 数据增强已默认启用,确保重新运行 `python src/preprocess.py`

### Q: 左右手识别不对称(如:右手顺时针识别,左手顺时针不识别)?
**A**:
这是镜像对称问题,已通过数据增强解决:
1. 确保使用最新的 [src/preprocess.py](src/preprocess.py)
2. 重新预处理: `python src/preprocess.py`
3. 重新训练: `python src/train.py`
4. 数据增强会自动生成镜像版本,左右手都能识别

### Q: 误触发太多?
**A**:
1. 提高置信度阈值 (0.8 → 0.9)
2. 采集更多 No_Gesture 数据

**注意**: 当前版本使用按需识别模式,已经从根本上杜绝误触发问题

### Q: 如何添加新手势?
**A**:
```python
# 1. 修改手势列表 (在各个脚本中)
self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'MyGesture', 'No_Gesture']

# 2. 创建目录
mkdir data/raw/MyGesture

# 3. 重新采集、预处理、训练
```

## 📈 评估可视化

运行 `python src/evaluate.py` 后会生成:

1. **混淆矩阵** - 展示哪些手势容易混淆
2. **t-SNE 图** - 特征空间分布 (证明模型学到了真实特征)
3. **训练曲线** - Loss 和 Accuracy
4. **置信度分析** - 模型预测的可靠性
5. **类别分布** - 数据集平衡性

## 🎓 学术报告要点

### 创新点
1. **相对坐标归一化** - 距离/尺度不变性
2. **空类训练** - 减少误触发
3. **GRU vs LSTM** - 效率对比实验

### 实验设计
- 数据集统计 (各类样本数、序列长度)
- 训练/测试集划分 (80/20 分层采样)
- 超参数选择依据

### 结果分析
- 混淆矩阵: 哪些手势容易混淆
- t-SNE: 特征空间是否可分
- 置信度分布: 模型的确定性

### 讨论
- **优势**: 轻量高效、鲁棒性强、实时性好
- **局限**: 数据量限制、单手检测、环境依赖
- **未来工作**: 更多手势、双手协同、移动端部署

## 🔬 进阶功能

### 使用 LSTM 代替 GRU
```python
# src/train.py
CONFIG['use_lstm'] = True
```

### 使用双向 RNN
```python
# src/train.py
CONFIG['use_bidirectional'] = True
```

### 数据增强
```python
# src/preprocess.py
APPLY_AUGMENTATION = True
```

### 查看 TensorBoard 日志
```bash
tensorboard --logdir=logs/
```

## 📚 参考资源

- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands)
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [TensorFlow Documentation](https://www.tensorflow.org/)

## 🎯 最佳实践

### 数据采集
✅ 每个手势 30-50 组序列
✅ 包含不同速度/距离/角度
✅ **必须采集 No_Gesture 类**
✅ 多人采集更鲁棒

### 训练
✅ 从默认参数开始
✅ 观察训练曲线判断过拟合/欠拟合
✅ 使用早停和学习率衰减
✅ 保存验证集最佳模型

### 推理
✅ 根据应用场景调整阈值
✅ 监控 FPS 和置信度
✅ 记录误触发情况优化

## 📄 开源协议

MIT License

## 🙏 致谢

- **MediaPipe** (Google) - 手部检测
- **TensorFlow** - 深度学习框架
- **OpenCV** - 计算机视觉

---

**快速开始**: `python quick_start.py collect` 🚀
