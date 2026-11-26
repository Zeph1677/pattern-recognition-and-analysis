# COMP3710 Lab Demonstration 1 学习笔记

## 1. 项目概述

本实验的核心目标是：

- 学习 PyTorch 张量（tensor）基础操作
- 理解如何在张量上进行数值计算
- 使用 NumPy 和 PyTorch 生成 2D 图像
- 掌握图像处理中的基础函数：Gaussian、Sine、Cosine、Gabor
- 掌握分形几何中常见算法：Mandelbrot、Julia、Burning Ship
- 学习 GPU/CPU 设备管理与并行计算思维

本实验分为 3 个部分：

1. Task 1：Gaussian Function & Gabor Filter
2. Task 2：Mandelbrot and Julia Sets
3. Task 3：Custom Fractal（Burning Ship）

---

## 2. 先备知识：Python / NumPy / PyTorch / Matplotlib

### 2.1 Python 基础

Python 是本实验的主要编程语言，代码会大量使用：

- 变量与函数
- 循环（for）
- 条件判断（if）
- 列表、数组
- 路径操作（os）

### 2.2 NumPy 基础

NumPy 是 Python 中的科学计算库，常用于：

- 创建二维网格：`np.mgrid`
- 数组运算
- 处理矩阵与图像数据

示例：

```python
import numpy as np
X, Y = np.mgrid[-4:4:0.01, -4:4:0.01]
print(X.shape)
print(Y.shape)
```

`np.mgrid` 可以生成二维坐标网格，适合构造函数图像。

### 2.3 PyTorch 基础

PyTorch 是深度学习框架，也适合数值计算与并行计算。

关键概念：

- `torch.Tensor`：张量，类似 NumPy 数组，但支持 GPU
- `torch.device`：设备选择，如 CPU/GPU
- `torch.sin`, `torch.cos`, `torch.exp`：数学函数
- `torch.complex`：创建复数张量
- `.to(device)`：将张量移动到指定设备

示例：

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.sin(x)
print(y)
```

### 2.4 Matplotlib 基础

Matplotlib 用于绘图与可视化：

- `plt.imshow()`：显示二维矩阵
- `plt.colorbar()`：显示颜色条
- `plt.savefig()`：保存图像
- `plt.show()`：显示窗口

---

## 3. 常用软件环境与要求

建议安装：

```bash
pip install torch numpy matplotlib
```

如果使用 GPU，需确保显卡驱动与 CUDA 兼容；若没有 GPU，也可以使用 CPU。

---

## 4. Task 1：Gaussian Function & Gabor Filter

### 4.1 学习目标

本部分主要学习：

- 如何使用 `np.mgrid` 创建 2D 空间网格
- 如何将 NumPy 数组转成 PyTorch 张量
- 如何在 CPU/GPU 上运算
- 如何构建二维高斯函数
- 如何构建正弦/余弦平面
- 如何构建 Gabor 滤波器

### 4.2 关键数学知识

#### 4.2.1 2D Gaussian Function

高斯函数的一般形式：

$$
G(x, y) = e^{-\frac{x^2 + y^2}{2}}
$$

它的作用是：

- 在中心附近数值最大
- 越远离中心越小
- 具有平滑、低通滤波特性

#### 4.2.2 2D Sine / Cosine Function

$$
S(x, y) = \sin(k(x+y))
$$

$$
C(x, y) = \cos(k(x+y))
$$

其中：

- $k$ 是频率参数，控制条纹密度
- 这里的 $(x + y)$ 会让函数在空间中形成交错条纹

#### 4.2.3 Gabor Filter

Gabor 滤波器本质上是：

$$
Gabor(x, y) = Gaussian(x, y) \times Sine(x, y)
$$

或：

$$
Gabor(x, y) = G(x,y) \times e^{i(kx + \phi)}
$$

它常用于：

- 图像处理
- 边缘检测
- 纹理分析
- 生物视觉研究（人眼 receptive field）

### 4.3 step-by-step 代码讲解

#### 第一步：创建坐标网格

```python
import numpy as np
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]
```

这里生成了一个 2D 网格，覆盖区间：

- x ∈ [-4, 4]
- y ∈ [-4, 4]
- 间隔为 0.01

这样可以作为函数的输入坐标。

#### 第二步：转为 PyTorch 张量

```python
import torch
x = torch.Tensor(X)
y = torch.Tensor(Y)
```

这里将 NumPy 数组转换为 PyTorch 张量，后续可以在 PyTorch 中做数学运算。

#### 第三步：设置设备

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = x.to(device)
y = y.to(device)
```

如果 GPU 可用，会自动使用 GPU；否则使用 CPU。

#### 第四步：计算 Gaussian

```python
gaussian = torch.exp(-(x**2 + y**2) / 2.0)
```

这里的矩阵值代表在每个坐标上的高斯强度。

#### 第五步：绘制 Gaussian

```python
import matplotlib.pyplot as plt
plt.imshow(gaussian.cpu().numpy(), cmap='viridis')
plt.colorbar(label='Intensity')
plt.title('2D Gaussian Function')
plt.show()
```

说明：

- `cpu().numpy()` 用于把张量转回 NumPy 数组给 Matplotlib
- `cmap='viridis'` 提供颜色映射

#### 第六步：计算 2D Sine 与 Cosine

```python
frequency = 5.0
sine_function = torch.sin(frequency * (x + y))
cosine_function = torch.cos(frequency * (x + y))
```

这会生成交错条纹图像。

#### 第七步：Gabor Filter

```python
gabor_filter = gaussian * sine_function
```

即：

- 先生成高斯平面
- 再生成正弦调制平面
- 两者相乘得到 Gabor 图案

### 4.4 Task 1 完整代码示例

```python
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]

x = torch.Tensor(X).to(device)
y = torch.Tensor(Y).to(device)

gaussian = torch.exp(-(x**2 + y**2) / 2.0)

plt.figure(figsize=(8, 6))
plt.imshow(gaussian.cpu().numpy(), cmap='viridis')
plt.title('2D Gaussian Function')
plt.colorbar(label='Intensity')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'gaussian.png'), dpi=100, bbox_inches='tight')
plt.show()

frequency = 5.0
sine_function = torch.sin(frequency * (x + y))
cosine_function = torch.cos(frequency * (x + y))

gabor_filter = gaussian * sine_function

plt.figure(figsize=(8, 6))
plt.imshow(sine_function.cpu().numpy(), cmap='RdBu_r')
plt.title('2D Sine Function')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'sine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(cosine_function.cpu().numpy(), cmap='RdBu_r')
plt.title('2D Cosine Function')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'cosine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(gabor_filter.cpu().numpy(), cmap='RdBu_r')
plt.title('Gabor Filter')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'gabor_filter.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()
```

### 4.5 学习重点总结

- `np.mgrid` 用于构建二维坐标系
- `torch.Tensor` 与 `np.ndarray` 的转换是非常常见的
- `gaussian * sine` 是 Gabor 过滤器的核心思想
- 这种方法可以用于分析图像纹理特征和视觉特征提取

---

## 5. Task 2：Mandelbrot and Julia Sets

### 5.1 学习目标

本部分学习：

- 复数在计算中的表示
- Mandelbrot 集合的迭代定义
- Julia 集合的生成方法
- 如何用张量计算大规模复杂平面
- 如何对分形图像进行可视化

### 5.2 关键数学知识

#### 5.2.1 复数基础

复数形式：

$$
z = x + yi
$$

其中：

- $x$ 是实部
- $y$ 是虚部
- $i$ 是虚数单位

在 Python / PyTorch 中，可以表示为：

```python
z = torch.complex(real, imag)
```

#### 5.2.2 Mandelbrot Set

Mandelbrot 集定义为：

$$
z_{n+1} = z_n^2 + c
$$

其中：

- $z_0 = 0$
- $c$ 是复平面上的一个点

若迭代后 $|z_n|$ 一直保持在界内，则该点属于 Mandelbrot 集。

#### 5.2.3 Julia Set

Julia 集的定义也类似：

$$
z_{n+1} = z_n^2 + c
$$

但不同之处在于：

- 对 Mandelbrot 来说，$c$ 是每个点本身
- 对 Julia 来说，$c$ 是固定常数，$z_0$ 是各种初值

因此：

- Mandelbrot 是对所有复数点扫描
- Julia 是固定一个参数 $c$，观察初值函数的行为

### 5.3 step-by-step 代码讲解

#### 第一步：构造复平面网格

```python
Y, X = np.mgrid[-1.3:1.3:0.005, -2:1:0.005]
```

这里构造了一块二维复平面区域。

#### 第二步：转为复数张量

```python
x = torch.Tensor(X)
y = torch.Tensor(Y)
z = torch.complex(x, y)
zs = z.clone()
ns = torch.zeros_like(z)
```

- `z` 是复数平面上的初始值
- `zs` 保存每次迭代后的 $z$ 值
- `ns` 记录迭代次数

#### 第三步：迭代计算

```python
for i in range(200):
    zs_ = zs * zs + z
    not_diverged = torch.abs(zs_) < 4.0
    ns += not_diverged
    zs = zs_
```

这里的核心思想：

- 如果迭代后模长 $|z| < 4$，认为还没有发散
- 每一轮迭代，我们增加计数器
- 当模长超过阈值时，认为该点发散

### 5.4 Task 2 完整代码示例

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

# Complex plane grid
Y, X = np.mgrid[-1.3:1.3:0.005, -2:1:0.005]

x = torch.Tensor(X)
y = torch.Tensor(Y)
z = torch.complex(x, y)
zs = z.clone()
ns = torch.zeros_like(z)

z = z.to(device)
zs = zs.to(device)
ns = ns.to(device)

for i in range(200):
    zs_ = zs * zs + z
    not_diverged = torch.abs(zs_) < 4.0
    ns += not_diverged
    zs = zs_

def processFractal(a):
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([
        10 + 20 * np.cos(a_cyclic),
        30 + 50 * np.sin(a_cyclic),
        155 - 80 * np.cos(a_cyclic)
    ], 2)
    img[a == a.max()] = 0
    a = img
    a = np.uint8(np.clip(a, 0, 255))
    return a

plt.figure(figsize=(16, 10))
plt.imshow(processFractal(ns.cpu().numpy()))
plt.tight_layout(pad=0)
plt.show()
```

### 5.5 Julia Set 进阶理解

Julia 集常见参数例如：

- $c = -0.7 + 0.27015i$
- $c = -0.162 + 1.04i$

可以根据不同的 $c$ 值观察不同结构。

### 5.6 学习重点总结

- 复数是分形研究的核心
- Mandelbrot/Julia 本质上都是迭代函数系统
- 迭代次数与发散阈值决定了颜色与图像细节
- 这是并行计算最典型的应用之一：每个像素独立计算

---

## 6. Task 3：Custom Fractal（Burning Ship）

### 6.1 学习目标

本部分主要学习：

- 如何设计自己的分形公式
- 如何在 Mandelbrot 的基础上做变体
- 绝对值在分形中的作用
- 自定义图像的生成与分析方法

### 6.2 关键数学知识

Burning Ship 分形是 Mandelbrot 的变体，定义方式为：

$$
z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)^2 + c
$$

它与 Mandelbrot 的区别在于：

- 每次迭代都对实部和虚部分别取绝对值
- 这样会形成非常尖锐、燃烧式的轮廓

这也是为什么它常被称为 “Burning Ship” 火船分形。

### 6.3 step-by-step 代码讲解

#### 第一步：构造复数网格

```python
x = torch.linspace(x_min, x_max, int((x_max - x_min) / resolution) + 1)
y = torch.linspace(y_min, y_max, int((y_max - y_min) / resolution) + 1)
```

#### 第二步：创建复平面网格

```python
Y, X = torch.meshgrid(y, x)
```

#### 第三步：设置复数初值

```python
z = torch.complex(torch.zeros_like(X), torch.zeros_like(Y))
c = torch.complex(X, Y)
```

#### 第四步：迭代更新

```python
for i in range(max_iter):
    z = torch.complex(
        torch.abs(z.real) ** 2 - torch.abs(z.imag) ** 2,
        2 * torch.abs(z.real) * torch.abs(z.imag)
    ) + c
```

或者更直观地写为：

```python
z = (torch.complex(torch.abs(z.real), torch.abs(z.imag)) ** 2) + c
```

这里的重点在于：

- 对实部和虚部都取绝对值
- 再平方
- 再加上 c

### 6.4 Task 3 完整代码示例

```python
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)


def compute_burning_ship(x_min, x_max, y_min, y_max, resolution, max_iter=256):
    x = torch.linspace(x_min, x_max, int((x_max - x_min) / resolution) + 1, device=device)
    y = torch.linspace(y_min, y_max, int((y_max - y_min) / resolution) + 1, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    c = torch.complex(X, Y)
    z = torch.zeros_like(c)
    ns = torch.zeros_like(X, dtype=torch.float32)

    for i in range(max_iter):
        z = torch.complex(
            torch.abs(z.real),
            torch.abs(z.imag)
        )
        z = z * z + c
        escaped = torch.abs(z) > 2.0
        ns[escaped & (ns == 0)] = i + 1

    return ns


def process_fractal_enhanced(a, contrast=1.0):
    a = a.cpu().numpy().astype(np.float32)
    a = np.log(a + 1)
    a = a / (np.max(a) + 1e-8)
    a = np.clip(a * contrast, 0, 1)
    return a

ns_burning_ship = compute_burning_ship(
    x_min=-1.8,
    x_max=-1.7,
    y_min=-0.08,
    y_max=0.02,
    resolution=0.001,
    max_iter=256
)

image = process_fractal_enhanced(ns_burning_ship)

fig = plt.figure(figsize=(14, 10))
plt.imshow(image, cmap='hot')
plt.title('Burning Ship Fractal')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'burning_ship.png'), dpi=100, bbox_inches='tight')
plt.show()
```

### 6.5 分形维度分析（扩展知识）

分形维度用于描述图形的复杂程度。常见方法包括：

- Box-counting（盒计数法）
- Hausdorff dimension（豪斯多夫维）
- 近似维数估计

在本课程中，常见的思路是：

1. 把图像分成不同大小的盒子
2. 统计包含图形的盒子数量
3. 计算数量随盒子大小变化的规律
4. 估计维数

### 6.6 学习重点总结

- 自定义分形的核心是“设计迭代公式”
- Burning Ship 是 Mandelbrot 的一个变体
- 绝对值操作会打破对称性，产生独特图案
- 分形是典型的非线性、复杂系统表现

---

## 7. 三个任务的关联关系

这三个任务之间并不是孤立的，而是相互关联的：

### 7.1 Task 1：基础准备阶段

- 张量操作
- 2D 空间构造
- 数学函数可视化
- GPU/CPU 移动

### 7.2 Task 2：进入复杂系统

- 复数计算
- 迭代更新
- 分形绘制
- 像素级并行计算

### 7.3 Task 3：扩展创新

- 自定义分形设计
- 变体思维
- 数学建模
- 图像分析与复杂性理解

整体上来看，实验从：

“数学函数 → 复杂平面 → 自定义分形”

逐步上升，形成了完整的学习链条。

---

## 8. 关键代码思路总结

### 8.1 GPU / CPU 设备管理

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

作用：

- 把张量转到 GPU 进行并行计算
- 提升大规模数组处理速度

### 8.2 三维或二维网格构建

```python
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]
```

作用：

- 生成空间采样点
- 构造二维函数图像

### 8.3 迭代循环

```python
for i in range(200):
    zs_ = zs * zs + z
    not_diverged = torch.abs(zs_) < 4.0
    ns += not_diverged
    zs = zs_
```

作用：

- 它是分形计算的核心
- 每一次都更新每个像素的状态
- 最终决定它是否发散

### 8.4 可视化

```python
plt.imshow(arr, cmap='RdBu_r')
plt.colorbar()
plt.show()
```

作用：

- 把复杂数值转化为图像
- 让抽象数学变得直观

---

## 9. 常见问题与调试建议

### 9.1 为什么会报 `torch.complex` 不支持？

这通常发生在较老版本的 PyTorch 中。可以先确认版本：

```python
import torch
print(torch.__version__)
```

一般 PyTorch 1.7+ 支持复数运算，建议使用较新版本。

### 9.2 为什么 Jupyter / Python 窗口直接闪退？

可能原因：

- 代码中 `plt.show()` 后没有等待
- 图像过大导致资源问题
- 计算量过大导致内存不足

建议：

- 先小区域测试
- 先降低分辨率
- 逐步运行每个模块

### 9.3 为什么分形图像看起来不对？

常见原因：

- 迭代次数过少
- 分辨率过低
- 颜色映射不合适
- 发散阈值设置不合理

---

## 10. 本实验的学习价值

本实验的意义不止于“画几个图”，而在于：

1. 训练数值计算思维
2. 让学生理解张量与数组的关系
3. 体会 GPU 并行计算的价值
4. 理解复杂数学如何转化为图像
5. 感受分形几何的美学与非线性动力学

这是深度学习和科学计算入门非常好的实验之一。

---

## 11. 推荐的学习顺序

建议按下面顺序学习：

1. 先理解 `np.mgrid` 和 `torch.Tensor`
2. 再看 Gaussian 和 Sine/Cosine
3. 理解 Gabor filter 的意义
4. 然后学习复数和 Mandelbrot
5. 最后学习 Burning Ship 自定义分形

这样能更容易建立完整认知。

---

## 12. 可直接复制的完整学习版代码（Task 1 + Task 2 + Task 3）

下面给出一个更完整的整合版本，适合学习和调试：

```python
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

plot_dir = os.path.join(os.path.dirname(__file__), 'Plot')
os.makedirs(plot_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

# =================== Task 1 ===================
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]
x = torch.Tensor(X).to(device)
y = torch.Tensor(Y).to(device)

gaussian = torch.exp(-(x**2 + y**2) / 2.0)

plt.figure(figsize=(8, 6))
plt.imshow(gaussian.cpu().numpy(), cmap='viridis')
plt.title('2D Gaussian Function')
plt.colorbar(label='Intensity')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'gaussian.png'), dpi=100, bbox_inches='tight')
plt.show()

frequency = 5.0
sine_function = torch.sin(frequency * (x + y))
cosine_function = torch.cos(frequency * (x + y))
gabor_filter = gaussian * sine_function

plt.figure(figsize=(8, 6))
plt.imshow(sine_function.cpu().numpy(), cmap='RdBu_r')
plt.title('2D Sine Function')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'sine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(cosine_function.cpu().numpy(), cmap='RdBu_r')
plt.title('2D Cosine Function')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'cosine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(gabor_filter.cpu().numpy(), cmap='RdBu_r')
plt.title('Gabor Filter')
plt.colorbar(label='Amplitude')
plt.savefig(os.path.join(plot_dir, 'gabor_filter.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

# =================== Task 2 ===================
Y, X = np.mgrid[-1.3:1.3:0.005, -2:1:0.005]
x = torch.Tensor(X)
y = torch.Tensor(Y)
z = torch.complex(x, y)
zs = z.clone()
ns = torch.zeros_like(z)

z = z.to(device)
zs = zs.to(device)
ns = ns.to(device)

for i in range(200):
    zs_ = zs * zs + z
    not_diverged = torch.abs(zs_) < 4.0
    ns += not_diverged
    zs = zs_

def processFractal(a):
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([
        10 + 20 * np.cos(a_cyclic),
        30 + 50 * np.sin(a_cyclic),
        155 - 80 * np.cos(a_cyclic)
    ], 2)
    img[a == a.max()] = 0
    a = img
    a = np.uint8(np.clip(a, 0, 255))
    return a

plt.figure(figsize=(16, 10))
plt.imshow(processFractal(ns.cpu().numpy()))
plt.tight_layout(pad=0)
plt.show()

# =================== Task 3 ===================
def compute_burning_ship(x_min, x_max, y_min, y_max, resolution, max_iter=256):
    x = torch.linspace(x_min, x_max, int((x_max - x_min) / resolution) + 1, device=device)
    y = torch.linspace(y_min, y_max, int((y_max - y_min) / resolution) + 1, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    c = torch.complex(X, Y)
    z = torch.zeros_like(c)
    ns = torch.zeros_like(X, dtype=torch.float32)

    for i in range(max_iter):
        z = torch.complex(torch.abs(z.real), torch.abs(z.imag))
        z = z * z + c
        escaped = torch.abs(z) > 2.0
        ns[escaped & (ns == 0)] = i + 1

    return ns


def process_fractal_enhanced(a, contrast=1.0):
    a = a.cpu().numpy().astype(np.float32)
    a = np.log(a + 1)
    a = a / (np.max(a) + 1e-8)
    a = np.clip(a * contrast, 0, 1)
    return a

ns_burning_ship = compute_burning_ship(
    x_min=-1.8,
    x_max=-1.7,
    y_min=-0.08,
    y_max=0.02,
    resolution=0.001,
    max_iter=256
)

image = process_fractal_enhanced(ns_burning_ship)

plt.figure(figsize=(14, 10))
plt.imshow(image, cmap='hot')
plt.title('Burning Ship Fractal')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'burning_ship.png'), dpi=100, bbox_inches='tight')
plt.show()
```

---

## 13. 总结

本实验围绕以下几个核心展开：

- 数值计算
- Tensor 操作
- 几何/函数绘制
- 复数迭代
- 分形生成
- 图像可视化

如果你认真理解这三个任务，就已经具备：

- Python + PyTorch 初级计算能力
- 数学建模能力
- 视觉化处理能力
- 分形几何基础认识

这对于后续深度学习、图像处理、数值模拟都非常有帮助。

---

如果你愿意，我还可以继续为你补一份：

1. “课题报告版 Markdown”——更适合提交作业
2. “课堂讲义版”——更偏教学讲解
3. “最终版作业模板”——按评审标准写成完整报告
4. “每个 Task 的逐行注释版代码”——适合直接学习代码

你要的话，我可以继续直接生成其中一种版本。
