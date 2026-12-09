# -*- coding: utf-8 -*-
"""
练习1：逻辑与（AND）—— 线性可分
数据：(0,0),(0,1),(1,0),(1,1)，标签依次为 0,0,0,1
要求：用 sklearn 的 Perceptron 训练20轮，记录每轮结束后分错的样本数，
      画出错误数随迭代轮数变化的曲线。
思考：感知器能训练出来吗？—— 能（线性可分），错误数会降到0并保持。
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

# 让图中中文正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 准备数据
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])          # 逻辑与：只有(1,1)输出1

# 2. 创建感知器（penalty=None 表示纯感知器，不做正则化；shuffle=False 固定样本顺序）
ppn = Perceptron(penalty=None, max_iter=1, tol=None, shuffle=False, random_state=0)

# 3. 训练20轮，记录每轮结束后分错的样本数
epochs = 20
errors = []
for epoch in range(1, epochs + 1):
    ppn.partial_fit(X, y, classes=np.array([0, 1]))  # 调用一次 = 训练一轮
    pred = ppn.predict(X)
    wrong = int(np.sum(pred != y))
    errors.append(wrong)
    print(f"第 {epoch:2d} 轮：分错 {wrong} 个样本")

# 4. 画图
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# 左图：样本分布（记者型 vs 三角型）
colors = np.where(y == 0, 'tab:blue', 'tab:orange')
markers = np.where(y == 0, 'o', '^')
for i in range(len(X)):
    axes[0].scatter(X[i, 0], X[i, 1], c=colors[i], marker=markers[i], s=120,
                    label=f'输出{0 if y[i]==0 else 1}' if i in (0, 3) else None)
axes[0].set_xlabel('x1'); axes[0].set_ylabel('x2')
axes[0].set_title('逻辑与：一条直线能分开')
axes[0].legend(); axes[0].grid(alpha=0.3)

# 右图：错误数随轮数变化曲线（题目要求）
axes[1].plot(range(1, epochs + 1), errors, marker='o', color='tab:red')
axes[1].set_xlabel('迭代轮数'); axes[1].set_ylabel('分错样本数')
axes[1].set_title('分错样本数随迭代轮数变化')
axes[1].set_xticks(range(1, epochs + 1, 2))
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 5. 结果汇总
print("\n最终权重 w =", ppn.coef_[0], " 偏置 b =", ppn.intercept_[0])
print("最终分错样本数：", errors[-1])
print("思考：感知器能训练出来吗？",
      "能。逻辑与线性可分，错误数降到0后保持不变。")
