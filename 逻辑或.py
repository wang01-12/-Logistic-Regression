# -*- coding: utf-8 -*-
"""
练习2：异或（XOR）—— 线性不可分
数据：(0,0),(0,1),(1,0),(1,1)，标签依次为 0,1,1,0
要求：同练习1（训练20轮，记录每轮分错数，画曲线）。
思考：训练不出来。异或线性不可分，任何直线都分不开，
      错误数会来回震荡、降不到0——这是和练习1最大的不同。
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

# 让图中中文正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 准备数据
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])          # 异或：两个输入不同则输出1

# 2. 创建感知器（参数与练习1完全一致，便于对比）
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

# 左图：样本分布（对角同类，任何直线都分不开）
colors = np.where(y == 0, 'tab:blue', 'tab:orange')
markers = np.where(y == 0, 'o', '^')
for i in range(len(X)):
    axes[0].scatter(X[i, 0], X[i, 1], c=colors[i], marker=markers[i], s=120,
                    label=f'输出{0 if y[i]==0 else 1}' if i in (0, 3) else None)
axes[0].set_xlabel('x1'); axes[0].set_ylabel('x2')
axes[0].set_title('异或：任何直线都分不开')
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
print("思考：这次能训练出来吗？",
      "不能。异或线性不可分，错误数在1~2之间来回震荡、降不到0。")
print("曲线和练习1的不同：练习1错误数最终降到0并稳定；"
      "本例始终大于0、上下震荡，不收敛。")
