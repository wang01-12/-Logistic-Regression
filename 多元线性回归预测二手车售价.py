import numpy as np
from sklearn.linear_model import linaer_model
# 训练数据：车龄(年)、里程(万公里) → 售价(万元)
X = np.array([
    [1, 2],   # 车龄1年，里程2万
    [2, 3],   # 车龄2年，里程3万
    [3, 7],   # 车龄3年，里程5万
    [4, 5],   # 车龄4年，里程6万
    [5, 9],   # 车龄5年，里程8万
])
y = np.array([13.5, 12.0, 9.8, 9.6, 7.2,])  # 对应售价
# 建立模型并训练
model = LinearRegression()
model.fit(X, y)
# 预测：车龄3年，里程4万公里
prediction = model.predict([[3, 4]])
print(f"预测售价：{prediction[0]:.2f} 万元")
# 看看学到的权重
print(f"w0(截距) = {model.intercept_:.4f}")
print(f"w1(车龄) = {model.coef_[0]:.4f}")
print(f"w2(里程) = {model.coef_[1]:.4f}")

