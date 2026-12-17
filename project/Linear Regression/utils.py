import numpy as np
import matplotlib.pyplot as plt


def run_gradient_descent(X, y, mu, sigma, gradient_descent_fn, alpha=0.05):
    """运行梯度下降，打印标准化尺度与原始尺度下的最终参数。"""
    w_init = np.zeros(X.shape[1])
    b_init = 0.0

    w_final, b_final, J_history, w_history = gradient_descent_fn(X, y, w_init, b_init, alpha)

    # 还原回原始特征尺度（未标准化前）的 w 和 b
    w_orig = w_final / sigma
    b_orig = b_final - np.sum(w_final * mu / sigma)

    print(f"迭代次数: {len(J_history) - 1}")
    print(f"最终损失 J: {J_history[-1]:.4f}")
    print(f"标准化尺度 -> w = {w_final}, b = {b_final:.4f}")
    print(f"原始尺度   -> w_gdp = {w_orig[0]:.4f}, w_metro = {w_orig[1]:.4f}, b = {b_orig:.4f}")

    return w_final, b_final, J_history, w_history


def plot_results(X, y, w_final, b_final, J_history, w_history, compute_cost_fn):
    """绘制损失变化曲线，以及固定最优 b 时的 (w1, w2) 等高线与梯度下降路线。"""
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 1. 损失函数随迭代次数的变化
    ax1.plot(J_history, linewidth=2)
    ax1.set_title("损失函数 J 随迭代次数的变化")
    ax1.set_xlabel("迭代次数")
    ax1.set_ylabel("损失 J(w, b)")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # 2. 固定 b = b_final，绘制 (w1, w2) 平面上的等高线和下降路线
    w1_vals = np.linspace(min(w_history[:, 0]) - 5, max(w_history[:, 0]) + 5, 100)
    w2_vals = np.linspace(min(w_history[:, 1]) - 5, max(w_history[:, 1]) + 5, 100)
    W1, W2 = np.meshgrid(w1_vals, w2_vals)
    Z = np.zeros_like(W1)
    for r in range(W1.shape[0]):
        for c in range(W1.shape[1]):
            Z[r, c] = compute_cost_fn(X, y, np.array([W1[r, c], W2[r, c]]), b_final)

    cs = ax2.contour(W1, W2, Z, levels=20, cmap="viridis")
    ax2.clabel(cs, inline=True, fontsize=8, fmt="%.0f")
    ax2.plot(w_history[:, 0], w_history[:, 1], "r.-", linewidth=1.5, markersize=3, label="梯度下降路线")
    ax2.scatter(w_history[0, 0], w_history[0, 1], color="blue", s=60, zorder=5, label="起点 (0, 0)")
    ax2.scatter(w_final[0], w_final[1], color="red", marker="*", s=150, zorder=5, label="最优点")
    ax2.set_title("等高线图与梯度下降路线 (固定最优 b)")
    ax2.set_xlabel("w1 (标准化 GDP 权重)")
    ax2.set_ylabel("w2 (标准化地铁密度权重)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


def plot_3d_plane(X, y, mu, sigma, w_final, b_final):
    """在原始特征尺度下绘制各城市散点及最终拟合的三维平面。"""
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    # 还原原始特征与原始尺度参数
    X_orig = X * sigma + mu
    w_orig = w_final / sigma
    b_orig = b_final - np.sum(w_final * mu / sigma)

    gdp = X_orig[:, 0]
    metro = X_orig[:, 1]

    # 构建平面网格
    gdp_grid = np.linspace(gdp.min() - 1, gdp.max() + 1, 30)
    metro_grid = np.linspace(max(0, metro.min() - 0.05), metro.max() + 0.05, 30)
    G, M = np.meshgrid(gdp_grid, metro_grid)
    Z_pred = w_orig[0] * G + w_orig[1] * M + b_orig

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(G, M, Z_pred, alpha=0.45, cmap="viridis", edgecolor="none")
    ax.scatter(gdp, metro, y, color="red", s=50, label="实际城市数据")

    ax.set_title("人均 GDP、地铁线网密度与千人私家车保有量关系平面")
    ax.set_xlabel("人均 GDP (万元)")
    ax.set_ylabel("地铁线网密度 (km/km^2)")
    ax.set_zlabel("千人私家车保有量 (辆/千人)")
    ax.legend()
    plt.tight_layout()
    plt.show()

