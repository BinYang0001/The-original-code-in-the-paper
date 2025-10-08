import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os
from datetime import datetime
np.random.seed(2)


# 0. 文件路径 & 参数
file_path = r"C:\Users\admin\Desktop\date1234.xlsx"  # Excel 文件路径
group_names = ["G1", "G2", "G3", "G4"]             # 四组

# 创建一个新的输出文件夹，防止覆盖
base_output_dir = r"C:\Users\admin\Documents"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(base_output_dir, f"Analysis_{timestamp}")
os.makedirs(output_dir, exist_ok=True)

xls = pd.ExcelFile(file_path)
print("Excel 文件中的 sheet 名字：", xls.sheet_names)

N_samples = 10000                                  # 蒙特卡洛采样次数
t_obs = np.array([0,1,2,3,6,9,13], dtype=float)   # 原始龄期
t_plot = np.linspace(0, 200, 500)                  # 绘图用龄期
colors = ['b','g','r','m']                        # 颜色列表

# 1. 自动读取 Excel 数据
if len(xls.sheet_names) != 4:
    raise ValueError(f"Excel 中 Sheet 数量不为 4, 当前有 {len(xls.sheet_names)} 个 Sheet")

group_data_list = {}
for idx, group in enumerate(group_names):
    sheet_name = xls.sheet_names[idx]
    df = pd.read_excel(file_path, sheet_name=sheet_name, skiprows=0, dtype=float)
    arr = df.values
    # 拆分每 3 列为一个龄期
    data = np.array([arr[:, i*3:(i+1)*3] for i in range(7)])
    data = np.transpose(data, (1,0,2))
    group_data_list[group] = data

print("四组数据已成功读取:")
for g, d in group_data_list.items():
    print(f"{g} 数据形状: {d.shape}")

# 2. 熵权法计算 D(t)
def entropy_weight_D(values):
    m, n = values.shape
    X = values / values[:, [0]]  # 标准化
    P = X / X.sum(axis=0, keepdims=True)
    e_j = -np.sum(P * np.log(P + 1e-12), axis=1) / np.log(n)
    d_j = 1 - e_j
    q_j = d_j / d_j.sum()
    D = q_j @ X
    D[0] = 1.0
    return D, q_j

# 3. 蒙特卡洛计算 D 样本 & 权重
D_samples_dict = {}
weights_dict = {}

for group, data in group_data_list.items():
    D_samples = []
    weight_samples = []
    m_indicators, n_ages, n_repeats = data.shape
    for _ in range(N_samples):
        sample = np.array([[np.random.choice(data[i, j, :]) for j in range(n_ages)] for i in range(m_indicators)])
        D, q_j = entropy_weight_D(sample)
        D_samples.append(D)
        weight_samples.append(q_j)
    D_samples_dict[group] = np.array(D_samples)
    weights_dict[group] = np.array(weight_samples)

# 4. 汇总均值 + 95% CI + D 分布图
summary_all = {}
weights_all = {}
for group, D_samples in D_samples_dict.items():
    mean_D = D_samples.mean(axis=0)
    ci_lower = np.percentile(D_samples, 2.5, axis=0)
    ci_upper = np.percentile(D_samples, 97.5, axis=0)

    # 保存 D_summary
    summary_df = pd.DataFrame({
        "Age": np.arange(1, 8),
        "Mean_D": mean_D,
        "CI_2.5%": ci_lower,
        "CI_97.5%": ci_upper
    })
    summary_df.to_excel(f"{output_dir}/D_summary_{group}.xlsx", index=False)
    summary_all[group] = summary_df

    # 保存 D_samples
    D_samples_df = pd.DataFrame(D_samples, columns=[f"Age_{i+1}" for i in range(7)])
    D_samples_df.to_excel(f"{output_dir}/D_samples_{group}.xlsx", index=False)

    # 保存权重
    mean_weights = weights_dict[group].mean(axis=0)
    ci_lower_w = np.percentile(weights_dict[group], 2.5, axis=0)
    ci_upper_w = np.percentile(weights_dict[group], 97.5, axis=0)
    weights_df = pd.DataFrame({
        "Indicator": [f"指标{i+1}" for i in range(len(mean_weights))],
        "Mean_weight": mean_weights,
        "CI_2.5%": ci_lower_w,
        "CI_97.5%": ci_upper_w
    })
    weights_df.to_excel(f"{output_dir}/Weights_{group}.xlsx", index=False)
    weights_all[group] = weights_df

    # D 分布图
    for j in range(7):
        plt.figure(figsize=(8,6))
        plt.hist(D_samples[:, j], bins=50, density=True, alpha=0.6, color='skyblue', edgecolor='k')
        plt.axvline(mean_D[j], color='red', linestyle='--', label=f"均值={mean_D[j]:.3f}")
        plt.axvline(ci_lower[j], color='green', linestyle='--', label=f"2.5%={ci_lower[j]:.3f}")
        plt.axvline(ci_upper[j], color='orange', linestyle='--', label=f"97.5%={ci_upper[j]:.3f}")
        plt.title(f"{group} 龄期 {j+1} 的 D 概率分布")
        plt.xlabel("D 值")
        plt.ylabel("概率密度")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{output_dir}/D_dist_{group}_age{j+1}.png", dpi=300, bbox_inches='tight')
        plt.close()

# 5. Weibull 拟合函数
def weibull_pdf(t, a, beta, eta, gamma):
    t_adj = np.maximum(t - gamma, 0)
    return a * (beta / eta) * (t_adj / eta)**(beta - 1) * np.exp(-(t_adj / eta)**beta)

def weibull_cdf(t, beta, eta, gamma):
    t_adj = np.maximum(t - gamma, 0)
    return 1 - np.exp(-(t_adj / eta)**beta)

def weibull_hazard(t, beta, eta, gamma):
    t_adj = np.maximum(t - gamma, 0)
    f_t = (beta/eta) * (t_adj/eta)**(beta-1) * np.exp(-(t_adj/eta)**beta)
    R_t = np.exp(-(t_adj/eta)**beta)
    return np.divide(f_t, R_t, out=np.zeros_like(f_t), where=R_t>0)

# 6. Weibull 拟合 + Monte Carlo 置信区间 + 输出拟合曲线数据、R²、公式
p0 = [1.0, 1.5, 28.0, 0.0]
lower_bounds = [0, 0, 0, -np.inf]
upper_bounds = [np.inf, np.inf, np.inf, np.min(t_obs)]

F_all, R_all, L_all = {}, {}, {}
F_CI_all, R_CI_all, L_CI_all = {}, {}, {}
weibull_params = {}

for idx, (group, D_samples) in enumerate(D_samples_dict.items()):
    mean_D = D_samples.mean(axis=0)
    ci_lower = np.percentile(D_samples, 2.5, axis=0)
    ci_upper = np.percentile(D_samples, 97.5, axis=0)

    popt, _ = curve_fit(weibull_pdf, t_obs, mean_D, p0=p0, bounds=(lower_bounds, upper_bounds), maxfev=10000)
    weibull_params[group] = popt
    y_fit = weibull_pdf(t_plot, *popt)

    # 拟合 R²
    residuals = mean_D - weibull_pdf(t_obs, *popt)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((mean_D - np.mean(mean_D))**2)
    r2 = 1 - ss_res / ss_tot

    # 保存拟合曲线数据
    fit_df = pd.DataFrame({"t": t_plot, "Weibull_fit": y_fit})
    fit_df.to_excel(f"{output_dir}/Weibull_fit_curve_{group}.xlsx", index=False)

    # 保存拟合公式文本
    formula_text = f"D(t) = {popt[0]:.4f} * ({popt[1]:.4f}/{popt[2]:.4f}) * ((t - {popt[3]:.4f})/{popt[2]:.4f})^({popt[1]:.4f}-1) * exp(-((t - {popt[3]:.4f})/{popt[2]:.4f})^{popt[1]:.4f})"
    with open(f"{output_dir}/Weibull_fit_formula_{group}.txt", "w", encoding="utf-8") as f:
        f.write(f"Weibull拟合公式:\n{formula_text}\nR² = {r2:.4f}")

    # 绘制拟合曲线
    plt.figure(figsize=(10,7))
    plt.errorbar(t_obs, mean_D, yerr=[mean_D-ci_lower, ci_upper-mean_D],
                 fmt='o', color=colors[idx], capsize=4, label=f"{group} 数据 (95% CI)")
    plt.plot(t_plot, y_fit, '--', color=colors[idx], label=f"{group} Weibull拟合")
    plt.xlabel("时间 t")
    plt.ylabel("损伤度 D")
    plt.title(f"{group} D 的 Weibull 拟合曲线 (R²={r2:.4f})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/Weibull_fit_{group}.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Monte Carlo 置信区间
    n_samples = D_samples.shape[0]
    F_samples = np.zeros((n_samples, len(t_plot)))
    L_samples = np.zeros((n_samples, len(t_plot)))
    a0, beta0, eta0, gamma0 = popt
    for i in range(n_samples):
        beta_s = beta0 * np.random.normal(1, 0.05)
        eta_s  = eta0  * np.random.normal(1, 0.05)
        gamma_s = gamma0
        F_samples[i] = weibull_cdf(t_plot, beta=beta_s, eta=eta_s, gamma=gamma_s)
        L_samples[i] = weibull_hazard(t_plot, beta=beta_s, eta=eta_s, gamma=gamma_s)

    F_mean = F_samples.mean(axis=0)
    F_lower = np.percentile(F_samples, 2.5, axis=0)
    F_upper = np.percentile(F_samples, 97.5, axis=0)

    R_samples = 1 - F_samples
    R_mean = R_samples.mean(axis=0)
    R_lower = np.percentile(R_samples, 2.5, axis=0)
    R_upper = np.percentile(R_samples, 97.5, axis=0)

    L_mean = L_samples.mean(axis=0)
    L_lower = np.percentile(L_samples, 2.5, axis=0)
    L_upper = np.percentile(L_samples, 97.5, axis=0)

    F_all[group] = pd.DataFrame({"t": t_plot, f"F_mean_{group}": F_mean})
    R_all[group] = pd.DataFrame({"t": t_plot, f"R_mean_{group}": R_mean})
    L_all[group] = pd.DataFrame({"t": t_plot, f"L_mean_{group}": L_mean})

    F_CI_all[group] = pd.DataFrame({"t": t_plot, f"F_lower_{group}": F_lower, f"F_upper_{group}": F_upper})
    R_CI_all[group] = pd.DataFrame({"t": t_plot, f"R_lower_{group}": R_lower, f"R_upper_{group}": R_upper})
    L_CI_all[group] = pd.DataFrame({"t": t_plot, f"L_lower_{group}": L_lower, f"L_upper_{group}": L_upper})

# 7. 四组 D 对比图
plt.figure(figsize=(12, 8))
for idx, (group, D_samples) in enumerate(D_samples_dict.items()):
    mean_D = D_samples.mean(axis=0)
    ci_lower = np.percentile(D_samples, 2.5, axis=0)
    ci_upper = np.percentile(D_samples, 97.5, axis=0)
    popt = weibull_params[group]
    y_fit = weibull_pdf(t_plot, *popt)
    plt.errorbar(t_obs, mean_D, yerr=[mean_D-ci_lower, ci_upper-mean_D],
                 fmt='o', color=colors[idx], capsize=4, label=f"{group} 数据 (95% CI)")
    plt.plot(t_plot, y_fit, '--', color=colors[idx], label=f"{group} Weibull拟合")
plt.xlabel("时间 t")
plt.ylabel("损伤度 D")
plt.title("四组 D(t) 对比 (含95%置信区间与Weibull拟合曲线)")
plt.legend()
plt.grid(True)
plt.savefig(f"{output_dir}/D_all_groups_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

# 8. 四组 F/R/L 汇总图 + 保存含置信区间的图像
# F 汇总
plt.figure(figsize=(10,7))
for idx, group in enumerate(group_names):
    plt.plot(t_plot, F_all[group][f'F_mean_{group}'], color=colors[idx], label=f'{group} F_mean')
    plt.fill_between(t_plot,
                     F_CI_all[group][f'F_lower_{group}'],
                     F_CI_all[group][f'F_upper_{group}'],
                     color=colors[idx], alpha=0.2)
plt.xlabel("时间 t")
plt.ylabel("失效概率 F")
plt.title("四组 F(t) 汇总对比 (含 95% CI)")
plt.legend()
plt.grid(True)
plt.savefig(f"{output_dir}/F_all_groups_CI.png", dpi=300, bbox_inches='tight')
plt.close()

# R 汇总
plt.figure(figsize=(10,7))
for idx, group in enumerate(group_names):
    plt.plot(t_plot, R_all[group][f'R_mean_{group}'], color=colors[idx], label=f'{group} R_mean')
    plt.fill_between(t_plot,
                     R_CI_all[group][f'R_lower_{group}'],
                     R_CI_all[group][f'R_upper_{group}'],
                     color=colors[idx], alpha=0.2)
plt.xlabel("时间 t")
plt.ylabel("可靠度 R")
plt.title("四组 R(t) 汇总对比 (含 95% CI)")
plt.legend()
plt.grid(True)
plt.savefig(f"{output_dir}/R_all_groups_CI.png", dpi=300, bbox_inches='tight')
plt.close()

# L 汇总
plt.figure(figsize=(10,7))
for idx, group in enumerate(group_names):
    plt.plot(t_plot, L_all[group][f'L_mean_{group}'], color=colors[idx], label=f'{group} L_mean')
    plt.fill_between(t_plot,
                     L_CI_all[group][f'L_lower_{group}'],
                     L_CI_all[group][f'L_upper_{group}'],
                     color=colors[idx], alpha=0.2)
plt.xlabel("时间 t")
plt.ylabel("失效率 L")
plt.title("四组 L(t) 汇总对比 (含 95% CI)")
plt.legend()
plt.grid(True)
plt.savefig(f"{output_dir}/L_all_groups_CI.png", dpi=300, bbox_inches='tight')
plt.close()

# 9. 汇总写入 Excel
with pd.ExcelWriter(f"{output_dir}/All_Summary.xlsx") as writer:
    for group in group_names:
        summary_all[group].to_excel(writer, sheet_name=f"D_summary_{group}", index=False)
        weights_all[group].to_excel(writer, sheet_name=f"Weights_{group}", index=False)
        pd.DataFrame({
            "a": [weibull_params[group][0]],
            "beta": [weibull_params[group][1]],
            "eta": [weibull_params[group][2]],
            "gamma": [weibull_params[group][3]]
        }).to_excel(writer, sheet_name=f"Weibull_params_{group}", index=False)
        F_all[group].to_excel(writer, sheet_name=f"F_{group}", index=False)
        F_CI_all[group].to_excel(writer, sheet_name=f"F_CI_{group}", index=False)
        R_all[group].to_excel(writer, sheet_name=f"R_{group}", index=False)
        R_CI_all[group].to_excel(writer, sheet_name=f"R_CI_{group}", index=False)
        L_all[group].to_excel(writer, sheet_name=f"L_{group}", index=False)
        L_CI_all[group].to_excel(writer, sheet_name=f"L_CI_{group}", index=False)

print(f"✅ 所有 Excel 和图像已生成，保存在文件夹：{output_dir}")

# 10. 计算服役寿命 (F=0.9 对应的时间点)
service_life_results = []
for group in group_names:
    F_mean = F_all[group][f"F_mean_{group}"].values
    F_lower = F_CI_all[group][f"F_lower_{group}"].values
    F_upper = F_CI_all[group][f"F_upper_{group}"].values

    # 找到 F(t) >= 0.9 的第一个时间点
    t_mean = t_plot[np.argmax(F_mean >= 0.9)]
    t_lower = t_plot[np.argmax(F_lower >= 0.9)]
    t_upper = t_plot[np.argmax(F_upper >= 0.9)]

    service_life_results.append({
        "Group": group,
        "Service_life_mean": t_mean,
        "Service_life_CI_lower": t_lower,
        "Service_life_CI_upper": t_upper
    })

service_life_df = pd.DataFrame(service_life_results)

# 追加写入结果
with pd.ExcelWriter(f"{output_dir}/All_Summary.xlsx", mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
    service_life_df.to_excel(writer, sheet_name="Service_life_F=0.9", index=False)

print("✅ 已计算服役寿命 (F=0.9 对应的时间)，并写入 All_Summary.xlsx 的 'Service_life_F=0.9' sheet。")
