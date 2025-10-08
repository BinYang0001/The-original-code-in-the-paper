import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def analyze_tiff_pixel_distribution(min_val, max_val, folder_path):
    """
    分析文件夹中所有TIFF图片的像素值分布（以10为单位）
    
    参数:
    min_val: 像素最小值
    max_val: 像素最大值
    folder_path: 包含TIFF图片的文件夹路径
    """
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        print(f"错误：文件夹 '{folder_path}' 不存在")
        return
    
    # 获取所有TIFF文件
    tiff_files = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.tiff', '.tif'))]
    
    if not tiff_files:
        print(f"在 '{folder_path}' 中没有找到TIFF图片")
        return
    
    print(f"找到 {len(tiff_files)} 张TIFF图片，开始分析像素分布 (范围: {min_val}-{max_val})...")
    
    # 创建区间边界 (以10为单位)
    bin_size = 10
    bins = np.arange(min_val, max_val + bin_size, bin_size)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_labels = [f"{int(bins[i])}-{int(bins[i+1])}" for i in range(len(bins)-1)]
    
    # 初始化像素分布统计
    pixel_distribution = np.zeros(len(bins) - 1, dtype=np.int64)
    total_pixels = 0
    
    # 遍历所有TIFF文件
    for i, filename in enumerate(tiff_files):
        try:
            # 打开图片
            img_path = os.path.join(folder_path, filename)
            img = Image.open(img_path)
            
            # 转换为numpy数组
            img_array = np.array(img).flatten()  # 展平为一维数组
            
            # 筛选在指定范围内的像素
            valid_pixels = img_array[(img_array >= min_val) & (img_array <= max_val)]
            
            # 统计像素分布
            hist, _ = np.histogram(valid_pixels, bins=bins)
            pixel_distribution += hist
            total_pixels += len(valid_pixels)
            
            # 每处理100张图片输出一次进度
            if (i + 1) % 100 == 0:
                print(f"已处理 {i+1}/{len(tiff_files)} 张图片")
                
        except Exception as e:
            print(f"处理图片 '{filename}' 时出错: {str(e)}")
    
    print(f"\n分析完成! 共处理 {len(tiff_files)} 张图片，总计 {total_pixels} 个像素")
    
    # 计算每个区间的像素占比
    pixel_percentage = (pixel_distribution / total_pixels) * 100
    
    # 输出最常见的5个区间
    print("\n最常见的5个像素区间:")
    sorted_indices = np.argsort(pixel_distribution)[::-1][:5]
    for idx in sorted_indices:
        print(f"区间 {bin_labels[idx]}: {pixel_distribution[idx]} 像素 ({pixel_percentage[idx]:.4f}%)")
    
    # 绘制柱状图
    plt.figure(figsize=(14, 8))
    
    # 绘制像素分布柱状图
    plt.bar(bin_centers, pixel_distribution, width=bin_size*0.8, 
            align='center', color='skyblue', edgecolor='black')
    
    # 设置图表标题和标签
    plt.title(f'TIFF图片像素分布 ({min_val}-{max_val}, 以{bin_size}为单位)', fontsize=16)
    plt.xlabel('像素值区间', fontsize=14)
    plt.ylabel('像素数量', fontsize=14)
    
    # 设置x轴刻度
    plt.xticks(bin_centers[::5], bin_labels[::5], rotation=45, fontsize=10)
    
    # 添加网格线
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    # 添加数据标签（只显示较大的柱）
    for i, count in enumerate(pixel_distribution):
        if count > total_pixels * 0.01:  # 只显示占比超过1%的柱
            plt.text(bin_centers[i], count, f"{count:,}", 
                     ha='center', va='bottom', fontsize=9, rotation=45)
    
    plt.tight_layout()
    
    # 保存结果到文件
    output_file = os.path.join(folder_path, "pixel_distribution.csv")
    with open(output_file, 'w') as f:
        f.write("区间,像素数量,占比(%)\n")
        for i in range(len(bin_labels)):
            f.write(f"{bin_labels[i]},{pixel_distribution[i]},{pixel_percentage[i]:.6f}\n")
    
    print(f"\n结果已保存到: {output_file}")
    
    # 保存图表
    plot_file = os.path.join(folder_path, "pixel_distribution.png")
    plt.savefig(plot_file, dpi=300)
    print(f"像素分布图已保存到: {plot_file}")
    
    # 显示图表
    plt.show()

if __name__ == "__main__":



    max_val = 15231
    min_val = 9750
    folder_path = r"C:\Users\Administrator\Desktop\qiepian"

    analyze_tiff_pixel_distribution(min_val, max_val, folder_path)
