# -*- coding: utf-8 -*-
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import face_recognition # For identity embeddings
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
import seaborn as sns 
from sklearn.manifold import TSNE 
from sklearn.cluster import KMeans 
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score 
import argparse
from collections import defaultdict
import gc # For memory management between models
import json # For saving detailed results
import random
from datetime import datetime
import psutil # For memory monitoring
import pandas as pd  # For data analysis and tables

# --- Matplotlib Configuration for Chinese Characters ---
try:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'PingFang SC', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"设置中文字体时出错: {e}. 图表中的中文可能无法正常显示。")

# --- Memory monitoring function ---
def get_memory_usage():
    """获取当前内存使用情况"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return memory_info.rss / 1024 / 1024  # Convert to MB

def print_memory_usage(stage=""):
    """打印当前内存使用情况"""
    memory_mb = get_memory_usage()
    print(f"内存使用 {stage}: {memory_mb:.1f} MB")

# --- Helper function for JSON serialization ---
def make_serializable(obj):
    """Converts numpy types to standard Python types for JSON serialization."""
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)): return int(obj)
    if isinstance(obj, (np.float_, np.float16, np.float32, np.float64)): return float(obj) if not np.isnan(obj) else None
    if isinstance(obj, (np.bool_)): return bool(obj)
    if isinstance(obj, (np.void)): return None
    if isinstance(obj, dict): return {str(k): make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [make_serializable(item) for item in obj]
    if hasattr(obj, 'isoformat'): return obj.isoformat()
    try: return str(obj)
    except Exception: return None

# --- 采样策略函数 ---
def sample_identities_and_images(dataset_path, max_identities=1000, max_images_per_identity=10):
    """
    采样策略：从大型数据集中采样部分身份和图片
    Args:
        dataset_path: 数据集路径
        max_identities: 最大采样身份数量
        max_images_per_identity: 每个身份最大采样图片数量
    Returns:
        sampled_data: {identity_id: [image_paths]}
    """
    try:
        all_identities = sorted([pid for pid in os.listdir(dataset_path) 
                               if os.path.isdir(os.path.join(dataset_path, pid))])
    except FileNotFoundError:
        print(f"错误: 找不到数据集路径 {dataset_path}")
        return {}
    
    if not all_identities:
        print(f"警告: 目录 {dataset_path} 为空")
        return {}
    
    # 随机采样身份
    if len(all_identities) > max_identities:
        sampled_identities = random.sample(all_identities, max_identities)
        print(f"从 {len(all_identities)} 个身份中采样了 {max_identities} 个")
    else:
        sampled_identities = all_identities
        print(f"使用全部 {len(all_identities)} 个身份")
    
    sampled_data = {}
    total_images = 0
    
    for identity_id in sampled_identities:
        identity_dir = os.path.join(dataset_path, identity_id)
        try:
            img_files = sorted([f for f in os.listdir(identity_dir) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        except OSError:
            continue
            
        if img_files:
            # 随机采样该身份的图片
            if len(img_files) > max_images_per_identity:
                sampled_images = random.sample(img_files, max_images_per_identity)
            else:
                sampled_images = img_files
            
            sampled_data[identity_id] = [os.path.join(identity_dir, img) for img in sampled_images]
            total_images += len(sampled_images)
    
    print(f"总计采样: {len(sampled_data)} 个身份, {total_images} 张图片")
    return sampled_data

# --- 批量处理人脸嵌入 ---
def extract_face_embeddings_batch(sampled_data, batch_size=32):
    """
    批量提取人脸嵌入，优化内存使用
    """
    all_embeddings = []
    all_labels = []
    identity_embeddings = defaultdict(list)
    
    print("开始批量提取人脸嵌入...")
    
    # 准备所有图片路径和标签
    all_image_paths = []
    all_image_labels = []
    
    for identity_id, image_paths in sampled_data.items():
        for img_path in image_paths:
            all_image_paths.append(img_path)
            all_image_labels.append(identity_id)
    
    print(f"准备处理 {len(all_image_paths)} 张图片")
    
    # 批量处理
    successful_extractions = 0
    failed_extractions = 0
    
    for i in tqdm(range(0, len(all_image_paths), batch_size), 
                  desc="提取人脸嵌入", ncols=100):
        batch_paths = all_image_paths[i:i+batch_size]
        batch_labels = all_image_labels[i:i+batch_size]
        
        for img_path, label in zip(batch_paths, batch_labels):
            try:
                image_loaded = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image_loaded)
                
                if len(encodings) > 0:
                    embedding = encodings[0]
                    all_embeddings.append(embedding)
                    all_labels.append(label)
                    identity_embeddings[label].append(embedding)
                    successful_extractions += 1
                else:
                    failed_extractions += 1
                    
            except Exception as e:
                failed_extractions += 1
                continue
        
        # 每处理一定数量的batch就清理一次内存
        if i % (batch_size * 10) == 0:
            gc.collect()
    
    print(f"嵌入提取完成: 成功 {successful_extractions}, 失败 {failed_extractions}")
    
    return np.array(all_embeddings), np.array(all_labels), dict(identity_embeddings)

# --- 分析大型人脸数据集 ---
def analyze_large_face_dataset(dataset_path, dataset_name, 
                              max_identities=1000, max_images_per_identity=10,
                              sample_size_for_analysis=5000):
    """
    分析大型人脸数据集质量
    """
    print(f"\n{'='*60}")
    print(f"开始分析数据集: {dataset_name}")
    print(f"数据集路径: {dataset_path}")
    print(f"{'='*60}")
    
    print_memory_usage("开始前")
    
    # 1. 采样数据
    print("\n--- 第1步: 数据采样 ---")
    sampled_data = sample_identities_and_images(
        dataset_path, max_identities, max_images_per_identity
    )
    
    if not sampled_data:
        print("数据采样失败，跳过此数据集")
        return None
    
    # 2. 提取嵌入
    print("\n--- 第2步: 提取人脸嵌入 ---")
    all_embeddings, all_labels, identity_embeddings = extract_face_embeddings_batch(sampled_data)
    
    if len(all_embeddings) == 0:
        print("未成功提取任何人脸嵌入，跳过此数据集")
        return None
    
    print_memory_usage("嵌入提取后")
    
    # 3. 计算质量指标
    print("\n--- 第3步: 计算质量指标 ---")
    results = calculate_quality_metrics(all_embeddings, all_labels, identity_embeddings, 
                                      sample_size_for_analysis)
    
    print_memory_usage("指标计算后")
    
    # 4. 生成可视化
    print("\n--- 第4步: 生成可视化 ---")
    embeddings_2d = None
    if len(all_embeddings) > 1:
        # 为可视化进一步采样
        viz_sample_size = min(2000, len(all_embeddings))
        if len(all_embeddings) > viz_sample_size:
            indices = np.random.choice(len(all_embeddings), viz_sample_size, replace=False)
            viz_embeddings = all_embeddings[indices]
            viz_labels = all_labels[indices]
        else:
            viz_embeddings = all_embeddings
            viz_labels = all_labels
            
        embeddings_2d = perform_pca_reduction(viz_embeddings)
    
    print_memory_usage("可视化准备后")
    
    # 清理内存
    gc.collect()
    
    return {
        'results': results,
        'embeddings_2d': embeddings_2d,
        'sample_labels': all_labels if len(all_embeddings) <= 2000 else viz_labels,
        'dataset_stats': {
            'total_identities_sampled': len(sampled_data),
            'total_images_processed': len(all_embeddings),
            'successful_extractions': len(all_embeddings)
        }
    }

# --- 计算质量指标 ---
def calculate_quality_metrics(embeddings, labels, identity_embeddings, sample_size=5000):
    """计算数据集质量指标"""
    results = {}
    
    # 基本统计
    num_identities = len(np.unique(labels))
    num_images = len(embeddings)
    
    print(f"计算指标: {num_identities} 个身份, {num_images} 张图片")
    
    # 1. 类内相似性 (Intra-class similarity)
    print("计算类内相似性...")
    intra_center_similarities = []
    intra_pair_similarities = []
    
    for identity_id, identity_embs in identity_embeddings.items():
        if len(identity_embs) > 0:
            identity_embs = np.array(identity_embs)
            center = np.mean(identity_embs, axis=0)
            
            # 到中心的相似性
            sims_to_center = cosine_similarity(identity_embs, [center]).flatten()
            intra_center_similarities.append(np.mean(sims_to_center))
            
            # 对间相似性
            if len(identity_embs) > 1:
                pair_sims = cosine_similarity(identity_embs)
                triu_indices = np.triu_indices(len(identity_embs), k=1)
                if len(triu_indices[0]) > 0:
                    intra_pair_similarities.append(np.mean(pair_sims[triu_indices]))
    
    results['类内中心相似性'] = np.mean(intra_center_similarities) if intra_center_similarities else np.nan
    results['类内对相似性'] = np.mean(intra_pair_similarities) if intra_pair_similarities else np.nan
    
    # 2. 类间区分度 (Inter-class discrimination)
    print("计算类间区分度...")
    if num_identities > 1:
        identity_centers = []
        valid_identities = []
        
        for identity_id, identity_embs in identity_embeddings.items():
            if len(identity_embs) > 0:
                center = np.mean(np.array(identity_embs), axis=0)
                identity_centers.append(center)
                valid_identities.append(identity_id)
        
        if len(identity_centers) > 1:
            identity_centers = np.array(identity_centers)
            inter_similarities = cosine_similarity(identity_centers)
            triu_indices = np.triu_indices(len(identity_centers), k=1)
            if len(triu_indices[0]) > 0:
                inter_distances = 1.0 - inter_similarities[triu_indices]
                results['类间区分度'] = np.mean(inter_distances)
            else:
                results['类间区分度'] = np.nan
        else:
            results['类间区分度'] = np.nan
    else:
        results['类间区分度'] = np.nan
    
    # 3. 整体多样性 (Overall diversity)
    print("计算整体多样性...")
    if len(embeddings) > 0:
        overall_center = np.mean(embeddings, axis=0)
        sims_to_overall = cosine_similarity(embeddings, [overall_center]).flatten()
        overall_distances = 1.0 - sims_to_overall
        results['整体多样性'] = np.mean(overall_distances)
    else:
        results['整体多样性'] = np.nan
    
    # 4. 轮廓系数 (Silhouette score)
    print("计算轮廓系数...")
    if len(embeddings) > 1 and num_identities > 1:
        # 为了计算效率，可能需要采样
        if len(embeddings) > sample_size:
            indices = np.random.choice(len(embeddings), sample_size, replace=False)
            sample_embeddings = embeddings[indices]
            sample_labels = labels[indices]
        else:
            sample_embeddings = embeddings
            sample_labels = labels
        
        try:
            silhouette = silhouette_score(sample_embeddings, sample_labels, metric='cosine')
            results['轮廓系数'] = silhouette
        except:
            results['轮廓系数'] = np.nan
    else:
        results['轮廓系数'] = np.nan
    
    # 5. PCA解释方差比
    print("计算PCA解释方差比...")
    if len(embeddings) > 1:
        try:
            # 为了计算效率，采样
            if len(embeddings) > sample_size:
                indices = np.random.choice(len(embeddings), sample_size, replace=False)
                sample_embeddings = embeddings[indices]
            else:
                sample_embeddings = embeddings
            
            n_components = min(2, len(sample_embeddings), sample_embeddings.shape[1])
            if n_components > 0:
                pca = PCA(n_components=n_components)
                pca.fit(sample_embeddings)
                explained_variance = pca.explained_variance_ratio_
                if len(explained_variance) < 2:
                    explained_variance = np.append(explained_variance, np.nan)
                results['PCA解释方差比'] = explained_variance[:2]
            else:
                results['PCA解释方差比'] = [np.nan, np.nan]
        except:
            results['PCA解释方差比'] = [np.nan, np.nan]
    else:
        results['PCA解释方差比'] = [np.nan, np.nan]
    
    return results

# --- PCA降维 ---
def perform_pca_reduction(embeddings, n_components=2):
    """执行PCA降维"""
    try:
        if len(embeddings) > 1:
            n_components = min(n_components, len(embeddings), embeddings.shape[1])
            if n_components > 0:
                pca = PCA(n_components=n_components)
                embeddings_2d = pca.fit_transform(embeddings)
                return embeddings_2d
    except:
        pass
    return np.zeros((len(embeddings), 2))

# --- 绘制多数据集对比柱状图 ---
def plot_multiple_datasets_comparison(dataset_results, output_dir):
    """绘制多个数据集的对比图"""
    if len(dataset_results) < 2:
        print("需要至少两个数据集进行对比")
        return
    
    dataset_names = list(dataset_results.keys())
    metrics = ['类内中心相似性', '类内对相似性', '类间区分度', '整体多样性', '轮廓系数']
    metrics_english = ['Intra-Class Center Sim', 'Intra-Class Pair Sim', 'Inter-Class Disc', 'Overall Diversity', 'Silhouette Score']
    
    # 创建数据表格
    comparison_data = []
    for dataset_name in dataset_names:
        row = {'数据集': dataset_name}
        for metric in metrics:
            val = dataset_results[dataset_name]['results'].get(metric, np.nan)
            row[metric] = val if not np.isnan(val) else 0
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # 绘制对比柱状图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (metric, metric_en) in enumerate(zip(metrics, metrics_english)):
        ax = axes[i]
        values = df[metric].values
        bars = ax.bar(dataset_names, values, alpha=0.7, 
                     color=plt.cm.Set3(np.linspace(0, 1, len(dataset_names))))
        
        ax.set_title(f'{metric_en}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Value')
        ax.set_xlabel('Dataset')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
    
    # 移除多余的子图
    if len(metrics) < len(axes):
        for j in range(len(metrics), len(axes)):
            fig.delaxes(axes[j])
    
    plt.suptitle('Multiple Datasets Quality Metrics Comparison', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multiple_datasets_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    return df

# --- 绘制多数据集雷达图 ---
def plot_multiple_radar_comparison(dataset_results, output_dir):
    """绘制多个数据集的雷达图对比"""
    dataset_names = list(dataset_results.keys())
    metrics = ['类内中心相似性', '类内对相似性', '类间区分度', '整体多样性', '轮廓系数']
    metrics_english = ['Intra-Class\nCenter Sim', 'Intra-Class\nPair Sim', 'Inter-Class\nDiscrimination', 'Overall\nDiversity', 'Silhouette\nScore']
    
    # 归一化处理
    normalized_values = {}
    for dataset_name in dataset_names:
        values = []
        for metric in metrics:
            val = dataset_results[dataset_name]['results'].get(metric, np.nan)
            if np.isnan(val):
                norm_val = 0
            elif metric == '轮廓系数':
                norm_val = (val + 1) / 2  # 轮廓系数范围 [-1, 1]，归一化到 [0, 1]
            else:
                norm_val = max(0, min(1, val))  # 其他指标假设范围 [0, 1]
            values.append(norm_val)
        normalized_values[dataset_name] = values
    
    # 设置雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    
    # 使用不同颜色和线型
    colors = plt.cm.Set3(np.linspace(0, 1, len(dataset_names)))
    line_styles = ['-', '--', '-.', ':']
    
    for i, dataset_name in enumerate(dataset_names):
        values = normalized_values[dataset_name] + normalized_values[dataset_name][:1]  # 闭合
        color = colors[i]
        line_style = line_styles[i % len(line_styles)]
        
        ax.plot(angles, values, 'o-', linewidth=2.5, label=dataset_name, 
                color=color, linestyle=line_style, markersize=6)
        ax.fill(angles, values, alpha=0.1, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_english, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.set_yticklabels([f'{y:.1f}' for y in np.arange(0, 1.1, 0.2)])
    ax.set_title('Multiple Datasets Quality Radar Comparison', 
                 pad=30, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multiple_radar_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

# --- 绘制数据集统计对比 ---
def plot_datasets_statistics_comparison(dataset_results, output_dir):
    """绘制数据集统计信息对比"""
    dataset_names = list(dataset_results.keys())
    
    # 提取统计信息
    stats_data = []
    for dataset_name in dataset_names:
        stats = dataset_results[dataset_name]['dataset_stats']
        stats_data.append({
            '数据集': dataset_name,
            '采样身份数': stats['total_identities_sampled'],
            '处理图片数': stats['total_images_processed'],
            '成功提取数': stats['successful_extractions']
        })
    
    df_stats = pd.DataFrame(stats_data)
    
    # 绘制统计对比图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    stats_metrics = ['采样身份数', '处理图片数', '成功提取数']
    stats_metrics_english = ['Sampled Identities', 'Processed Images', 'Successful Extractions']
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(dataset_names)))
    
    for i, (metric, metric_en) in enumerate(zip(stats_metrics, stats_metrics_english)):
        ax = axes[i]
        values = df_stats[metric].values
        bars = ax.bar(dataset_names, values, alpha=0.8, color=colors)
        
        ax.set_title(f'{metric_en}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count')
        ax.set_xlabel('Dataset')
        ax.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('Datasets Statistics Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'datasets_statistics_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    return df_stats

# --- 生成综合对比报告 ---
def generate_comprehensive_comparison_report(dataset_results, output_dir):
    """生成综合对比报告"""
    dataset_names = list(dataset_results.keys())
    metrics = ['类内中心相似性', '类内对相似性', '类间区分度', '整体多样性', '轮廓系数']
    
    # 创建对比表格
    comparison_df = plot_multiple_datasets_comparison(dataset_results, output_dir)
    plot_multiple_radar_comparison(dataset_results, output_dir)
    stats_df = plot_datasets_statistics_comparison(dataset_results, output_dir)
    
    # 生成详细文本报告
    report_path = os.path.join(output_dir, 'comprehensive_comparison_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("多数据集质量对比综合报告\n")
        f.write("Multiple Datasets Quality Comprehensive Comparison Report\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据集数量: {len(dataset_names)}\n")
        f.write(f"对比数据集: {', '.join(dataset_names)}\n\n")
        
        # 1. 数据集统计信息
        f.write("1. 数据集统计信息 / Dataset Statistics\n")
        f.write("-" * 50 + "\n")
        for _, row in stats_df.iterrows():
            f.write(f"{row['数据集']}:\n")
            f.write(f"  采样身份数: {row['采样身份数']}\n")
            f.write(f"  处理图片数: {row['处理图片数']}\n")
            f.write(f"  成功提取数: {row['成功提取数']}\n")
            f.write(f"  成功率: {row['成功提取数']/row['处理图片数']*100:.1f}%\n\n")
        
        # 2. 质量指标对比
        f.write("2. 质量指标对比 / Quality Metrics Comparison\n")
        f.write("-" * 50 + "\n")
        for metric in metrics:
            f.write(f"\n{metric}:\n")
            metric_values = [(name, comparison_df[comparison_df['数据集']==name][metric].iloc[0]) 
                           for name in dataset_names]
            metric_values.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (name, value) in enumerate(metric_values, 1):
                f.write(f"  {rank}. {name}: {value:.4f}\n")
        
        # 3. 排名分析
        f.write("\n3. 综合排名分析 / Comprehensive Ranking Analysis\n")
        f.write("-" * 50 + "\n")
        
        # 计算每个数据集的平均排名
        rankings = {name: [] for name in dataset_names}
        
        for metric in metrics:
            metric_values = [(name, comparison_df[comparison_df['数据集']==name][metric].iloc[0]) 
                           for name in dataset_names]
            metric_values.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (name, value) in enumerate(metric_values, 1):
                rankings[name].append(rank)
        
        avg_rankings = [(name, np.mean(ranks)) for name, ranks in rankings.items()]
        avg_rankings.sort(key=lambda x: x[1])
        
        f.write("综合排名 (基于所有指标的平均排名):\n")
        for rank, (name, avg_rank) in enumerate(avg_rankings, 1):
            f.write(f"  {rank}. {name}: 平均排名 {avg_rank:.2f}\n")
        
        # 4. 最佳/最差分析
        f.write("\n4. 最佳/最差指标分析 / Best/Worst Metrics Analysis\n")
        f.write("-" * 50 + "\n")
        
        for name in dataset_names:
            f.write(f"\n{name}:\n")
            dataset_metrics = comparison_df[comparison_df['数据集']==name].iloc[0]
            
            best_metrics = []
            worst_metrics = []
            
            for metric in metrics:
                value = dataset_metrics[metric]
                # 检查是否是该指标的最高值
                max_val = comparison_df[metric].max()
                min_val = comparison_df[metric].min()
                
                if abs(value - max_val) < 1e-6:
                    best_metrics.append(f"{metric} ({value:.4f})")
                elif abs(value - min_val) < 1e-6:
                    worst_metrics.append(f"{metric} ({value:.4f})")
            
            if best_metrics:
                f.write(f"  最佳指标: {', '.join(best_metrics)}\n")
            if worst_metrics:
                f.write(f"  最差指标: {', '.join(worst_metrics)}\n")
            if not best_metrics and not worst_metrics:
                f.write(f"  中等表现\n")
    
    # 生成CSV报告
    csv_path = os.path.join(output_dir, 'comparison_results.csv')
    comparison_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    stats_csv_path = os.path.join(output_dir, 'datasets_statistics.csv')
    stats_df.to_csv(stats_csv_path, index=False, encoding='utf-8-sig')
    
    print(f"综合对比报告已保存到: {report_path}")
    print(f"对比结果CSV已保存到: {csv_path}")
    print(f"统计信息CSV已保存到: {stats_csv_path}")

# --- 打印分析结果 ---
def print_analysis_results(results, dataset_name):
    """打印分析结果"""
    print(f"\n=== {dataset_name} 数据集质量分析结果 ===")
    print(f"1. 类内中心相似性: {results.get('类内中心相似性', np.nan):.4f} (越高越好)")
    print(f"2. 类内对相似性: {results.get('类内对相似性', np.nan):.4f} (越高越好)")
    print(f"3. 类间区分度: {results.get('类间区分度', np.nan):.4f} (越高越好)")
    print(f"4. 整体多样性: {results.get('整体多样性', np.nan):.4f} (适中为好)")
    print(f"5. 轮廓系数: {results.get('轮廓系数', np.nan):.4f} (越接近1越好)")
    
    pca_var = results.get('PCA解释方差比', [np.nan, np.nan])
    print(f"6. PCA解释方差比:")
    print(f"   PC1: {pca_var[0]:.4f}" if not np.isnan(pca_var[0]) else "   PC1: N/A")
    print(f"   PC2: {pca_var[1]:.4f}" if not np.isnan(pca_var[1]) else "   PC2: N/A")

# --- 主程序 ---
if __name__ == "__main__":
    # 配置参数 - 支持四个数据集
    DATASET_CONFIGS = [
        {
            'name': 'MDCF',
            'path': '/data2/adaface_data/MDCF',   # 👈 第一个数据集路径
        },
        {
            'name': 'DCFace',
            'path': '/data2/adaface_data/DCFace',  # 👈 第二个数据集路径
        },
        {
            'name': 'SynFace',
            'path': '/data2/adaface_data/SynFace',   # 👈 第三个数据集路径
        },
        {
            'name': 'DigiFace',
            'path': '/data2/adaface_data/DigiFace',  # 👈 第四个数据集路径
        }
    ]
    
    OUTPUT_BASE_DIR = "/data/lkf2"  # 👈 输出路径
    
    # 采样参数 - 根据您的内存情况调整
    MAX_IDENTITIES = 800           # 每个数据集最多采样800个身份 (四个数据集总共3200个身份)
    MAX_IMAGES_PER_IDENTITY = 8    # 每个身份最多采样8张图片 (减少内存压力)
    SAMPLE_SIZE_FOR_ANALYSIS = 4000  # 用于某些分析的采样大小
    
    print("开始四个大型数据集质量分析")
    print(f"输出目录: {OUTPUT_BASE_DIR}")
    print(f"采样配置: 最多{MAX_IDENTITIES}个身份, 每个身份最多{MAX_IMAGES_PER_IDENTITY}张图片")
    print(f"预计每个数据集处理: {MAX_IDENTITIES * MAX_IMAGES_PER_IDENTITY} 张图片")
    
    # 创建输出目录
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    # 设置随机种子以确保结果可重现
    random.seed(42)
    np.random.seed(42)
    
    # 存储所有数据集的结果
    all_dataset_results = {}
    
    # 分析每个数据集
    for i, config in enumerate(DATASET_CONFIGS, 1):
        dataset_name = config['name']
        dataset_path = config['path']
        
        print(f"\n{'='*80}")
        print(f"正在处理第 {i}/{len(DATASET_CONFIGS)} 个数据集: {dataset_name}")
        print(f"{'='*80}")
        
        if not os.path.exists(dataset_path):
            print(f"警告: 数据集路径不存在: {dataset_path}")
            continue
        
        try:
            # 分析数据集
            result = analyze_large_face_dataset(
                dataset_path=dataset_path,
                dataset_name=dataset_name,
                max_identities=MAX_IDENTITIES,
                max_images_per_identity=MAX_IMAGES_PER_IDENTITY,
                sample_size_for_analysis=SAMPLE_SIZE_FOR_ANALYSIS
            )
            
            if result is not None:
                all_dataset_results[dataset_name] = result
                
                # 打印结果
                print_analysis_results(result['results'], dataset_name)
                
                # 保存结果到文件
                dataset_output_dir = os.path.join(OUTPUT_BASE_DIR, dataset_name)
                os.makedirs(dataset_output_dir, exist_ok=True)
                
                # 保存JSON结果
                json_path = os.path.join(dataset_output_dir, f'{dataset_name}_results.json')
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(make_serializable(result), f, indent=4, ensure_ascii=False)
                
                # 保存文本报告
                txt_path = os.path.join(dataset_output_dir, f'{dataset_name}_report.txt')
                with open(txt_path, 'w', encoding='utf-8') as f:
                    original_stdout = sys.stdout
                    sys.stdout = f
                    print_analysis_results(result['results'], dataset_name)
                    print(f"\n数据集统计:")
                    print(f"采样身份数: {result['dataset_stats']['total_identities_sampled']}")
                    print(f"处理图片数: {result['dataset_stats']['total_images_processed']}")
                    print(f"成功提取数: {result['dataset_stats']['successful_extractions']}")
                    print(f"成功率: {result['dataset_stats']['successful_extractions']/result['dataset_stats']['total_images_processed']*100:.1f}%")
                    sys.stdout = original_stdout
                
                print(f"{dataset_name} 分析完成，结果已保存到 {dataset_output_dir}")
                
        except Exception as e:
            print(f"分析数据集 {dataset_name} 时出错: {e}")
            import traceback
            traceback.print_exc()
        
        # 清理内存
        gc.collect()
        print_memory_usage(f"{dataset_name} 分析后")
    
    # 生成综合对比分析
    if len(all_dataset_results) >= 2:
        print(f"\n{'='*80}")
        print(f"开始生成 {len(all_dataset_results)} 个数据集的综合对比分析...")
        print(f"{'='*80}")
        
        try:
            generate_comprehensive_comparison_report(all_dataset_results, OUTPUT_BASE_DIR)
            print("综合对比分析完成！")
            
        except Exception as e:
            print(f"生成综合对比分析时出错: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"只有 {len(all_dataset_results)} 个有效数据集结果，无法进行对比分析")
    
    print(f"\n{'='*80}")
    print("所有分析完成！")
    print(f"总共成功分析了 {len(all_dataset_results)} 个数据集")
    print(f"所有结果已保存到: {OUTPUT_BASE_DIR}")
    print_memory_usage("最终")
    print(f"{'='*80}")