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
    print(f"Error occurred while setting Chinese font: {e}. Chinese characters in the charts may not display correctly.")

# --- Memory monitoring function ---
def get_memory_usage():
    """Get current memory usage"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return memory_info.rss / 1024 / 1024  # Convert to MB

def print_memory_usage(stage=""):
    """Print current memory usage"""
    memory_mb = get_memory_usage()
    print(f"memory usage {stage}: {memory_mb:.1f} MB")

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

# --- Sampling strategy function ---
def sample_identities_and_images(dataset_path, max_identities=1000, max_images_per_identity=10):
    """
    Sampling strategy: Sample partial identities and images from a large dataset
    Args:
        dataset_path: Dataset path
        max_identities: Maximum number of identities sampled
        max_images_per_identity: Maximum number of images sampled per identity
    Returns:
        sampled_data: {identity_id: [image_paths]}
    """
    try:
        all_identities = sorted([pid for pid in os.listdir(dataset_path) 
                               if os.path.isdir(os.path.join(dataset_path, pid))])
    except FileNotFoundError:
        print(f"Error: Dataset path not found {dataset_path}")
        return {}
    
    if not all_identities:
        print(f"Warning: The directory {dataset_path} is empty")
        return {}
    
    # randomly sampled identities
    if len(all_identities) > max_identities:
        sampled_identities = random.sample(all_identities, max_identities)
        print(f"{max_identities} were sampled from {len(all_identities)} identities.")
    else:
        sampled_identities = all_identities
        print(f"Use all {len(all_identities)} identities")
    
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
            # Randomly sample images of this identity
            if len(img_files) > max_images_per_identity:
                sampled_images = random.sample(img_files, max_images_per_identity)
            else:
                sampled_images = img_files
            
            sampled_data[identity_id] = [os.path.join(identity_dir, img) for img in sampled_images]
            total_images += len(sampled_images)
    
    print(f"Total samples: {len(sampled_data)} identities, {total_images} images")
    return sampled_data

# --- Batch processing of face embedding ---
def extract_face_embeddings_batch(sampled_data, batch_size=32):
    """
    Batch extraction of face embeddings, optimized memory usage
    """
    all_embeddings = []
    all_labels = []
    identity_embeddings = defaultdict(list)
    
    print("Start batch extraction of face embeddings...")
    
    # Prepare all image paths and tags
    all_image_paths = []
    all_image_labels = []
    
    for identity_id, image_paths in sampled_data.items():
        for img_path in image_paths:
            all_image_paths.append(img_path)
            all_image_labels.append(identity_id)
    
    print(f"Prepare to process {len(all_image_paths)} images")
    
    # Batch processing
    successful_extractions = 0
    failed_extractions = 0
    
    for i in tqdm(range(0, len(all_image_paths), batch_size), 
                  desc="Extracting face embeddings", ncols=100):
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
        
        # Memory is cleaned up after a certain number of batches are processed
        if i % (batch_size * 10) == 0:
            gc.collect()
    
    print(f"Embedding extraction complete: Success {successful_extractions}, Failure {failed_extractions}")
    
    return np.array(all_embeddings), np.array(all_labels), dict(identity_embeddings)

# --- Analyzing large face datasets ---
def analyze_large_face_dataset(dataset_path, dataset_name, 
                              max_identities=1000, max_images_per_identity=10,
                              sample_size_for_analysis=5000):
    """
    Analyzing the quality of large face datasets
    """
    print(f"\n{'='*60}")
    print(f"Start analyzing the data set: {dataset_name}")
    print(f"Dataset path: {dataset_path}")
    print(f"{'='*60}")
    
    print_memory_usage("Before starting")
    
    # 1. sampled data
    print("\n--- Step 1: Data Sampling ---")
    sampled_data = sample_identities_and_images(
        dataset_path, max_identities, max_images_per_identity
    )
    
    if not sampled_data:
        print("Data sampling failed, skip this dataset")
        return None
    
    # 2. Extract embedding
    print("\n--- Step 2: Extract face embedding ---")
    all_embeddings, all_labels, identity_embeddings = extract_face_embeddings_batch(sampled_data)
    
    if len(all_embeddings) == 0:
        print("No face embeddings were successfully extracted; skip this dataset.")
        return None
    
    print_memory_usage("After embedding extraction")
    
    # 3. Calculate quality metrics
    print("\n--- Step 3: Calculate quality indicators ---")
    results = calculate_quality_metrics(all_embeddings, all_labels, identity_embeddings, 
                                      sample_size_for_analysis)
    
    print_memory_usage("After the indicator is calculated")
    
    # 4. Generate visualization
    print("\n--- Step 4: Generate visualization ---")
    embeddings_2d = None
    if len(all_embeddings) > 1:
        # Further sampling for visualization
        viz_sample_size = min(2000, len(all_embeddings))
        if len(all_embeddings) > viz_sample_size:
            indices = np.random.choice(len(all_embeddings), viz_sample_size, replace=False)
            viz_embeddings = all_embeddings[indices]
            viz_labels = all_labels[indices]
        else:
            viz_embeddings = all_embeddings
            viz_labels = all_labels
            
        embeddings_2d = perform_pca_reduction(viz_embeddings)
    
    print_memory_usage("After visualization preparation")
    
    # Clean memory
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

# --- Calculate quality metrics ---
def calculate_quality_metrics(embeddings, labels, identity_embeddings, sample_size=5000):
    """Calculate dataset quality metrics"""
    results = {}
    
    # basic statistics
    num_identities = len(np.unique(labels))
    num_images = len(embeddings)
    
    print(f"Calculated metrics: {num_identities} identities, {num_images} images")
    
    # 1. Intra-class similarity
    print("Calculate intra-class similarity...")
    intra_center_similarities = []
    intra_pair_similarities = []
    
    for identity_id, identity_embs in identity_embeddings.items():
        if len(identity_embs) > 0:
            identity_embs = np.array(identity_embs)
            center = np.mean(identity_embs, axis=0)
            
            # Similarity to the center
            sims_to_center = cosine_similarity(identity_embs, [center]).flatten()
            intra_center_similarities.append(np.mean(sims_to_center))
            
            # Pair similarity
            if len(identity_embs) > 1:
                pair_sims = cosine_similarity(identity_embs)
                triu_indices = np.triu_indices(len(identity_embs), k=1)
                if len(triu_indices[0]) > 0:
                    intra_pair_similarities.append(np.mean(pair_sims[triu_indices]))
    
    results['Intra-class central similarity'] = np.mean(intra_center_similarities) if intra_center_similarities else np.nan
    results['Intra-class similarity'] = np.mean(intra_pair_similarities) if intra_pair_similarities else np.nan
    
    # 2. Inter-class discrimination
    print("Calculate inter-class discrimination...")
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
                results['Inter-class discrimination'] = np.mean(inter_distances)
            else:
                results['Inter-class discrimination'] = np.nan
        else:
            results['Inter-class discrimination'] = np.nan
    else:
        results['Inter-class discrimination'] = np.nan
    
    # 3. Overall diversity
    print("Calculate overall diversity...")
    if len(embeddings) > 0:
        overall_center = np.mean(embeddings, axis=0)
        sims_to_overall = cosine_similarity(embeddings, [overall_center]).flatten()
        overall_distances = 1.0 - sims_to_overall
        results['Overall diversity'] = np.mean(overall_distances)
    else:
        results['Overall diversity'] = np.nan
    
    # 4. Silhouette score
    print("Calculate silhouette score...")
    if len(embeddings) > 1 and num_identities > 1:
        # For computational efficiency, sampling may be necessary.
        if len(embeddings) > sample_size:
            indices = np.random.choice(len(embeddings), sample_size, replace=False)
            sample_embeddings = embeddings[indices]
            sample_labels = labels[indices]
        else:
            sample_embeddings = embeddings
            sample_labels = labels
        
        try:
            silhouette = silhouette_score(sample_embeddings, sample_labels, metric='cosine')
            results['Silhouette score'] = silhouette
        except:
            results['Silhouette score'] = np.nan
    else:
        results['Silhouette score'] = np.nan
    
    # 5. PCA explains variance ratio
    print("Calculate the PCA explained variance ratio...")
    if len(embeddings) > 1:
        try:
            # For computational efficiency, sampling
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
                results['PCA explains variance ratio'] = explained_variance[:2]
            else:
                results['PCA explains variance ratio'] = [np.nan, np.nan]
        except:
            results['PCA explains variance ratio'] = [np.nan, np.nan]
    else:
        results['PCA explains variance ratio'] = [np.nan, np.nan]
    
    return results

# --- PCA dimensionality reduction ---
def perform_pca_reduction(embeddings, n_components=2):
    """Perform PCA dimensionality reduction"""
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

# --- Plotting a bar chart comparing multiple datasets ---
def plot_multiple_datasets_comparison(dataset_results, output_dir):
    """Plot a comparison chart of multiple datasets."""
    if len(dataset_results) < 2:
        print("At least two datasets need to be compared.")
        return
    
    dataset_names = list(dataset_results.keys())
    metrics = ['Intra-Class Center Sim', 'Intra-Class Pair Sim', 'Inter-Class Disc', 'Overall Diversity', 'Silhouette Score']
    metrics_english = ['Intra-Class Center Sim', 'Intra-Class Pair Sim', 'Inter-Class Disc', 'Overall Diversity', 'Silhouette Score']
    
    # Create data table
    comparison_data = []
    for dataset_name in dataset_names:
        row = {'Data set': dataset_name}
        for metric in metrics:
            val = dataset_results[dataset_name]['results'].get(metric, np.nan)
            row[metric] = val if not np.isnan(val) else 0
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # Draw a comparison bar chart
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
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
    
    # Remove redundant subgraphs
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

# --- Drawing radar charts for multiple datasets ---
def plot_multiple_radar_comparison(dataset_results, output_dir):
    """Comparison of radar charts from multiple datasets"""
    dataset_names = list(dataset_results.keys())
    metrics = ['Intra-Class Center Sim', 'Intra-Class Pair Sim', 'Inter-Class Disc', 'Overall Diversity', 'Silhouette Score']
    metrics_english = ['Intra-Class\nCenter Sim', 'Intra-Class\nPair Sim', 'Inter-Class\nDiscrimination', 'Overall\nDiversity', 'Silhouette\nScore']
    
    # Normalization
    normalized_values = {}
    for dataset_name in dataset_names:
        values = []
        for metric in metrics:
            val = dataset_results[dataset_name]['results'].get(metric, np.nan)
            if np.isnan(val):
                norm_val = 0
            elif metric == 'Silhouette Score':
                norm_val = (val + 1) / 2  # Profile silhouette Score [-1, 1]，Normalization to [0, 1]
            else:
                norm_val = max(0, min(1, val))  # Other indicator assumption ranges [0, 1]
            values.append(norm_val)
        normalized_values[dataset_name] = values
    
    # Set up radar chart
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  
    
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    
    # Use different colors and line types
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

# --- Drawing statistical comparisons of datasets ---
def plot_datasets_statistics_comparison(dataset_results, output_dir):
    """Comparison of statistical information in datasets"""
    dataset_names = list(dataset_results.keys())
    
    # Extract statistics
    stats_data = []
    for dataset_name in dataset_names:
        stats = dataset_results[dataset_name]['dataset_stats']
        stats_data.append({
            'Data set': dataset_name,
            'Number of sampling identities': stats['total_identities_sampled'],
            'Number of pictures processed': stats['total_images_processed'],
            'Number of successful withdrawals': stats['successful_extractions']
        })
    
    df_stats = pd.DataFrame(stats_data)
    
    # Draw a statistical comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    stats_metrics = ['Number of sampled identities', 'Number of images processed', 'Number of successful extractions']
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
        
        # Add value labels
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

# --- Generate a comprehensive comparison report ---
def generate_comprehensive_comparison_report(dataset_results, output_dir):
    """Generate a comprehensive comparison report"""
    dataset_names = list(dataset_results.keys())
    metrics = ['Intra-Class Center Sim', 'Intra-Class Pair Sim', 'Inter-Class Disc', 'Overall Diversity', 'Silhouette Score']
    
    # Create comparison table
    comparison_df = plot_multiple_datasets_comparison(dataset_results, output_dir)
    plot_multiple_radar_comparison(dataset_results, output_dir)
    stats_df = plot_datasets_statistics_comparison(dataset_results, output_dir)
    
    # Generate detailed text report
    report_path = os.path.join(output_dir, 'comprehensive_comparison_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Comprehensive Report on Quality Comparison of Multiple Datasets\n")
        f.write("Multiple Datasets Quality Comprehensive Comparison Report\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Analysis time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of datasets: {len(dataset_names)}\n")
        f.write(f"Compare data sets: {', '.join(dataset_names)}\n\n")
        
        # 1. Dataset statistics
        f.write("1. Dataset statistics / Dataset Statistics\n")
        f.write("-" * 50 + "\n")
        for _, row in stats_df.iterrows():
            f.write(f"{row['Data set']}:\n")
            f.write(f"  Number of sampling identities: {row['Number of sampling identities']}\n")
            f.write(f"  Number of pictures processed: {row['Number of pictures processed']}\n")
            f.write(f"  Number of successful withdrawals: {row['Number of successful withdrawals']}\n")
            f.write(f"  success rate: {row['Number of successful withdrawals']/row['Number of pictures processed']*100:.1f}%\n\n")
        
        # 2. Comparison of quality indicators
        f.write("2. Comparison of quality indicators / Quality Metrics Comparison\n")
        f.write("-" * 50 + "\n")
        for metric in metrics:
            f.write(f"\n{metric}:\n")
            metric_values = [(name, comparison_df[comparison_df['Data set']==name][metric].iloc[0]) 
                           for name in dataset_names]
            metric_values.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (name, value) in enumerate(metric_values, 1):
                f.write(f"  {rank}. {name}: {value:.4f}\n")
        
        # 3. Ranking analysis
        f.write("\n3. Ranking analysis / Comprehensive Ranking Analysis\n")
        f.write("-" * 50 + "\n")
        
        # Calculate the average rank for each dataset
        rankings = {name: [] for name in dataset_names}
        
        for metric in metrics:
            metric_values = [(name, comparison_df[comparison_df['Data set']==name][metric].iloc[0]) 
                           for name in dataset_names]
            metric_values.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (name, value) in enumerate(metric_values, 1):
                rankings[name].append(rank)
        
        avg_rankings = [(name, np.mean(ranks)) for name, ranks in rankings.items()]
        avg_rankings.sort(key=lambda x: x[1])
        
        f.write("Overall ranking (based on the average ranking of all indicators):\n")
        for rank, (name, avg_rank) in enumerate(avg_rankings, 1):
            f.write(f"  {rank}. {name}: average rank {avg_rank:.2f}\n")
        
        # 4. Best/Worst Analysis
        f.write("\n4. Best/Worst Indicator Analysis / Best/Worst Metrics Analysis\n")
        f.write("-" * 50 + "\n")
        
        for name in dataset_names:
            f.write(f"\n{name}:\n")
            dataset_metrics = comparison_df[comparison_df['Data set']==name].iloc[0]
            
            best_metrics = []
            worst_metrics = []
            
            for metric in metrics:
                value = dataset_metrics[metric]
                # Check if this is the highest value of the indicator
                max_val = comparison_df[metric].max()
                min_val = comparison_df[metric].min()
                
                if abs(value - max_val) < 1e-6:
                    best_metrics.append(f"{metric} ({value:.4f})")
                elif abs(value - min_val) < 1e-6:
                    worst_metrics.append(f"{metric} ({value:.4f})")
            
            if best_metrics:
                f.write(f"  Best indicator: {', '.join(best_metrics)}\n")
            if worst_metrics:
                f.write(f"  Worst indicator: {', '.join(worst_metrics)}\n")
            if not best_metrics and not worst_metrics:
                f.write(f"  Moderate performance\n")
    
    # Generate CSV report
    csv_path = os.path.join(output_dir, 'comparison_results.csv')
    comparison_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    stats_csv_path = os.path.join(output_dir, 'datasets_statistics.csv')
    stats_df.to_csv(stats_csv_path, index=False, encoding='utf-8-sig')
    
    print(f"The comprehensive comparison report has been saved to: {report_path}")
    print(f"The comparison results CSV has been saved to: {csv_path}")
    print(f"The statistics CSV file has been saved to: {stats_csv_path}")

# --- Print analysis results ---
def print_analysis_results(results, dataset_name):
    """Print analysis results"""
    print(f"\n=== {dataset_name} Dataset quality analysis results ===")
    print(f"1. Intra-Class Center Sim: {results.get('Intra-Class Center Sim', np.nan):.4f}")
    print(f"2. Intra-Class Pair Sim: {results.get('Intra-Class Pair Sim', np.nan):.4f}")
    print(f"3. Inter-Class Disc: {results.get('Inter-Class Disc', np.nan):.4f}")
    print(f"4. Overall Diversity: {results.get('Overall Diversity', np.nan):.4f}")
    print(f"5. Silhouette Score: {results.get('Silhouette Score', np.nan):.4f}")
    
    pca_var = results.get('PCA explains variance ratio', [np.nan, np.nan])
    print(f"6. PCA explains variance ratio:")
    print(f"   PC1: {pca_var[0]:.4f}" if not np.isnan(pca_var[0]) else "   PC1: N/A")
    print(f"   PC2: {pca_var[1]:.4f}" if not np.isnan(pca_var[1]) else "   PC2: N/A")

# --- main program ---
if __name__ == "__main__":
    DATASET_CONFIGS = [
        {
            'name': 'MDCF',
            'path': '/data2/adaface_data/MDCF',
        },
        {
            'name': 'DCFace',
            'path': '/data2/adaface_data/DCFace',
        },
        {
            'name': 'SynFace',
            'path': '/data2/adaface_data/SynFace',
        },
        {
            'name': 'DigiFace',
            'path': '/data2/adaface_data/DigiFace',
        }
    ]
    
    OUTPUT_BASE_DIR = "/data/lkf2"  #
    
    # Sampling parameters - adjust according to your memory usage
    MAX_IDENTITIES = 800           # Each dataset can sample a maximum of 800 identities (a total of 3200 identities across the four datasets)
    MAX_IMAGES_PER_IDENTITY = 8    # A maximum of 8 images can be sampled for each identity (to reduce memory pressure).
    SAMPLE_SIZE_FOR_ANALYSIS = 4000  # Sampling size for certain analyses
    
    print("Begin quality analysis of four large datasets")
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print(f"Sampling configuration: Maximum {MAX_IDENTITIES} identities, with a maximum of {MAX_IMAGES_PER_IDENTITY} images per identity.")
    print(f"It is estimated that each dataset will process: {MAX_IDENTITIES * MAX_IMAGES_PER_IDENTITY} images.")
    
    # Create output directory
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    # Set a random seed to ensure reproducible results
    random.seed(42)
    np.random.seed(42)
    
    # Store the results of all datasets
    all_dataset_results = {}
    
    # Analyze each data set
    for i, config in enumerate(DATASET_CONFIGS, 1):
        dataset_name = config['name']
        dataset_path = config['path']
        
        print(f"\n{'='*80}")
        print(f"Processing the {i}/{len(DATASET_CONFIGS)}th dataset: {dataset_name}")
        print(f"{'='*80}")
        
        if not os.path.exists(dataset_path):
            print(f"Warning: Dataset path does not exist.: {dataset_path}")
            continue
        
        try:
            result = analyze_large_face_dataset(
                dataset_path=dataset_path,
                dataset_name=dataset_name,
                max_identities=MAX_IDENTITIES,
                max_images_per_identity=MAX_IMAGES_PER_IDENTITY,
                sample_size_for_analysis=SAMPLE_SIZE_FOR_ANALYSIS
            )
            
            if result is not None:
                all_dataset_results[dataset_name] = result
                
                print_analysis_results(result['results'], dataset_name)
                
                dataset_output_dir = os.path.join(OUTPUT_BASE_DIR, dataset_name)
                os.makedirs(dataset_output_dir, exist_ok=True)
                
                json_path = os.path.join(dataset_output_dir, f'{dataset_name}_results.json')
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(make_serializable(result), f, indent=4, ensure_ascii=False)
                
                txt_path = os.path.join(dataset_output_dir, f'{dataset_name}_report.txt')
                with open(txt_path, 'w', encoding='utf-8') as f:
                    original_stdout = sys.stdout
                    sys.stdout = f
                    print_analysis_results(result['results'], dataset_name)
                    print(f"\nData set statistics:")
                    print(f"Number of sampling identities: {result['dataset_stats']['total_identities_sampled']}")
                    print(f"Number of pictures processed: {result['dataset_stats']['total_images_processed']}")
                    print(f"Number of successful withdrawals: {result['dataset_stats']['successful_extractions']}")
                    print(f"success rate: {result['dataset_stats']['successful_extractions']/result['dataset_stats']['total_images_processed']*100:.1f}%")
                    sys.stdout = original_stdout
                
                print(f"Analysis of {dataset_name} is complete, and the results have been saved to {dataset_output_dir}.")
                
        except Exception as e:
            print(f"An error occurred while analyzing the dataset {dataset_name}.: {e}")
            import traceback
            traceback.print_exc()
        
        gc.collect()
        print_memory_usage(f"After analysis of {dataset_name}")
    
    if len(all_dataset_results) >= 2:
        print(f"\n{'='*80}")
        print(f"Start generating a comprehensive comparative analysis of {len(all_dataset_results)} datasets...")
        print(f"{'='*80}")
        
        try:
            generate_comprehensive_comparison_report(all_dataset_results, OUTPUT_BASE_DIR)
            print("Comprehensive comparative analysis complete!")
            
        except Exception as e:
            print(f"Error generated when generating comprehensive comparative analysis: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"With only {len(all_dataset_results)} valid dataset results, comparative analysis is not possible")
    
    print(f"\n{'='*80}")
    print("All analysis completed!")
    print(f"A total of {len(all_dataset_results)} datasets were successfully analyzed.")
    print(f"All results have been saved to: {OUTPUT_BASE_DIR}")
    print_memory_usage("Final")
    print(f"{'='*80}")
