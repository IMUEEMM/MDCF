# -*- coding: utf-8 -*-
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import face_recognition  # For identity embeddings
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import sys
import seaborn as sns  # For confusion matrix plotting
from sklearn.manifold import TSNE  # For t-SNE plot
from sklearn.cluster import KMeans  # For clustering plot
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # For clustering metrics
from collections import defaultdict
import gc  # For memory management
import json  # For saving detailed results

# --- Helper function for JSON serialization ---
def make_serializable(obj):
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

# --- analyze_face_dataset function (No emotion, full processing) ---
def analyze_face_dataset(dataset_path, sample_size=1000):
    overall_sum = np.zeros(128); overall_count = 0
    class_sums = {}; class_counts = {}
    sample_embeddings = []; sample_labels = []
    all_original_embeddings = []; all_original_labels = []

    try:
        person_ids = sorted([pid for pid in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, pid))])
    except FileNotFoundError:
        print(f"Error: Dataset path not found {dataset_path}")
        return ({'Intra-class central similarity': np.nan, 'Intra-class similarity': np.nan, 'Inter-class discrimination': np.nan, 'overall diversity': np.nan, 'Contour coefficient': np.nan, 'PCA explains variance ratio': [np.nan, np.nan]},
                np.array([]), np.array([]), np.array([]), np.array([]))

    if not person_ids:
        print(f"Warning: Directory {dataset_path} is empty or contains no person subdirectories.")
        return ({'Intra-class central similarity': np.nan, 'Intra-class similarity': np.nan, 'Inter-class discrimination': np.nan, 'overall diversity': np.nan, 'Contour coefficient': np.nan, 'PCA explains variance ratio': [np.nan, np.nan]},
                np.array([]), np.array([]), np.array([]), np.array([]))

    print(f"Starting analysis: {os.path.basename(dataset_path)} (processing all {len(person_ids)} IDs and all images)...")

    for person_id in person_ids:
        person_dir = os.path.join(dataset_path, person_id)
        class_sums[person_id] = np.zeros(128); class_counts[person_id] = 0
        try:
            img_files = sorted([f for f in os.listdir(person_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        except OSError:
            print(f"Warning: Cannot access {person_dir}, skipping.")
            continue
        if not img_files:
            continue

        for img_file in tqdm(img_files, desc=f"Processing {person_id}", leave=False, ncols=100):
            img_path = os.path.join(person_dir, img_file)
            try:
                image_loaded = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image_loaded)
                if len(encodings) > 0:
                    embedding = encodings[0]
                    overall_sum += embedding; overall_count += 1
                    class_sums[person_id] += embedding; class_counts[person_id] += 1
                    all_original_embeddings.append(embedding); all_original_labels.append(person_id)
                    if len(sample_embeddings) < sample_size:
                        sample_embeddings.append(embedding); sample_labels.append(person_id)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                pass

    if overall_count == 0:
        print(f"Warning: No identity embeddings extracted from {dataset_path}.")

    overall_center = overall_sum / overall_count if overall_count > 0 else np.zeros(128)
    valid_class_ids = sorted([label for label in class_sums if class_counts.get(label, 0) > 0])
    class_centers = {label: class_sums[label] / class_counts[label] for label in valid_class_ids}
    intra_center_similarities = {}
    intra_pair_similarities = {}
    all_embeddings_np = np.array(all_original_embeddings)
    all_labels_np = np.array(all_original_labels)
    inter_class_mean = np.nan
    overall_diversity_mean = np.nan
    if overall_count > 0:
        for person_id in tqdm(valid_class_ids, desc="Calculating Intra-Class Similarity", leave=False, ncols=100):
            class_mask = (all_labels_np == person_id)
            embeddings_in_class = all_embeddings_np[class_mask]
            count_in_class = len(embeddings_in_class)
            if count_in_class > 0:
                class_center = class_centers[person_id]
                sims_to_center = cosine_similarity(embeddings_in_class, [class_center]).flatten()
                intra_center_similarities[person_id] = np.mean(sims_to_center)
                if count_in_class > 1:
                    pair_sims = cosine_similarity(embeddings_in_class)
                    triu_indices = np.triu_indices(count_in_class, k=1)
                    intra_pair_similarities[person_id] = np.mean(pair_sims[triu_indices]) if len(triu_indices[0]) > 0 else 1.0
                else: intra_pair_similarities[person_id] = 1.0
            else: intra_center_similarities[person_id] = np.nan; intra_pair_similarities[person_id] = np.nan

        class_center_list = np.array([class_centers[cid] for cid in valid_class_ids])
        if len(class_center_list) > 1:
            inter_class_sims = cosine_similarity(class_center_list)
            triu_indices = np.triu_indices(len(class_center_list), k=1)
            if len(triu_indices[0]) > 0:
                inter_class_distances = 1.0 - inter_class_sims[triu_indices]
                inter_class_mean = np.mean(inter_class_distances)

        sims_to_overall = cosine_similarity(all_embeddings_np, [overall_center]).flatten()
        overall_distances = 1.0 - sims_to_overall
        overall_diversity_mean = np.mean(overall_distances)

    sample_embeddings_np = np.array(sample_embeddings); sample_labels_np = np.array(sample_labels)
    silhouette = np.nan; embeddings_2d = np.array([]); explained_variance = [np.nan, np.nan]
    unique_sample_labels = np.unique(sample_labels_np)
    num_samples = len(sample_embeddings_np); num_unique_labels = len(unique_sample_labels)
    if num_samples > 1 and num_unique_labels > 1 and num_samples > num_unique_labels:
        try: silhouette = silhouette_score(sample_embeddings_np, sample_labels_np, metric='cosine')
        except ValueError as e: print(f"Error: {e}. Silhouette = NaN."); silhouette = np.nan
        try:
            n_components = min(2, num_samples, sample_embeddings_np.shape[1])
            if n_components > 0:
                pca = PCA(n_components=n_components); embeddings_2d = pca.fit_transform(sample_embeddings_np)
                explained_variance = pca.explained_variance_ratio_
                if len(explained_variance) < 2: explained_variance = np.append(explained_variance, np.nan)
            else: print("Cannot perform PCA (n_components <= 0)."); embeddings_2d = np.zeros((num_samples, 2)); explained_variance = [np.nan, np.nan]
        except Exception as e: print(f"Error performing PCA: {e}"); embeddings_2d = np.zeros((num_samples, 2)); explained_variance = [np.nan, np.nan]
    else: print("Insufficient samples or single class, skipping Silhouette and PCA.")

    results = {
        'Intra-class central similarity': np.nanmean(list(intra_center_similarities.values())) if intra_center_similarities else np.nan,
        'Intra-class similarity': np.nanmean(list(intra_pair_similarities.values())) if intra_pair_similarities else np.nan,
        'Inter-class discrimination': inter_class_mean,
        'overall diversity': overall_diversity_mean,
        'Contour coefficient': silhouette,
        'PCA explains variance ratio': explained_variance
    }

    print(f"Analysis complete: {os.path.basename(dataset_path)}")
    return results, embeddings_2d, sample_labels_np, all_embeddings_np, all_original_labels

# --- Plotting Functions (restored) ---
def plot_results(embeddings_2d, labels, dataset_name, output_dir):
    if embeddings_2d is None or len(embeddings_2d) == 0 or labels is None or len(labels) == 0:
        print(f"No valid data for PCA plot ({dataset_name}).")
        return
    plt.figure(figsize=(12, 10))
    unique_labels = sorted(list(set(labels)))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))
    label_to_color = {label: color for label, color in zip(unique_labels, colors)}
    for label in unique_labels:
        idx = np.where(labels == label)
        if embeddings_2d.shape[1] >= 2: plt.scatter(embeddings_2d[idx, 0], embeddings_2d[idx, 1], color=label_to_color[label], label=label, alpha=0.6, s=50)
        elif embeddings_2d.shape[1] == 1: plt.scatter(embeddings_2d[idx, 0], np.zeros_like(embeddings_2d[idx, 0]), color=label_to_color[label], label=label, alpha=0.6, s=50)
        else: print(f"Incorrect PCA dimensions ({embeddings_2d.shape}), cannot plot."); plt.close(); return
    title = f'PCA Visualization - {dataset_name} (Identity Embeddings)'
    plt.title(title)
    plt.xlabel('Principal Component 1'); plt.ylabel('Principal Component 2' if embeddings_2d.shape[1] >= 2 else '')
    if len(unique_labels) <= 20: plt.legend(loc='best', fontsize='small', title='Person ID')
    else: plt.legend().set_visible(False); print(f"Too many Person IDs ({len(unique_labels)}), PCA legend hidden.")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    output_path = os.path.join(output_dir, 'pca_visualization.png')
    try: plt.savefig(output_path, dpi=300, bbox_inches='tight'); print(f"PCA visualization saved to '{output_path}'")
    except Exception as e: print(f"Error saving PCA visualization {output_path}: {e}")
    plt.close()

# --- generate_all_visualizations (restored) ---
def generate_all_visualizations(dataset_path, results, embeddings_2d, sample_labels, original_embeddings, all_original_labels, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plot_results(embeddings_2d, sample_labels, dataset_name, output_dir)
    # Add calls to other plot functions as needed

# --- print_analysis_results ---
def print_analysis_results(results, title="Dataset Quality Analysis Results"):
    print(f"\n=== {title} ===")
    print(f"1. Intra-Class Center Sim: {results.get('Intra-class central similarity', np.nan):.4f} (Higher Better)")
    print(f"2. Intra-Class Pair Sim: {results.get('Intra-class similarity', np.nan):.4f} (Higher Better)")
    print(f"3. Inter-Class Disc: {results.get('Inter-class discrimination', np.nan):.4f} (Higher Better)")
    print(f"4. Overall Diversity: {results.get('overall diversity', np.nan):.4f} (Context Dependent)")
    print(f"5. Silhouette Score: {results.get('Contour coefficient', np.nan):.4f} (Closer to 1 Better)")
    pca_var = results.get('PCA explains variance ratio', [np.nan, np.nan])
    pc1_str = f"{pca_var[0]:.4f}" if not np.isnan(pca_var[0]) else "N/A"
    pc2_str = f"{pca_var[1]:.4f}" if not np.isnan(pca_var[1]) else "N/A"
    print(f"6. PCA Explained Var Ratio:")
    print(f"   PC1: {pc1_str}")
    print(f"   PC2: {pc2_str}")

# --- Main Execution Block ---
if __name__ == "__main__":
    DATASETS_TO_PROCESS = ['DCFace', 'DigiFace', 'MDCF', 'SynFace']
    BASE_PATH = "/data2/adaface_data"
    OUTPUT_BASE_DIR = "/data2/adaface_data/dataset_reports_detailed"

    for dataset_name in DATASETS_TO_PROCESS:
        dataset_path = os.path.join(BASE_PATH, dataset_name)
        if not os.path.isdir(dataset_path): continue
        output_dir = os.path.join(OUTPUT_BASE_DIR, dataset_name); os.makedirs(output_dir, exist_ok=True)

        results, embeddings_2d, sample_labels, original_embeddings, all_original_labels = analyze_face_dataset(dataset_path)

        print_analysis_results(results, title=f"{dataset_name} Analysis Results")
        generate_all_visualizations(dataset_path, results, embeddings_2d, sample_labels, original_embeddings, all_original_labels, dataset_name, output_dir)

        txt_filepath = os.path.join(output_dir, f"report_{dataset_name}.txt")
        with open(txt_filepath, "w", encoding='utf-8') as f:
            sys.stdout = f
            print_analysis_results(results, title=f"{dataset_name} Analysis Results")
        sys.stdout = sys.__stdout__
        print(f"Report saved to '{txt_filepath}'")

        json_filepath = os.path.join(output_dir, "detailed_analysis_results.json")
        with open(json_filepath, "w", encoding='utf-8') as f:
            json.dump(make_serializable({"dataset_name": dataset_name, "results": results}), f, indent=4, ensure_ascii=False)
        print(f"Detailed results saved to '{json_filepath}'")

        gc.collect()
