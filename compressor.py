import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_grayscale_image(image_path: str) -> np.ndarray:
    """Load an image from disk, convert to grayscale, and normalize pixel values to [0, 1]."""
    img = Image.open(image_path).convert('L')
    return np.asarray(img, dtype=np.float64) / 255.0


def compute_svd_scratch(A: np.ndarray):
    """
    Compute the Singular Value Decomposition (A = U @ diag(S) @ Vt) 
    from scratch using the eigendecomposition of the Gram matrix (A^T @ A).
    """
    ATA = A.T @ A
    
    eigenvalues, V = np.linalg.eigh(ATA)

    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[sorted_idx], 0.0)  # clamp tiny negative numerical noise
    V = V[:, sorted_idx]

    singular_values = np.sqrt(eigenvalues)

    valid_mask = singular_values > 1e-10
    S = singular_values[valid_mask]
    V = V[:, valid_mask]

    U = (A @ V) / S

    return U, S, V.T


def reconstruct_rank_k(U: np.ndarray, S: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    """Reconstruct a low-rank approximation of the original matrix using the top k components."""
    k = min(k, len(S))
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    Vt_k = Vt[:k, :]
    return U_k @ S_k @ Vt_k


def compute_metrics(original: np.ndarray, reconstructed: np.ndarray, k: int):
    """Calculate the relative Frobenius reconstruction error and storage reduction ratio."""
    fro_error = np.linalg.norm(original - reconstructed, 'fro') / np.linalg.norm(original, 'fro')
    
    m, n = original.shape
    raw_size = m * n
    compressed_size = k * (m + n + 1)
    space_saved = 1.0 - (compressed_size / raw_size)
    
    return fro_error, space_saved


def plot_compression_results(original: np.ndarray, U: np.ndarray, S: np.ndarray, Vt: np.ndarray, ranks=(5, 20, 50, 100)):
    """Visualize the original image alongside its rank-k approximations."""
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(16, 5))
    
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title(f"Original\n({original.shape[0]}x{original.shape[1]})")
    axes[0].axis('off')
    
    for idx, k in enumerate(ranks):
        rec = reconstruct_rank_k(U, S, Vt, k)
        rec = np.clip(rec, 0.0, 1.0)
        err, saved = compute_metrics(original, rec, k)
        
        axes[idx + 1].imshow(rec, cmap='gray')
        axes[idx + 1].set_title(f"Rank k={k}\nSaved: {saved*100:.1f}%\nError: {err*100:.1f}%")
        axes[idx + 1].axis('off')
        
    plt.tight_layout()
    plt.show()

def compute_pca_scratch(X:np.ndarray, n_components : int ):
    """
    Perforn principal component analysis (PCA) from scratch usinf SVD.
    Returns the projected data, principal components, mean vector, and explained variance ratio.
    """
    #1. center the data by subtracing the feature-wise mean 
    mean = np.mean(X , axis=0)
    X_centered = X - mean

    #2. apply SVD on the centered matrix 
    _, S, VT = compute_svd_scratch(X_centered)

    #3. Compute the explained variance ratio for each component 
    eigenvalues = S ** 2
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)

    #4. Project the data onto the top k principal components 
    components = VT[:n_components]
    X_projected = X_centered @ components.T

    return X_projected,components,mean,explained_variance_ratio

def plot_explained_variance(explained_variance_ratio: np.ndarray, threshold: float = 0.95):
    """Plot the cumulative explained variance to determine the optimal number of components."""
    cumulative_variance = np.cumsum(explained_variance_ratio)
    k_optimal = np.argmax(cumulative_variance >= threshold) + 1

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance * 100, linewidth=2)
    plt.axhline(y=threshold * 100, color='r', linestyle='--', label=f'{int(threshold*100)}% Variance Threshold')
    plt.axvline(x=k_optimal, color='g', linestyle='--', label=f'Optimal k = {k_optimal}')
    
    plt.title("Cumulative Explained Variance (PCA)")
    plt.xlabel("Number of Principal Components (k)")
    plt.ylabel("Cumulative Variance Explained (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def load_rgb_image(image_path: str) -> np.ndarray:
    """Load an image in RGB format and normalize pixel values to [0, 1]."""
    img = Image.open(image_path).convert('RGB')
    return np.asarray(img, dtype=np.float64) / 255.0


def compress_rgb_image(rgb_img: np.ndarray, k: int) -> np.ndarray:
    """Apply rank-k SVD compression independently across Red, Green, and Blue channels."""
    channels_reconstructed = []
    for c in range(3):  # 0: Red, 1: Green, 2: Blue
        U, S, Vt = compute_svd_scratch(rgb_img[:, :, c])
        rec_channel = reconstruct_rank_k(U, S, Vt, k)
        channels_reconstructed.append(rec_channel)
    
    # Stack the 3 channels back into an (H, W, 3) RGB image
    rgb_reconstructed = np.stack(channels_reconstructed, axis=-1)
    return np.clip(rgb_reconstructed, 0.0, 1.0)


def plot_rgb_compression(original_rgb: np.ndarray, ranks=(5, 20, 50, 100)):
    """Visualize color image compression across multiple rank-k approximations."""
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(16, 5))
    
    axes[0].imshow(original_rgb)
    axes[0].set_title(f"Original RGB\n({original_rgb.shape[0]}x{original_rgb.shape[1]}x3)")
    axes[0].axis('off')
    
    for idx, k in enumerate(ranks):
        rec_rgb = compress_rgb_image(original_rgb, k)
        err, saved = compute_metrics(original_rgb[:, :, 0], rec_rgb[:, :, 0], k)
        
        axes[idx + 1].imshow(rec_rgb)
        axes[idx + 1].set_title(f"Rank k={k}\nSaved: {saved*100:.1f}%")
        axes[idx + 1].axis('off')
        
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":

    toy_matrix = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0]
    ], dtype=np.float64)

    U_toy, S_toy, Vt_toy = compute_svd_scratch(toy_matrix)
    rec_toy = reconstruct_rank_k(U_toy, S_toy, Vt_toy, k=len(S_toy))
    print(f"Toy Matrix Max Reconstruction Error: {np.max(np.abs(toy_matrix - rec_toy)):.2e}")

    img = load_grayscale_image("sample.jpg")
    U, S, Vt = compute_svd_scratch(img)
    plot_compression_results(img, U, S, Vt)
    img = load_grayscale_image("sample.jpg")
    _, _, _, var_ratio = compute_pca_scratch(img, n_components=50)
    plot_explained_variance(var_ratio, threshold=0.95)

    rgb_img = load_rgb_image("sample.jpg")
    plot_rgb_compression(rgb_img)