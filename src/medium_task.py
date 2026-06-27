import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

CONFIG = {
    'latent_dim': 256,
    'epochs': 150,
    'batch_size': 16,
    'learning_rate': 3e-4,
    'weight_decay': 1e-5,
    'n_clusters': 7,
    'data_dir': 'data/processed',
    'results_dir': 'results/medium'
}


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.2)
        x = self.bn2(self.conv2(x))
        return F.leaky_relu(x + residual, 0.2)


class OptimizedConvVAE(nn.Module):
    def __init__(self, input_shape=(128, 1292), latent_dim=256):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            ResidualBlock(32),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            ResidualBlock(64),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            ResidualBlock(128),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            ResidualBlock(256),
            
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
        )
        
        self.flat_size = 512 * 4 * 40
        
        self.fc_mu = nn.Linear(self.flat_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_size, latent_dim)
        
        self.fc_decode = nn.Linear(latent_dim, self.flat_size)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 512, 4, 40)
        return self.decoder(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    if recon_x.shape != x.shape:
        recon_x = F.interpolate(recon_x, size=x.shape[2:], mode='bilinear', align_corners=False)
    
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def load_data(data_dir):
    print("\n📦 Loading mel-spectrograms...")
    
    mel_specs = np.load(f'{data_dir}/mel_spectrograms.npy')
    genre_labels = np.load(f'{data_dir}/genre_labels.npy')
    language_labels = np.load(f'{data_dir}/language_labels.npy')
    
    with open(f'{data_dir}/metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"   Shape: {mel_specs.shape}")
    
    mel_specs = (mel_specs - mel_specs.min()) / (mel_specs.max() - mel_specs.min() + 1e-8)
    mel_specs = mel_specs[:, np.newaxis, :, :]
    
    simplified_labels = create_simplified_labels(genre_labels, language_labels, metadata)
    
    print(f"   Normalized shape: {mel_specs.shape}")
    
    return mel_specs, genre_labels, language_labels, simplified_labels, metadata


def create_simplified_labels(genre_labels, language_labels, metadata):
    simplified = np.zeros_like(genre_labels)
    idx_to_genre = metadata['idx_to_genre']
    
    for i, (genre_idx, lang) in enumerate(zip(genre_labels, language_labels)):
        genre = idx_to_genre[str(genre_idx)]
        
        if lang == 0:  # English
            if genre in ['electronic', 'experimental']:
                simplified[i] = 0
            elif genre in ['rock', 'pop']:
                simplified[i] = 1
            elif genre in ['hip_hop', 'international']:
                simplified[i] = 2
            elif genre == 'folk':
                simplified[i] = 3
            else:
                simplified[i] = 1
        else:  # Bangla
            if genre in ['rabindra_sangeet', 'nazrul_geeti']:
                simplified[i] = 4
            elif genre in ['band', 'rock_pop', 'film']:
                simplified[i] = 5
            elif genre in ['folk', 'adhunik']:
                simplified[i] = 6
            else:
                simplified[i] = 5
    
    return simplified


def train_epoch(model, loader, optimizer, scheduler, beta):
    model.train()
    total_loss, total_recon, total_kl = 0, 0, 0
    
    for data, in loader:
        data = data.to(DEVICE)
        optimizer.zero_grad()
        
        recon, mu, logvar, z = model(data)
        loss, recon_loss, kl_loss = vae_loss(recon, data, mu, logvar, beta)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
    
    n = len(loader.dataset)
    return total_loss / n, total_recon / n, total_kl / n


def extract_latent(model, data_tensor):
    model.eval()
    latents = []
    
    with torch.no_grad():
        loader = DataLoader(TensorDataset(data_tensor), batch_size=32)
        for batch, in loader:
            batch = batch.to(DEVICE)
            mu, _ = model.encode(batch)
            latents.append(mu.cpu().numpy())
    
    return np.vstack(latents)


def evaluate_clustering(latent, true_labels, n_clusters):
    results = {}
    
    methods = {
        'K-Means': KMeans(n_clusters=n_clusters, random_state=42, n_init=20),
        'GMM': GaussianMixture(n_components=n_clusters, random_state=42),
        'Agglomerative': AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    }
    
    best_method, best_ari = None, -1
    
    for name, clusterer in methods.items():
        try:
            pred = clusterer.fit_predict(latent)
            
            results[name] = {
                'silhouette': silhouette_score(latent, pred),
                'calinski_harabasz': calinski_harabasz_score(latent, pred),
                'davies_bouldin': davies_bouldin_score(latent, pred),
                'ari': adjusted_rand_score(true_labels, pred),
                'nmi': normalized_mutual_info_score(true_labels, pred),
                'purity': np.sum(np.max(confusion_matrix(true_labels, pred), axis=0)) / len(true_labels),
                'predictions': pred
            }
            
            if results[name]['ari'] > best_ari:
                best_ari = results[name]['ari']
                best_method = name
                
        except Exception as e:
            print(f"   Warning: {name} failed - {e}")
    
    return results, best_method


def visualize_all(latent, genre_labels, simplified_labels, language_labels, 
                  clustering_results, best_method, results_dir, model, data_tensor):
    os.makedirs(results_dir, exist_ok=True)
    
    print("   Computing t-SNE...")
    tsne_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(latent)
    
    print("   Computing UMAP...")
    umap_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(latent)
    
    cluster_names = ['EN: Electronic', 'EN: Rock/Pop', 'EN: Hip-Hop', 'EN: Folk',
                     'BN: Classical', 'BN: Modern', 'BN: Traditional']
    palette = sns.color_palette("husl", 7)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    ax = axes[0, 0]
    for i in range(7):
        mask = simplified_labels == i
        ax.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], c=[palette[i]], 
                   label=cluster_names[i], alpha=0.7, s=40)
    ax.set_title('t-SNE: Ground Truth (7 Clusters)', fontsize=12)
    ax.legend(fontsize=8, loc='upper right')
    
    ax = axes[0, 1]
    for i, lang in enumerate(['English', 'Bangla']):
        mask = language_labels == i
        ax.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], 
                   c=['#FF6B6B' if i == 0 else '#4ECDC4'], label=lang, alpha=0.7, s=40)
    ax.set_title('t-SNE: By Language', fontsize=12)
    ax.legend()
    
    ax = axes[0, 2]
    pred = clustering_results[best_method]['predictions']
    for i in range(7):
        mask = pred == i
        ax.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], c=[palette[i]], 
                   label=f'Cluster {i}', alpha=0.7, s=40)
    ax.set_title(f't-SNE: {best_method} Clusters', fontsize=12)
    ax.legend(fontsize=8)
    
    ax = axes[1, 0]
    for i in range(7):
        mask = simplified_labels == i
        ax.scatter(umap_2d[mask, 0], umap_2d[mask, 1], c=[palette[i]], 
                   label=cluster_names[i], alpha=0.7, s=40)
    ax.set_title('UMAP: Ground Truth (7 Clusters)', fontsize=12)
    ax.legend(fontsize=8, loc='upper right')
    
    ax = axes[1, 1]
    cm = confusion_matrix(simplified_labels, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=[f'C{i}' for i in range(7)],
                yticklabels=[c[:10] for c in cluster_names])
    ax.set_title(f'Confusion Matrix: {best_method}', fontsize=12)
    
    ax = axes[1, 2]
    methods = list(clustering_results.keys())
    x = np.arange(len(methods))
    width = 0.25
    
    aris = [clustering_results[m]['ari'] for m in methods]
    nmis = [clustering_results[m]['nmi'] for m in methods]
    purs = [clustering_results[m]['purity'] for m in methods]
    
    ax.bar(x - width, aris, width, label='ARI', color='#3498db')
    ax.bar(x, nmis, width, label='NMI', color='#2ecc71')
    ax.bar(x + width, purs, width, label='Purity', color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45)
    ax.set_title('Clustering Metrics', fontsize=12)
    ax.legend()
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f'{results_dir}/full_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    model.eval()
    with torch.no_grad():
        sample_idx = np.random.choice(len(data_tensor), 8, replace=False)
        samples = data_tensor[sample_idx].to(DEVICE)
        recon, _, _, _ = model(samples)
        
        if recon.shape != samples.shape:
            recon = F.interpolate(recon, size=samples.shape[2:], mode='bilinear', align_corners=False)
        
        samples = samples.cpu().numpy()
        recon = recon.cpu().numpy()
    
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for i in range(4):
        axes[i, 0].imshow(samples[i, 0], aspect='auto', cmap='viridis')
        axes[i, 0].set_title(f'Original {i+1}')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(recon[i, 0], aspect='auto', cmap='viridis')
        axes[i, 1].set_title(f'Reconstructed {i+1}')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(samples[i+4, 0], aspect='auto', cmap='viridis')
        axes[i, 2].set_title(f'Original {i+5}')
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(recon[i+4, 0], aspect='auto', cmap='viridis')
        axes[i, 3].set_title(f'Reconstructed {i+5}')
        axes[i, 3].axis('off')
    
    plt.suptitle('Mel-Spectrogram Reconstructions', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{results_dir}/reconstructions.png', dpi=150)
    plt.close()
    
    print(f"   Saved visualizations to {results_dir}")


def main():
    print("=" * 60)
    print("MEDIUM TASK: CONV-VAE FOR MEL-SPECTROGRAM CLUSTERING")
    print("=" * 60)
    
    results_dir = CONFIG['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    mel_specs, genre_labels, language_labels, simplified_labels, metadata = load_data(CONFIG['data_dir'])
    
    data_tensor = torch.FloatTensor(mel_specs)
    dataset = TensorDataset(data_tensor)
    train_loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    
    print("\n🏗️ Building Conv-VAE...")
    model = OptimizedConvVAE(
        input_shape=(128, mel_specs.shape[3]),
        latent_dim=CONFIG['latent_dim']
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    total_steps = CONFIG['epochs'] * len(train_loader)
    scheduler = OneCycleLR(optimizer, max_lr=CONFIG['learning_rate'], total_steps=total_steps)
    
    print("\nTraining...")
    history = {'loss': [], 'recon': [], 'kl': []}
    best_loss = float('inf')
    
    for epoch in range(CONFIG['epochs']):
        beta = min(1.0, epoch / 50)  # KL annealing
        
        loss, recon, kl = train_epoch(model, train_loader, optimizer, scheduler, beta)
        history['loss'].append(loss)
        history['recon'].append(recon)
        history['kl'].append(kl)
        
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), f'{results_dir}/best_conv_vae.pth')
        
        if (epoch + 1) % 15 == 0:
            print(f"   Epoch {epoch+1:3d}/{CONFIG['epochs']}: Loss={loss:.4f}, Recon={recon:.4f}, KL={kl:.4f}, β={beta:.2f}")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history['loss'], label='Total Loss')
    ax.plot(history['recon'], label='Reconstruction')
    ax.plot(history['kl'], label='KL Divergence')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.set_title('Training History')
    plt.tight_layout()
    plt.savefig(f'{results_dir}/training_history.png', dpi=150)
    plt.close()
    
    model.load_state_dict(torch.load(f'{results_dir}/best_conv_vae.pth'))
    
    print("\nExtracting latent representations...")
    latent = extract_latent(model, data_tensor)
    np.save(f'{results_dir}/latent_features.npy', latent)
    print(f"   Latent shape: {latent.shape}")
    
    print("\n🔍 Evaluating clustering...")
    results, best_method = evaluate_clustering(latent, simplified_labels, CONFIG['n_clusters'])
    
    print("\n" + "=" * 60)
    print("CONV-VAE RESULTS (7 Simplified Clusters)")
    print("=" * 60)
    
    for method, metrics in results.items():
        marker = "🏆" if method == best_method else "  "
        print(f"\n{marker} {method}:")
        print(f"   Silhouette:    {metrics['silhouette']:.4f}")
        print(f"   ARI:           {metrics['ari']:.4f}")
        print(f"   NMI:           {metrics['nmi']:.4f}")
        print(f"   Purity:        {metrics['purity']:.4f} ({metrics['purity']*100:.1f}%)")
    
    print("\n🎨 Creating visualizations...")
    visualize_all(latent, genre_labels, simplified_labels, language_labels,
                  results, best_method, results_dir, model, data_tensor)
    
    final_results = {
        'config': CONFIG,
        'clustering_results': {
            m: {k: float(v) if isinstance(v, (np.floating, float)) else v 
                for k, v in r.items() if k != 'predictions'}
            for m, r in results.items()
        },
        'best_method': best_method
    }
    
    with open(f'{results_dir}/results.json', 'w') as f:
        json.dump(final_results, f, indent=2)


if __name__ == '__main__':
    main()
