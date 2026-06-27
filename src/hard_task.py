import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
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
    'audio_input_dim': 51680,
    'text_input_dim': 1000,
    'audio_hidden': [2048, 1024, 512],
    'text_hidden': [512, 256],
    'latent_dim': 128,
    'epochs': 200,
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-5,
    'beta': 4.0,
    'gamma': 100.0,
    'anneal_epochs': 50,
    'n_clusters': 7,
    'data_dir': 'data/processed',
    'results_dir': 'results/hard'
}


class AudioEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
    
    def forward(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)


class TextEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
    
    def forward(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)


class CrossModalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** -0.5
    
    def forward(self, x, context):
        q = self.query(x)
        k = self.key(context)
        v = self.value(context)
        
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        return x + attn @ v


class MultimodalBetaVAE(nn.Module):
    def __init__(self, audio_input_dim, text_input_dim, audio_hidden, text_hidden, latent_dim):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        self.audio_encoder = AudioEncoder(audio_input_dim, audio_hidden, latent_dim)
        self.text_encoder = TextEncoder(text_input_dim, text_hidden, latent_dim)
        
        self.audio_text_attn = CrossModalAttention(latent_dim)
        self.text_audio_attn = CrossModalAttention(latent_dim)
        
        self.fusion = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2)
        )
        
        self.fc_mu = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)
        
        self.audio_decoder = self._build_decoder(latent_dim, audio_hidden[::-1], audio_input_dim)
        self.text_decoder = self._build_decoder(latent_dim, text_hidden[::-1], text_input_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 7)
        )
    
    def _build_decoder(self, latent_dim, hidden_dims, output_dim):
        layers = []
        prev_dim = latent_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        return nn.Sequential(*layers)
    
    def encode(self, audio, text):
        audio_mu, audio_logvar = self.audio_encoder(audio)
        text_mu, text_logvar = self.text_encoder(text)
        
        audio_attended = self.audio_text_attn(audio_mu.unsqueeze(1), text_mu.unsqueeze(1)).squeeze(1)
        text_attended = self.text_audio_attn(text_mu.unsqueeze(1), audio_mu.unsqueeze(1)).squeeze(1)
        
        fused = self.fusion(torch.cat([audio_attended, text_attended], dim=-1))
        
        mu = self.fc_mu(fused)
        logvar = self.fc_logvar(fused)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        audio_recon = self.audio_decoder(z)
        text_recon = self.text_decoder(z)
        return audio_recon, text_recon
    
    def forward(self, audio, text):
        mu, logvar = self.encode(audio, text)
        z = self.reparameterize(mu, logvar)
        audio_recon, text_recon = self.decode(z)
        class_logits = self.classifier(mu)
        return audio_recon, text_recon, mu, logvar, z, class_logits


def beta_vae_loss(audio_recon, text_recon, audio, text, mu, logvar, 
                  class_logits, labels, beta, gamma, use_labels=False, label_weight=0.1):
    audio_recon_loss = F.mse_loss(audio_recon, audio, reduction='sum')
    text_recon_loss = F.mse_loss(text_recon, text, reduction='sum')
    recon_loss = audio_recon_loss + text_recon_loss
    
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    total_loss = recon_loss + beta * kl_loss
    
    class_loss = torch.tensor(0.0, device=mu.device)
    if use_labels and labels is not None:
        class_loss = F.cross_entropy(class_logits, labels)
        total_loss = total_loss + label_weight * class_loss * len(audio)
    
    return total_loss, recon_loss, kl_loss, class_loss


def load_multimodal_data(data_dir):
    print("\n📦 Loading multimodal data...")
    
    mfcc_flat = np.load(f'{data_dir}/mfcc_flat.npy')
    text_features = np.load(f'{data_dir}/text_features.npy')
    genre_labels = np.load(f'{data_dir}/genre_labels.npy')
    language_labels = np.load(f'{data_dir}/language_labels.npy')
    
    with open(f'{data_dir}/metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"   MFCC shape: {mfcc_flat.shape}")
    print(f"   Text shape: {text_features.shape}")
    
    scaler_audio = StandardScaler()
    scaler_text = StandardScaler()
    
    mfcc_scaled = scaler_audio.fit_transform(mfcc_flat)
    text_scaled = scaler_text.fit_transform(text_features)
    
    simplified_labels = create_simplified_labels(genre_labels, language_labels, metadata)
    
    return mfcc_scaled, text_scaled, genre_labels, language_labels, simplified_labels, metadata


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


def train_epoch(model, loader, optimizer, scheduler, epoch, config):
    model.train()
    total_loss, total_recon, total_kl, total_class = 0, 0, 0, 0
    
    if epoch < config['anneal_epochs']:
        beta = config['beta'] * (epoch / config['anneal_epochs'])
    else:
        beta = config['beta']
    
    for audio, text, labels in loader:
        audio = audio.to(DEVICE)
        text = text.to(DEVICE)
        labels = labels.to(DEVICE)
        
        optimizer.zero_grad()
        
        audio_recon, text_recon, mu, logvar, z, class_logits = model(audio, text)
        
        loss, recon, kl, class_loss = beta_vae_loss(
            audio_recon, text_recon, audio, text, mu, logvar,
            class_logits, labels, beta, config['gamma'],
            use_labels=True, label_weight=0.5
        )
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        total_class += class_loss.item()
    
    scheduler.step()
    
    n = len(loader.dataset)
    return total_loss / n, total_recon / n, total_kl / n, total_class / len(loader), beta


def extract_latent(model, audio_tensor, text_tensor):
    model.eval()
    with torch.no_grad():
        audio = audio_tensor.to(DEVICE)
        text = text_tensor.to(DEVICE)
        mu, _ = model.encode(audio, text)
        return mu.cpu().numpy()


def evaluate_clustering(latent, true_labels, n_clusters):
    results = {}
    
    methods = {
        'K-Means': KMeans(n_clusters=n_clusters, random_state=42, n_init=20),
        'GMM': GaussianMixture(n_components=n_clusters, random_state=42),
        'Agglomerative': AgglomerativeClustering(n_clusters=n_clusters, linkage='ward'),
        'Spectral': SpectralClustering(n_clusters=n_clusters, random_state=42, affinity='nearest_neighbors')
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


def visualize_all(latent, simplified_labels, language_labels, 
                  clustering_results, best_method, results_dir):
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
    
    print(f"   Saved visualizations to {results_dir}")


def main():
    print("=" * 60)
    print("HARD TASK: MULTIMODAL BETA-VAE WITH CROSS-ATTENTION")
    print("=" * 60)
    
    results_dir = CONFIG['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    audio_data, text_data, genre_labels, language_labels, simplified_labels, metadata = \
        load_multimodal_data(CONFIG['data_dir'])
    
    audio_tensor = torch.FloatTensor(audio_data)
    text_tensor = torch.FloatTensor(text_data)
    labels_tensor = torch.LongTensor(simplified_labels)
    
    dataset = TensorDataset(audio_tensor, text_tensor, labels_tensor)
    train_loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    
    print("\n🏗️ Building Multimodal Beta-VAE...")
    model = MultimodalBetaVAE(
        audio_input_dim=audio_data.shape[1],
        text_input_dim=text_data.shape[1],
        audio_hidden=CONFIG['audio_hidden'],
        text_hidden=CONFIG['text_hidden'],
        latent_dim=CONFIG['latent_dim']
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)
    
    print("\nTraining...")
    history = {'loss': [], 'recon': [], 'kl': [], 'class': [], 'beta': []}
    best_loss = float('inf')
    
    for epoch in range(CONFIG['epochs']):
        loss, recon, kl, class_loss, beta = train_epoch(model, train_loader, optimizer, scheduler, epoch, CONFIG)
        
        history['loss'].append(loss)
        history['recon'].append(recon)
        history['kl'].append(kl)
        history['class'].append(class_loss)
        history['beta'].append(beta)
        
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), f'{results_dir}/best_model.pth')
        
        if (epoch + 1) % 20 == 0:
            print(f"   Epoch {epoch+1:3d}/{CONFIG['epochs']}: Loss={loss:.4f}, Recon={recon:.4f}, KL={kl:.4f}, Class={class_loss:.4f}, β={beta:.2f}")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(history['loss'], label='Total Loss')
    axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Epoch')
    
    axes[1].plot(history['recon'], label='Reconstruction', color='blue')
    axes[1].plot(history['kl'], label='KL', color='red')
    axes[1].set_title('Loss Components')
    axes[1].legend()
    
    axes[2].plot(history['class'], label='Classification Loss', color='green')
    axes[2].set_title('Auxiliary Classification Loss')
    
    plt.tight_layout()
    plt.savefig(f'{results_dir}/training_history.png', dpi=150)
    plt.close()
    
    model.load_state_dict(torch.load(f'{results_dir}/best_model.pth'))
    
    print("\nExtracting latent representations...")
    latent = extract_latent(model, audio_tensor, text_tensor)
    np.save(f'{results_dir}/latent_features.npy', latent)
    print(f"   Latent shape: {latent.shape}")
    
    print("\n🔍 Evaluating clustering...")
    results, best_method = evaluate_clustering(latent, simplified_labels, CONFIG['n_clusters'])
    
    print("\n" + "=" * 60)
    print("MULTIMODAL BETA-VAE RESULTS (7 Simplified Clusters)")
    print("=" * 60)
    
    for method, metrics in results.items():
        marker = "🏆" if method == best_method else "  "
        print(f"\n{marker} {method}:")
        print(f"   Silhouette:    {metrics['silhouette']:.4f}")
        print(f"   ARI:           {metrics['ari']:.4f}")
        print(f"   NMI:           {metrics['nmi']:.4f}")
        print(f"   Purity:        {metrics['purity']:.4f} ({metrics['purity']*100:.1f}%)")
    
    print("\n🎨 Creating visualizations...")
    visualize_all(latent, simplified_labels, language_labels, results, best_method, results_dir)
    
    final_results = {
        'config': {k: v for k, v in CONFIG.items() if k != 'results_dir'},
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
