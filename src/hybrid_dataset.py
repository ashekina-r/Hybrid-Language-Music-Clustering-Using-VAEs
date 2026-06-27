import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
import librosa
from typing import Optional, Tuple, List, Dict
from tqdm import tqdm
import re

from . import config


class HybridMusicDataset(Dataset):
    def __init__(self, 
                 audio_features: np.ndarray,
                 lyrics_embeddings: Optional[np.ndarray],
                 genre_labels: np.ndarray,
                 language_labels: np.ndarray,
                 metadata: List[Dict],
                 flatten_audio: bool = True):
        self.has_lyrics = lyrics_embeddings is not None
        
        if flatten_audio and len(audio_features.shape) > 2:
            self.audio_features = torch.FloatTensor(
                audio_features.reshape(audio_features.shape[0], -1)
            )
        elif len(audio_features.shape) == 3:
            self.audio_features = torch.FloatTensor(audio_features).unsqueeze(1)
        else:
            self.audio_features = torch.FloatTensor(audio_features)
        
        if self.has_lyrics:
            self.lyrics_embeddings = torch.FloatTensor(lyrics_embeddings)
        else:
            self.lyrics_embeddings = torch.zeros(len(audio_features), 100)
        
        self.genre_labels = torch.LongTensor(genre_labels)
        self.language_labels = torch.LongTensor(language_labels)
        self.metadata = metadata
        
    def __len__(self):
        return len(self.genre_labels)
    
    def __getitem__(self, idx):
        return {
            'audio': self.audio_features[idx],
            'lyrics': self.lyrics_embeddings[idx],
            'genre': self.genre_labels[idx],
            'language': self.language_labels[idx]
        }
    
    def get_combined_features(self, idx):
        audio = self.audio_features[idx].flatten()
        lyrics = self.lyrics_embeddings[idx]
        return torch.cat([audio, lyrics])


def extract_lyrics_embeddings(lyrics_dir: Path, 
                              method: str = 'tfidf',
                              max_features: int = 100) -> Tuple[Dict[str, np.ndarray], object]:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    
    lyrics_texts = {}
    lyrics_files = {}
    
    if lyrics_dir.exists():
        for genre_dir in lyrics_dir.iterdir():
            if genre_dir.is_dir():
                for lyrics_file in genre_dir.glob("*.txt"):
                    try:
                        with open(lyrics_file, 'r', encoding='utf-8') as f:
                            text = f.read()
                            lines = text.split('\n')
                            content_lines = [l for l in lines if not l.startswith(('Title:', 'Artist:', 'Genre:', 'Language:', '==='))]
                            clean_text = ' '.join(content_lines)
                            
                            key = f"{genre_dir.name}/{lyrics_file.stem}"
                            lyrics_texts[key] = clean_text
                            lyrics_files[key] = str(lyrics_file)
                    except Exception as e:
                        print(f"Error reading {lyrics_file}: {e}")
    
    if not lyrics_texts:
        print("No lyrics found!")
        return {}, None
    
    texts = list(lyrics_texts.values())
    keys = list(lyrics_texts.keys())
    
    if method == 'tfidf':
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    else:
        vectorizer = CountVectorizer(max_features=max_features, stop_words='english')
    
    try:
        embeddings = vectorizer.fit_transform(texts).toarray()
        embeddings_dict = {keys[i]: embeddings[i] for i in range(len(keys))}
        print(f"Extracted embeddings for {len(embeddings_dict)} lyrics files")
        print(f"Embedding dimension: {embeddings.shape[1]}")
        return embeddings_dict, vectorizer
    except Exception as e:
        print(f"Error extracting embeddings: {e}")
        return {}, None


def load_hybrid_dataset(
    english_data_dir: Optional[Path] = None,
    bangla_data_dir: Optional[Path] = None,
    english_lyrics_dir: Optional[Path] = None,
    bangla_lyrics_dir: Optional[Path] = None,
    feature_type: str = 'mfcc',
    max_samples_per_genre: int = 50,
    include_lyrics: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, List[Dict], List[str]]:
    if english_data_dir is None:
        english_data_dir = config.DATA_DIR / "gtzan"
    if bangla_data_dir is None:
        bangla_data_dir = config.DATA_DIR / "bangla"
    if english_lyrics_dir is None:
        english_lyrics_dir = english_data_dir / "lyrics"
    if bangla_lyrics_dir is None:
        bangla_lyrics_dir = bangla_data_dir / "lyrics"
    
    all_audio_features = []
    all_genre_labels = []
    all_language_labels = []  # 0=English, 1=Bangla
    all_metadata = []
    genre_mapping = {}
    
    lyrics_embeddings_dict = {}
    if include_lyrics:
        print("\n[Extracting Lyrics Embeddings]")
        if english_lyrics_dir.exists():
            eng_emb, _ = extract_lyrics_embeddings(english_lyrics_dir)
            for k, v in eng_emb.items():
                lyrics_embeddings_dict[f"english/{k}"] = v
        if bangla_lyrics_dir.exists():
            ban_emb, _ = extract_lyrics_embeddings(bangla_lyrics_dir)
            for k, v in ban_emb.items():
                lyrics_embeddings_dict[f"bangla/{k}"] = v
    
    if lyrics_embeddings_dict:
        embed_dim = len(next(iter(lyrics_embeddings_dict.values())))
    else:
        embed_dim = 100
    
    all_lyrics_embeddings = []
    
    def process_language_data(data_dir: Path, language: str, language_id: int):
        nonlocal genre_mapping
        
        if not data_dir.exists():
            print(f"Warning: {language} data directory not found: {data_dir}")
            return
        
        genre_folders = [d for d in data_dir.iterdir() 
                        if d.is_dir() and d.name not in ['lyrics', 'gtzan_repo']]
        
        print(f"\n[Processing {language} songs from {data_dir}]")
        print(f"Found genres: {[g.name for g in genre_folders]}")
        
        for genre_dir in genre_folders:
            genre_name = f"{language}_{genre_dir.name}"
            
            if genre_name not in genre_mapping:
                genre_mapping[genre_name] = len(genre_mapping)
            genre_id = genre_mapping[genre_name]
            
            audio_extensions = ['.wav', '.mp3', '.webm', '.m4a', '.opus', '.au', '.flac']
            audio_files = []
            for ext in audio_extensions:
                audio_files.extend(list(genre_dir.glob(f"*{ext}")))
            
            audio_files = sorted(audio_files)[:max_samples_per_genre]
            print(f"  {genre_dir.name}: {len(audio_files)} files")
            
            for audio_file in tqdm(audio_files, desc=f"  {genre_dir.name}", leave=False):
                try:
                    y, sr = librosa.load(
                        str(audio_file), 
                        sr=config.SAMPLE_RATE, 
                        duration=config.DURATION
                    )
                    
                    target_length = config.SAMPLE_RATE * config.DURATION
                    if len(y) < target_length:
                        y = np.pad(y, (0, target_length - len(y)))
                    else:
                        y = y[:target_length]
                    
                    if feature_type == 'mfcc':
                        features = librosa.feature.mfcc(
                            y=y, sr=sr, 
                            n_mfcc=config.N_MFCC,
                            hop_length=config.HOP_LENGTH
                        )
                        features = (features - np.mean(features)) / (np.std(features) + 1e-8)
                    else:
                        features = librosa.feature.melspectrogram(
                            y=y, sr=sr,
                            n_mels=config.N_MELS,
                            hop_length=config.HOP_LENGTH,
                            n_fft=config.N_FFT
                        )
                        features = librosa.power_to_db(features, ref=np.max)
                        features = (features - features.min()) / (features.max() - features.min() + 1e-8)
                    
                    all_audio_features.append(features)
                    all_genre_labels.append(genre_id)
                    all_language_labels.append(language_id)
                    
                    lyrics_key = f"{language}/{genre_dir.name}/{audio_file.stem}"
                    if lyrics_key in lyrics_embeddings_dict:
                        all_lyrics_embeddings.append(lyrics_embeddings_dict[lyrics_key])
                    else:
                        all_lyrics_embeddings.append(np.zeros(embed_dim))
                    
                    all_metadata.append({
                        'file': str(audio_file),
                        'genre': genre_dir.name,
                        'language': language,
                        'has_lyrics': lyrics_key in lyrics_embeddings_dict
                    })
                    
                except Exception as e:
                    print(f"    Error processing {audio_file.name}: {e}")
    
    process_language_data(english_data_dir, 'english', 0)
    process_language_data(bangla_data_dir, 'bangla', 1)
    
    if not all_audio_features:
        raise ValueError("No audio files found!")
    
    audio_features = np.array(all_audio_features)
    genre_labels = np.array(all_genre_labels)
    language_labels = np.array(all_language_labels)
    lyrics_embeddings = np.array(all_lyrics_embeddings) if all_lyrics_embeddings else None
    
    genre_names = [None] * len(genre_mapping)
    for name, idx in genre_mapping.items():
        genre_names[idx] = name
    
    print(f"\n[Dataset Summary]")
    print(f"Total samples: {len(genre_labels)}")
    print(f"Audio feature shape: {audio_features.shape}")
    if lyrics_embeddings is not None:
        print(f"Lyrics embedding shape: {lyrics_embeddings.shape}")
    print(f"English samples: {sum(language_labels == 0)}")
    print(f"Bangla samples: {sum(language_labels == 1)}")
    print(f"Genres: {genre_names}")
    
    return audio_features, lyrics_embeddings, genre_labels, language_labels, all_metadata, genre_names


def get_hybrid_data_loaders(
    feature_type: str = 'mfcc',
    batch_size: int = 32,
    train_split: float = 0.8,
    include_lyrics: bool = True,
    flatten_audio: bool = True,
    max_samples_per_genre: int = 50
) -> Tuple[DataLoader, DataLoader, HybridMusicDataset, HybridMusicDataset, List[str]]:
    audio_features, lyrics_embeddings, genre_labels, language_labels, metadata, genre_names = \
        load_hybrid_dataset(
            feature_type=feature_type,
            include_lyrics=include_lyrics,
            max_samples_per_genre=max_samples_per_genre
        )
    
    np.random.seed(config.RANDOM_SEED)
    indices = np.random.permutation(len(genre_labels))
    split_idx = int(len(indices) * train_split)
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    train_dataset = HybridMusicDataset(
        audio_features=audio_features[train_idx],
        lyrics_embeddings=lyrics_embeddings[train_idx] if lyrics_embeddings is not None else None,
        genre_labels=genre_labels[train_idx],
        language_labels=language_labels[train_idx],
        metadata=[metadata[i] for i in train_idx],
        flatten_audio=flatten_audio
    )
    
    test_dataset = HybridMusicDataset(
        audio_features=audio_features[test_idx],
        lyrics_embeddings=lyrics_embeddings[test_idx] if lyrics_embeddings is not None else None,
        genre_labels=genre_labels[test_idx],
        language_labels=language_labels[test_idx],
        metadata=[metadata[i] for i in test_idx],
        flatten_audio=flatten_audio
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False
    )
    
    return train_loader, test_loader, train_dataset, test_dataset, genre_names


def collate_hybrid_batch(batch):
    audio = torch.stack([item['audio'] for item in batch])
    lyrics = torch.stack([item['lyrics'] for item in batch])
    genre = torch.stack([item['genre'] for item in batch])
    language = torch.stack([item['language'] for item in batch])
    
    return {
        'audio': audio,
        'lyrics': lyrics,
        'genre': genre,
        'language': language
    }
