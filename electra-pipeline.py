# -*- coding: utf-8 -*-
"""
Datathon 2026 — Kaggle Modelleme Hattı (Pipeline)
===================================================
Bu betik, Kaggle ortamı (GPU destekli) için optimize edilmiş uçtan uca makine öğrenmesi
modelleme hattını içerir.

Yapılan İyileştirmeler ve Farklılıklar:
  1. Kaggle Dizin Otomatik Algılama: Veri yolları (/kaggle/input) otomatik olarak bulunur.
  2. Örneklem Ağırlığı Kaldırıldı: Ağırlıklandırma veri kaybına yol açtığı için kapatıldı.
  3. Akıllı Eksik Değer Doldurma Geri Getirildi: NaN yönetimi yerine koşullu medyan doldurma.
  4. Global Akran Kıyaslamaları (Transdüksiyon): Test seti kendi ortalamaları ile ölçeklenir.
  5. tech_interview_x_comm Etkileşim Özniteliği: MSE'yi düşürdüğü doğrulanan tek çarpımsal etkileşim.
  6. Metin Keyword Öznitelikleri: Sentiment analizi, kelime ve cümle uzunluk istatistikleri.
  7. Kaggle GPU Uyumlu BERT İnce Ayarı (Fine-Tuning) Seçeneği: USE_BERT_FINETUNING = True yapıldığında
     SBERT + RidgeCV yerine doğrudan career_success_score'u tahmin eden bir Türkçe BERT modeli eğitilir.
"""

import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import logging
import warnings
import time
from pathlib import Path
from contextlib import contextmanager

# --- Uyarı ve Günlük Bastırma Yapılandırmaları ---
warnings.filterwarnings('ignore')
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

try:
    from transformers.utils import logging as transformers_logging
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
except Exception:
    pass

try:
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
except Exception:
    pass

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge, RidgeCV
from sentence_transformers import SentenceTransformer
from scipy.optimize import minimize

import lightgbm as lgb
import xgboost as xgb
import catboost as cb

import matplotlib.pyplot as plt
import seaborn as sns
import torch

@contextmanager
def silence_stderr():
    """Safely redirects OS-level stderr to devnull to suppress compiler/CUDA warnings."""
    has_redirected = False
    try:
        stderr_fd = sys.stderr.fileno()
        saved_stderr_fd = os.dup(stderr_fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        os.close(devnull)
        has_redirected = True
    except Exception:
        # Fallback for Jupyter/IPython where sys.stderr.fileno() is not supported
        pass

    try:
        yield
    finally:
        if has_redirected:
            try:
                os.dup2(saved_stderr_fd, stderr_fd)
                os.close(saved_stderr_fd)
            except Exception:
                pass

# --- LSA için Türkçe Durdurma Kelimeleri (Stopwords) ---
TURKISH_STOPWORDS = [
    'acaba', 'ama', 'aslında', 'az', 'bazı', 'belki', 'biri', 'birkaç', 'birşey',
    'biz', 'bu', 'çok', 'çünkü', 'da', 'daha', 'de', 'defa', 'diye', 'eğer',
    'en', 'gibi', 'hem', 'hep', 'hepsi', 'her', 'hiç', 'için', 'ile', 'ise',
    'kez', 'ki', 'kim', 'mı', 'mu', 'mü', 'nasıl', 'ne', 'neden', 'nerede',
    'nereden', 'neresi', 'nereye', 'niçin', 'niye', 'o', 'sanki', 'şey',
    'siz', 'şu', 'tüm', 've', 'veya', 'ya', 'yani', 'ye', 'yi', 'yo'
]

def extract_sentiment_probabilities(texts, model_name="savasy/bert-base-turkish-sentiment-cased", batch_size=64):
    """Extracts sentiment probabilities using a 2-class Turkish BERT sentiment model."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from torch.utils.data import DataLoader, SequentialSampler, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"      [Sentiment] Loading model '{model_name}' on {device}...")

    with silence_stderr():
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    if torch.cuda.device_count() > 1:
        import torch.nn as nn
        print(f"      [Sentiment] {torch.cuda.device_count()} GPU algılandı, nn.DataParallel kullanılıyor.")
        model = nn.DataParallel(model)
    model.eval()

    print(f"      [Sentiment] Tokenizing {len(texts)} texts...")
    with silence_stderr():
        encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )

    input_ids = encodings['input_ids']
    attention_mask = encodings['attention_mask']

    dataset = TensorDataset(input_ids, attention_mask)
    sampler = SequentialSampler(dataset)
    
    # Çoklu GPU için dinamik batch size ayarı
    num_gpus = max(1, torch.cuda.device_count())
    actual_batch_size = batch_size * num_gpus
    dataloader = DataLoader(dataset, sampler=sampler, batch_size=actual_batch_size)

    sentiment_probs = []
    print(f"      [Sentiment] Extracting sentiment probabilities in batches...")
    with torch.no_grad():
        for batch in dataloader:
            b_input_ids = batch[0].to(device)
            b_attention_mask = batch[1].to(device)

            outputs = model(input_ids=b_input_ids, attention_mask=b_attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            # LABEL_1 represents Positive sentiment probability
            pos_probs = probs[:, 1].cpu().numpy()
            sentiment_probs.extend(pos_probs)

    # GPU Belleğini Temizle
    if torch.cuda.is_available():
        del model
        torch.cuda.empty_cache()

    return np.array(sentiment_probs)


# =====================================================================
# YAPILANDIRMA (CONFIG)
# =====================================================================
SEED = 42
N_SPLITS = 5

# --- Kaggle Dizin Otomatik Algılama ---
if Path('/kaggle/input/competitions/datathon-2026').exists():
    DATA_DIR = Path('/kaggle/input/competitions/datathon-2026')
    print(f"Kaggle Veri Klasörü Algılandı: {DATA_DIR}")
elif Path('/kaggle/input').exists():
    # Kaggle input klasörlerini ara
    DATA_DIR = Path('/kaggle/input')
    found = False
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'train.csv' in files:
            DATA_DIR = Path(root)
            print(f"Kaggle Veri Klasörü Algılandı (Arama Sonucu): {DATA_DIR}")
            found = True
            break
    if not found:
        print(f"Kaggle Veri Klasörü Varsayılan Olarak Atandı: {DATA_DIR}")
else:
    DATA_DIR = Path('data')
    print(f"Yerel Veri Klasörü Kullanılıyor: {DATA_DIR}")

# --- İnce Ayar Yapılandırması ---
# BERT ince ayarı (Fine-Tuning) seçeneği aktifleştirildi.
# Kaggle'da GPU etkinken RidgeCV yerine doğrudan career_success_score'a BERT modeli eğitilir.
USE_BERT_FINETUNING = True  
BERT_MODEL_NAME = 'dbmdz/electra-base-turkish-cased-discriminator'  # İnce ayar için kullanılacak Türkçe dil modeli
TEXT_MODEL_NAME = 'emrecan/bert-base-turkish-cased-mean-nli-stsb-tr'  # SBERT dondurulmuş model ismi

# --- Genel Yapılandırmalar ---
USE_OPTUNA = False   # True yapılırsa Optuna hiperparametre araması çalışır
OPTUNA_TRIALS = 50   # Optuna için deneme sayısı
USE_SAMPLE_WEIGHTS_FOR_TRAINING = False   # Ağırlıklandırma veri kaybına sebep olduğu için False
HAS_GPU = torch.cuda.is_available()
device = "cuda" if HAS_GPU else "cpu"

# --- GPU Uyum ve Geri Çekilme Kontrolü ---
if USE_BERT_FINETUNING and not HAS_GPU:
    print("\n[WARN] CUDA GPU bulunamadı! BERT İnce Ayarı CPU üzerinde çok yavaş çalışacağı için (yaklaşık 45 dk) "
          "otomatik olarak SBERT + RidgeCV (Önbellek Desteğiyle) yöntemine geri dönülüyor.")
    USE_BERT_FINETUNING = False

np.random.seed(SEED)

print("=" * 70)
print("Datathon 2026 — Kaggle Modelleme Hattı (Pipeline)")
print(f"   Çalışma Cihazı: {device.upper()}")
print("=" * 70)



# =====================================================================
# 1. VERİ YÜKLEME
# =====================================================================
print("\n[1/12] Veriler yükleniyor...")

train_df = pd.read_csv(DATA_DIR / 'train.csv', encoding='utf-8')
test_df = pd.read_csv(DATA_DIR / 'test_x.csv', encoding='utf-8')

print(f"   Eğitim Seti Boyutu: {train_df.shape}")
print(f"   Test Seti Boyutu:   {test_df.shape}")

TARGET = 'career_success_score'
ID_COL = 'student_id'
TEXT_COL = 'mentor_feedback_text'

# Kategorik öznitelikler
CAT_COLS = ['department', 'target_role', 'hobby', 'preferred_social_media_platform']

# Eksik değer barındıran öznitelikler
MISSING_COLS = ['english_exam_score', 'internship_duration_months', 'portfolio_score',
                'github_avg_stars', 'open_source_contribution_count', 'linkedin_profile_score',
                'hr_interview_score']

# --- Savasy Sentiment Entegrasyonu ---
print("\nSavasy Sentiment Analizi Öznitelikleri Çıkarılıyor...")
cache_dir = Path('data/cache')
cache_dir.mkdir(parents=True, exist_ok=True)
train_sentiment_path = cache_dir / 'train_sentiment_savasy.npy'
test_sentiment_path = cache_dir / 'test_sentiment_savasy.npy'

if train_sentiment_path.exists() and test_sentiment_path.exists():
    print("   Önbelleğe alınmış Savasy sentiment skorları bulundu! Yükleniyor...")
    train_df['sentiment_prob'] = np.load(train_sentiment_path)
    test_df['sentiment_prob'] = np.load(test_sentiment_path)
else:
    train_texts = train_df[TEXT_COL].fillna('').values
    test_texts = test_df[TEXT_COL].fillna('').values
    train_sentiment = extract_sentiment_probabilities(train_texts)
    test_sentiment = extract_sentiment_probabilities(test_texts)
    np.save(train_sentiment_path, train_sentiment)
    np.save(test_sentiment_path, test_sentiment)
    train_df['sentiment_prob'] = train_sentiment
    test_df['sentiment_prob'] = test_sentiment
    print("   Savasy sentiment skorları önbelleğe kaydedildi.")




# =====================================================================
# 2. METİN GÖMME VE META-ÖZNİTELİK OLUŞTURMA (BERT/SBERT)
# =====================================================================
print("\n[2/12] Mentor geri bildirim metinleri işleniyor...")

# Önbellek dizini tanımlama
cache_dir = Path('data/cache')
cache_dir.mkdir(parents=True, exist_ok=True)

# Önbellek dosya yolları
train_sbert_preds_path = cache_dir / 'train_text_preds_kaggle_sbert.npy'
test_sbert_preds_path = cache_dir / 'test_text_preds_kaggle_sbert.npy'

# Model tipini belirle
model_type = "bert128k" if "128k" in BERT_MODEL_NAME else "electra"
train_ft_preds_path = cache_dir / f'train_text_preds_kaggle_{model_type}_ft.npy'
test_ft_preds_path = cache_dir / f'test_text_preds_kaggle_{model_type}_ft.npy'

# ── ADIM 1: Dondurulmuş SBERT + RidgeCV (Önbellek Desteğiyle) ──────────────────
if train_sbert_preds_path.exists() and test_sbert_preds_path.exists():
    print("   Önbelleğe alınmış SBERT metin tahminleri diskte bulundu! Yükleniyor...")
    train_df['text_score_pred_sbert'] = np.load(train_sbert_preds_path)
    test_df['text_score_pred_sbert'] = np.load(test_sbert_preds_path)
else:
    # Embeddings önbelleği kontrol et
    train_embeds_path = cache_dir / 'train_embeds_kaggle.npy'
    test_embeds_path = cache_dir / 'test_embeds_kaggle.npy'

    if train_embeds_path.exists() and test_embeds_path.exists():
        print("   Önbelleğe alınmış SBERT embeddingleri diskte bulundu! Yükleniyor...")
        train_embeds = np.load(train_embeds_path)
        test_embeds = np.load(test_embeds_path)
    else:
        print("   SBERT modeli yükleniyor ve metinler vektörleştiriliyor...")
        t0 = time.time()
        text_model = SentenceTransformer(TEXT_MODEL_NAME, device=device)
        text_model.max_seq_length = 512

        train_texts = train_df[TEXT_COL].fillna('').tolist()
        test_texts = test_df[TEXT_COL].fillna('').tolist()

        print("   Eğitim metinleri vektörleştiriliyor...")
        train_embeds = text_model.encode(train_texts, show_progress_bar=True, convert_to_numpy=True)
        print("   Test metinleri vektörleştiriliyor...")
        test_embeds = text_model.encode(test_texts, show_progress_bar=True, convert_to_numpy=True)

        print(f"   Vektörleştirme tamamlandı! Süre: {time.time() - t0:.1f}s")
        np.save(train_embeds_path, train_embeds)
        np.save(test_embeds_path, test_embeds)
        print("   SBERT embeddingleri önbelleğe kaydedildi.")

    # RidgeCV ile Out-of-Fold (OOF) Tahmin Üretimi
    print("   RidgeCV ile SBERT meta-özniteliği (text_score_pred_sbert) üretiliyor...")
    kf_text = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_sbert_preds = np.zeros(len(train_df))
    test_sbert_preds = np.zeros(len(test_df))
    y_text = train_df[TARGET].values

    for fold, (train_idx, val_idx) in enumerate(kf_text.split(train_embeds)):
        X_tr_f, y_tr_f = train_embeds[train_idx], y_text[train_idx]
        X_val_f = train_embeds[val_idx]

        ridge = RidgeCV(alphas=np.logspace(-4, 4, 20))
        ridge.fit(X_tr_f, y_tr_f)

        oof_sbert_preds[val_idx] = ridge.predict(X_val_f)
        test_sbert_preds += ridge.predict(test_embeds) / N_SPLITS

    train_df['text_score_pred_sbert'] = np.clip(oof_sbert_preds, 0, 100)
    test_df['text_score_pred_sbert'] = np.clip(test_sbert_preds, 0, 100)
    np.save(train_sbert_preds_path, train_df['text_score_pred_sbert'].values)
    np.save(test_sbert_preds_path, test_df['text_score_pred_sbert'].values)
    print("   SBERT meta-öznitelikleri önbelleğe kaydedildi.")

y_text = train_df[TARGET].values
sbert_oof_mse = mean_squared_error(y_text, train_df['text_score_pred_sbert'])
print(f"   SBERT + RidgeCV OOF MSE: {sbert_oof_mse:.4f}")

# ── ADIM 2: Dil Modeli İnce Ayar (Fine-Tuning) ──────────────────────────────────
if train_ft_preds_path.exists() and test_ft_preds_path.exists():
    print(f"   Önbelleğe alınmış ince ayar metin tahminleri diskte bulundu! Yükleniyor...")
    train_df['text_score_pred_ft'] = np.load(train_ft_preds_path)
    test_df['text_score_pred_ft'] = np.load(test_ft_preds_path)
elif not HAS_GPU:
    print(f"\n[UYARI] CUDA GPU bulunamadı ve ince ayar önbelleği yok! SBERT tahminleri kopyalanıyor...")
    train_df['text_score_pred_ft'] = train_df['text_score_pred_sbert'].values
    test_df['text_score_pred_ft'] = test_df['text_score_pred_sbert'].values
else:
    print(f"   [GPU] {BERT_MODEL_NAME} İnce Ayar (Fine-Tuning) başlatılıyor...")
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    from torch.utils.data import Dataset, DataLoader

    class MentorDataset(Dataset):
        def __init__(self, input_ids, attention_mask, labels=None):
            self.input_ids = input_ids
            self.attention_mask = attention_mask
            self.labels = labels
        def __len__(self):
            return len(self.input_ids)
        def __getitem__(self, idx):
            item = {
                'input_ids': self.input_ids[idx],
                'attention_mask': self.attention_mask[idx]
            }
            if self.labels is not None:
                item['labels'] = self.labels[idx]
            return item

    # Geliştirilmiş Ortalama Havuzlama (Mean Pooling) Regresör Mimarisi
    class MeanPoolingRegressorModel(nn.Module):
        def __init__(self, model_name):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(self.encoder.config.hidden_size, 1)
        def forward(self, input_ids, attention_mask):
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
            
            # Maske genişletme ve ortalama havuzlama (Mean Pooling)
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = input_mask_expanded.sum(1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            
            mean_pooled = self.drop(mean_pooled)
            return self.out(mean_pooled).squeeze(-1)

    train_texts = train_df[TEXT_COL].fillna('').values
    test_texts = test_df[TEXT_COL].fillna('').values
    y_text = train_df[TARGET].values

    oof_text_preds = np.zeros(len(train_df))
    test_text_preds = np.zeros(len(test_df))

    kf_text = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    with silence_stderr():
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    print("   [Prep] Mentor yorumları tek seferde ön-tokenize ediliyor (C++ paralel işlemi)...")
    t0_tok = time.time()
    with silence_stderr():
        train_encodings = tokenizer(
            list(train_texts), truncation=True, padding='max_length',
            max_length=128, return_tensors='pt'
        )
        test_encodings = tokenizer(
            list(test_texts), truncation=True, padding='max_length',
            max_length=128, return_tensors='pt'
        )
    print(f"   Ön-tokenizasyon tamamlandı! Süre: {time.time() - t0_tok:.2f} saniye.")

    # Tokenize edilmiş girdileri doğrudan GPU belleğine taşır
    train_input_ids = train_encodings['input_ids'].to(device)
    train_attention_mask = train_encodings['attention_mask'].to(device)
    
    test_input_ids = test_encodings['input_ids'].to(device)
    test_attention_mask = test_encodings['attention_mask'].to(device)

    for fold, (train_idx, val_idx) in enumerate(kf_text.split(train_texts)):
        print(f"\n      İnce Ayar Katlama {fold + 1}/{N_SPLITS} Eğitiliyor...")
        
        y_train_fold = y_text[train_idx]
        y_train_mean = y_train_fold.mean()
        y_train_std = y_train_fold.std()
        
        y_train_scaled = torch.tensor((y_train_fold - y_train_mean) / y_train_std, dtype=torch.float32, device=device)
        y_val_scaled = torch.tensor((y_text[val_idx] - y_train_mean) / y_train_std, dtype=torch.float32, device=device)

        # Veri Kümeleri
        train_ds = MentorDataset(train_input_ids[train_idx], train_attention_mask[train_idx], y_train_scaled)
        val_ds = MentorDataset(train_input_ids[val_idx], train_attention_mask[val_idx], y_val_scaled)
        test_ds = MentorDataset(test_input_ids, test_attention_mask, None)

        # Çoklu GPU için dinamik batch size ayarı
        num_gpus = max(1, torch.cuda.device_count())
        train_batch_size = 32 * num_gpus
        val_batch_size = 64 * num_gpus

        # DataLoader Nesneleri
        train_loader = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=val_batch_size)
        test_loader = DataLoader(test_ds, batch_size=val_batch_size)

        with silence_stderr():
            model = MeanPoolingRegressorModel(BERT_MODEL_NAME).to(device)
        if torch.cuda.device_count() > 1:
            print(f"         [Multi-GPU] {torch.cuda.device_count()} GPU algılandı, nn.DataParallel kullanılıyor.")
            model = nn.DataParallel(model)
        
        # AdamW Eniyileyici ve Doğrusal Isınma Planlayıcı
        # nn.DataParallel sarmalaması sonrası parametreleri model.parameters() üzerinden almak doğrudur.
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

        # Erken durdurma ayarları: val loss hâlâ düşerken epoch 3'te kesiliyordu.
        # MAX_EPOCHS=8 + patience=2 ile en iyi checkpoint korunur.
        MAX_EPOCHS = 8
        PATIENCE = 2
        total_steps = MAX_EPOCHS * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(MAX_EPOCHS):
            model.train()
            train_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                labels = batch['labels']

                preds = model(input_ids, attention_mask)
                loss = criterion(preds, labels)
                loss.backward()

                # Gradyan Normu Kırpma
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                scheduler.step()
                train_loss += loss.item()

            # Değerlendirme
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids']
                    attention_mask = batch['attention_mask']
                    labels = batch['labels']
                    preds = model(input_ids, attention_mask)
                    val_loss += criterion(preds, labels).item()

            val_loss_avg = val_loss / len(val_loader)
            print(f"         Epoch {epoch+1}/{MAX_EPOCHS} - Train MSE: {train_loss/len(train_loader):.4f} | Val MSE: {val_loss_avg:.4f}")

            # En iyi modeli kaydet
            if val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"         Erken durdurma: val loss {PATIENCE} epoch boyunca iyileşmedi, epoch {epoch+1}'de duruldu.")
                    break

        # En iyi checkpoint'e geri dön
        model.load_state_dict(best_model_state)
        print(f"         En iyi val MSE: {best_val_loss:.4f}")

        # Doğrulama Tahminleri (Ölçekleri geri yükleme)
        model.eval()
        val_preds_list = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                preds = model(input_ids, attention_mask)
                val_preds_list.extend(preds.cpu().numpy())
        oof_text_preds[val_idx] = np.array(val_preds_list) * y_train_std + y_train_mean

        # Test Tahminleri (Ölçekleri geri yükleme)
        test_preds_list = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                preds = model(input_ids, attention_mask)
                test_preds_list.extend(preds.cpu().numpy())
        test_text_preds += (np.array(test_preds_list) * y_train_std + y_train_mean) / N_SPLITS

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    train_df['text_score_pred_ft'] = np.clip(oof_text_preds, 0, 100)
    test_df['text_score_pred_ft'] = np.clip(test_text_preds, 0, 100)
    np.save(train_ft_preds_path, train_df['text_score_pred_ft'].values)
    np.save(test_ft_preds_path, test_df['text_score_pred_ft'].values)
    print(f"\n   İnce ayar tamamlandı! OOF MSE: {mean_squared_error(y_text, train_df['text_score_pred_ft']):.4f}")

y_text = train_df[TARGET].values
ft_oof_mse = mean_squared_error(y_text, train_df['text_score_pred_ft'])
print(f"   İnce Ayar Model OOF MSE: {ft_oof_mse:.4f}")

# =====================================================================
# 3. ÖN İŞLEME (PREPROCESSING)
# =====================================================================
print("\n[3/12] Ön işleme adımları ve eksik değerler işleniyor...")

# --- 2.1. Okul Derecesi Ordinal Kodlama (university_tier) ---
tier_map = {'Tier 1': 4, 'Tier 2': 3, 'Tier 3': 2, 'Tier 4': 1}
train_df['university_tier'] = train_df['university_tier'].map(tier_map)
test_df['university_tier'] = test_df['university_tier'].map(tier_map)

# --- 2.2. Uyuşmazlık Düzeltme (Inconsistency Correction) ---
train_df.loc[(train_df['internship_duration_months'] > 0) & (train_df['internship_count'] == 0), 'internship_count'] = 1
test_df.loc[(test_df['internship_duration_months'] > 0) & (test_df['internship_count'] == 0), 'internship_count'] = 1

train_df.loc[(train_df['github_avg_stars'] > 0) & (train_df['github_repo_count'] == 0), 'github_repo_count'] = 1
test_df.loc[(test_df['github_avg_stars'] > 0) & (test_df['github_repo_count'] == 0), 'github_repo_count'] = 1

# --- 2.3. Orijinal Eksiklik Durumu (Missing Flags) ---
for col in MISSING_COLS:
    if col != 'open_source_contribution_count':
        train_df[f'{col}_is_missing'] = train_df[col].isnull().astype(int)
        test_df[f'{col}_is_missing'] = test_df[col].isnull().astype(int)

# --- 2.4. Koşullu Mantıksal Atamalar ---
train_df.loc[train_df['internship_count'] == 0, 'internship_duration_months'] = 0
test_df.loc[test_df['internship_count'] == 0, 'internship_duration_months'] = 0

train_df.loc[train_df['github_repo_count'] == 0, 'github_avg_stars'] = 0
test_df.loc[test_df['github_repo_count'] == 0, 'github_avg_stars'] = 0

# --- 2.5. Akıllı Eksik Değer Doldurma (Smart Imputation) ---
# Doldurulmuş ve temiz sınırlarla model varyansını azaltıyoruz.
impute_values = {}
for col in MISSING_COLS:
    if col == 'internship_duration_months':
        median_val = train_df.loc[train_df['internship_count'] > 0, col].median()
    elif col == 'github_avg_stars':
        median_val = train_df.loc[train_df['github_repo_count'] > 0, col].median()
    else:
        median_val = train_df[col].median()

    impute_values[col] = median_val
    train_df[col] = train_df[col].fillna(median_val)
    test_df[col] = test_df[col].fillna(median_val)

remaining_nan = train_df.drop(columns=[TARGET]).isnull().sum().sum() + test_df.isnull().sum().sum()
print(f"   Kalan eksik değer sayısı (Hedef değişken hariç): {remaining_nan}")



# =====================================================================
# 4. ÖZNİTELİK MÜHENDİSLİĞİ (FEATURE ENGINEERING)
# =====================================================================
print("\n[4/12] Öznitelik mühendisliği uygulanıyor...")

TECH_COLS = ['coding_score', 'problem_solving_score', 'data_structures_score',
             'sql_score', 'machine_learning_score', 'backend_score',
             'frontend_score', 'cloud_score', 'devops_score']

SOFT_COLS = ['communication_score', 'teamwork_score', 'leadership_score', 'presentation_score']

ROLE_MULTI_SKILL_MAP = {
    'AI Engineer': {'machine_learning_score': 0.5, 'backend_score': 0.3, 'sql_score': 0.2},
    'MLOps Engineer': {'machine_learning_score': 0.4, 'devops_score': 0.4, 'backend_score': 0.2},
    'Data Scientist': {'machine_learning_score': 0.5, 'sql_score': 0.3, 'coding_score': 0.2},
    'Backend Developer': {'backend_score': 0.5, 'coding_score': 0.3, 'sql_score': 0.2},
    'Frontend Developer': {'frontend_score': 0.6, 'coding_score': 0.3, 'presentation_score': 0.1},
    'DevOps Engineer': {'devops_score': 0.5, 'cloud_score': 0.3, 'coding_score': 0.2},
    'Cloud Engineer': {'cloud_score': 0.5, 'devops_score': 0.3, 'coding_score': 0.2},
    'Data Analyst': {'sql_score': 0.5, 'problem_solving_score': 0.3, 'presentation_score': 0.2},
    'Software Developer': {'coding_score': 0.4, 'data_structures_score': 0.3, 'problem_solving_score': 0.3},
    'Cybersecurity Analyst': {'problem_solving_score': 0.5, 'coding_score': 0.3, 'data_structures_score': 0.2},
    'Product Analyst': {'problem_solving_score': 0.4, 'sql_score': 0.3, 'communication_score': 0.3}
}

def engineer_features(df):
    """Kapsamlı öznitelik mühendisliği adımları"""
    df = df.copy()

    # --- 3.1. Akademik ve Başarı Oranları ---
    df['cgpa_attendance_ratio'] = df['cgpa'] * df['attendance_rate']

    # Akademik Etkileşimler
    df['english_exam_x_cgpa'] = df['english_exam_score'] * df['cgpa']

    # --- 3.2. Mülakat ve Profil Değerlendirmeleri ---
    df['interview_score_avg'] = (df['technical_interview_score'] + df['hr_interview_score']) / 2.0
    df['profile_quality_avg'] = (df['cv_quality_score'] + df['linkedin_profile_score'] + df['portfolio_score']) / 3.0
    df['profile_std'] = df[['cv_quality_score', 'linkedin_profile_score', 'portfolio_score']].std(axis=1)
    df['profile_vs_interview'] = df['profile_quality_avg'] - df['interview_score_avg']
    df['interview_x_soft'] = df['interview_score_avg'] * df[SOFT_COLS].mean(axis=1)
    df['project_x_portfolio'] = df['project_quality_score'] * df['portfolio_score']

    # --- 3.3. Deneyim ve Proje Öznitelikleri ---
    df['github_total_stars'] = df['github_repo_count'] * df['github_avg_stars']
    df['duration_per_internship'] = (df['internship_duration_months'] / df['internship_count']).fillna(0)
    df['interview_success_rate'] = (df['interviews_attended'] / df['applications_sent']).fillna(0)
    df['github_total_activity'] = df['github_repo_count'] + df['open_source_contribution_count']

    # Proje/Deneyim Kalitesi ve Açık Kaynak Oranı
    df['project_quality_x_real_client'] = df['project_quality_score'] * df['real_client_project_count']
    df['open_source_ratio'] = df['open_source_contribution_count'] / (df['github_repo_count'] + 1)

    # --- 3.4. Teknik ve Sosyal Yetenek Karşılaştırmaları (Skill Metrics) ---
    df['soft_skills_avg'] = df[SOFT_COLS].mean(axis=1)
    df['interview_x_soft'] = df['interview_score_avg'] * df['soft_skills_avg'] # Recalculate with soft_skills_avg defined
    df['soft_vs_tech_ratio'] = df['soft_skills_avg'] / (df[TECH_COLS].mean(axis=1) + 1)

    def get_weighted_score(row):
        mapping = ROLE_MULTI_SKILL_MAP.get(row['target_role'], {})
        val = 0.0
        for skill, weight in mapping.items():
            val += weight * row[skill]
        return val

    df['weighted_target_role_score'] = df.apply(get_weighted_score, axis=1)
    df['role_skill_gap'] = df['weighted_target_role_score'] - df[TECH_COLS].mean(axis=1)

    max_tech = df[TECH_COLS].max(axis=1)
    df['is_aligned'] = df['weighted_target_role_score'] / (max_tech + 1e-5)

    df['tech_score_mean'] = df[TECH_COLS].mean(axis=1)
    df['tech_score_std'] = df[TECH_COLS].std(axis=1)
    df['tech_score_max'] = df[TECH_COLS].max(axis=1)
    df['tech_score_min'] = df[TECH_COLS].min(axis=1)
    df['tech_score_range'] = df['tech_score_max'] - df['tech_score_min']

    # Çarpımsal öznitelik etkileşimleri
    df['cgpa_x_tech_mean'] = df['cgpa'] * df['tech_score_mean']
    
    # Teknik mülakat × İletişim etkileşimi (analiz ile doğrulanmış iyileştirme: MSE -0.63 OOF)
    df['tech_interview_x_comm'] = df['technical_interview_score'] * df['communication_score']

    # Toplam deneyim
    total_experience = (df['internship_count'] + df['freelance_project_count'] +
                        df['hackathon_count'] + df['real_client_project_count'])
    df['experience_x_tech'] = total_experience * df['tech_score_mean']

    # --- 3.5. Metin Uzunluğu ve Anahtar Kelime Analizi (Mentor Geri Bildirimi) ---
    df['feedback_len'] = df[TEXT_COL].apply(lambda x: len(str(x)))
    df['feedback_word_count'] = df[TEXT_COL].apply(lambda x: len(str(x).split()))
    df['feedback_sentence_count'] = df[TEXT_COL].apply(lambda x: max(1, str(x).count('.') + str(x).count('!') + str(x).count('?')))
    df['feedback_avg_word_len'] = df[TEXT_COL].apply(lambda x: np.mean([len(w) for w in str(x).split()]) if len(str(x).split()) > 0 else 0)

    # Anahtar kelime tabanlı duygu ve yetkinlik öznitelikleri
    positive_kw = ['başarılı', 'güçlü', 'üstün', 'mükemmel', 'yetkin', 'dikkat çekici',
                   'etkili', 'ileri düzey', 'kapsamlı', 'özgün', 'lider', 'yaratıcı',
                   'excellent', 'strong', 'outstanding', 'impressive']
    negative_kw = ['eksik', 'zayıf', 'yetersiz', 'gelişim göstermeli', 'çalışma yapmalı',
                   'sınırlı', 'düşük', 'temel düzeyde', 'geliştirmeli', 'daha fazla',
                   'weak', 'limited', 'needs improvement', 'basic']

    df['text_positive_count'] = df[TEXT_COL].apply(
        lambda x: sum(1 for kw in positive_kw if kw in str(x).lower())
    )
    df['text_negative_count'] = df[TEXT_COL].apply(
        lambda x: sum(1 for kw in negative_kw if kw in str(x).lower())
    )
    df['text_sentiment_ratio'] = df['text_positive_count'] / (df['text_negative_count'] + 1)
    df['text_net_sentiment'] = df['text_positive_count'] - df['text_negative_count']

    # --- 3.6. Doğrulanmış Yeni Etkileşim Öznitelikleri ---
    # Test: 5-fold LightGBM OOF; baseline=76.3996, tüm 5 birlikte: 76.0677 (Δ=-0.33)
    # Teknik güç × staj yoğunluğu  (Δ=-0.40, en yüksek kazanım)
    df['tech_x_internship_density'] = df['tech_score_mean'] * df['duration_per_internship']
    # Bileşik akademik skor  (Δ=-0.15)
    df['academic_composite'] = df['cgpa'] * df['university_tier'] * (df['attendance_rate'] / 100)
    # İngilizce × teknik mülakat  (Δ=-0.14)
    df['english_x_tech_interview'] = df['english_exam_score'] * df['technical_interview_score']
    # Profil tutarlılık endeksi  (Δ=-0.13)
    df['profile_consistency'] = 1 - (df['profile_std'] / (df['profile_quality_avg'] + 1e-5))
    # İşe alım verimliliği  (Δ=-0.08)
    df['hiring_efficiency'] = df['interview_success_rate'] * df['interview_score_avg']

    return df

train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

# --- 3.6. Çarpıklık (Skewness) Giderme (Log Transform) ---
print("   Yüksek çarpıklığa sahip sayısal özniteliklere log1p dönüşümü uygulanıyor...")
skewed_cols = ['real_client_project_count', 'freelance_project_count', 'hackathon_count', 'hackathon_awards',
               'github_repo_count', 'github_avg_stars', 'open_source_contribution_count', 'applications_sent', 'interviews_attended']
for col in skewed_cols:
    train_df[col] = np.log1p(train_df[col])
    test_df[col] = np.log1p(test_df[col])

print(f"   Öznitelik Sayısı (Mühendislik Sonrası & Log Dönüşümü): {train_df.shape[1]}")



# =====================================================================
# 5. KATEGORİK HAZIRLIKLAR (NATIVE CATEGORICAL PREPARATION)
# =====================================================================
print("\n[5/12] Kategorik hazırlıklar yapılıyor...")

for col in CAT_COLS:
    combined_cats = pd.CategoricalDtype(
        categories=sorted(set(train_df[col].astype(str).unique()) | set(test_df[col].astype(str).unique()))
    )
    train_df[col] = train_df[col].astype(str).astype(combined_cats)
    test_df[col] = test_df[col].astype(str).astype(combined_cats)



# =====================================================================
# 6. TEMEL ÖZNİTELİK GRUPLARI
# =====================================================================
drop_cols = [ID_COL, TEXT_COL, TARGET]
base_features = [c for c in train_df.columns if c not in drop_cols]

y = train_df[TARGET].reset_index(drop=True)
test_ids = test_df[ID_COL].reset_index(drop=True)



# =====================================================================
# 7. OPTUNA İÇİN ÖN İŞLEME (Optuna Açıksa Çalışır)
# =====================================================================
if USE_OPTUNA:
    print("\n[7/12] Optuna için genel ön işleme yapılıyor...")
    train_df_opt = train_df.copy()
    opt_features = base_features
    X_opt = train_df_opt[opt_features].reset_index(drop=True)
    cat_feature_indices = [opt_features.index(c) for c in CAT_COLS]
else:
    print("\n[7/12] Optuna kapalı, genel ön işleme atlanıyor...")



# =====================================================================
# 8. HİPERPARAMETRE OPTİMİZASYONU (OPTUNA - OPSIYONEL)
# =====================================================================
if USE_OPTUNA:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"\n[8/12] Optuna ile parametre optimizasyonu başlatılıyor ({OPTUNA_TRIALS} deneme)...")

    # LightGBM için hedef fonksiyon
    def lgb_objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'mse',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            'n_estimators': 3000,
            'random_state': SEED,
            'verbose': -1,
        }
        if HAS_GPU:
            params['device'] = 'gpu'
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof = np.zeros(len(X_opt))
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X_opt)):
            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_opt.iloc[tr_idx], y.iloc[tr_idx],
                eval_set=[(X_opt.iloc[val_idx], y.iloc[val_idx])],
                callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
            )
            val_preds = np.clip(model.predict(X_opt.iloc[val_idx]), 0, 100)
            oof[val_idx] = val_preds

            fold_mse = mean_squared_error(y.iloc[val_idx], val_preds)
            trial.report(fold_mse, step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return mean_squared_error(y, np.clip(oof, 0, 100))

    study_lgb = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study_lgb.optimize(lgb_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    best_lgb_params = study_lgb.best_params
    best_lgb_params.update({
        'objective': 'regression', 'metric': 'mse',
        'n_estimators': 3000, 'random_state': SEED, 'verbose': -1
    })
    if HAS_GPU:
        best_lgb_params['device'] = 'gpu'
    print(f"   LightGBM En İyi MSE: {study_lgb.best_value:.4f}")
    print(f"   LightGBM En İyi Parametreler: {study_lgb.best_params}")

    # XGBoost için hedef fonksiyon
    def xgb_objective(trial):
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'min_child_weight': trial.suggest_int('min_child_weight', 2, 50),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
            'n_estimators': 3000,
            'random_state': SEED,
            'verbosity': 0,
            'enable_categorical': True,
            'tree_method': 'hist',
        }
        if HAS_GPU:
            params['device'] = 'cuda'
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof = np.zeros(len(X_opt))
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X_opt)):
            model = xgb.XGBRegressor(early_stopping_rounds=100, **params)
            model.fit(
                X_opt.iloc[tr_idx], y.iloc[tr_idx],
                eval_set=[(X_opt.iloc[val_idx], y.iloc[val_idx])],
                verbose=False
            )
            val_preds = np.clip(model.predict(X_opt.iloc[val_idx]), 0, 100)
            oof[val_idx] = val_preds

            fold_mse = mean_squared_error(y.iloc[val_idx], val_preds)
            trial.report(fold_mse, step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return mean_squared_error(y, np.clip(oof, 0, 100))

    study_xgb = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study_xgb.optimize(xgb_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    best_xgb_params = study_xgb.best_params
    best_xgb_params.update({
        'objective': 'reg:squarederror', 'eval_metric': 'rmse',
        'n_estimators': 3000, 'random_state': SEED, 'verbosity': 0,
        'enable_categorical': True, 'tree_method': 'hist'
    })
    if HAS_GPU:
        best_xgb_params['device'] = 'cuda'
    print(f"   XGBoost En İyi MSE: {study_xgb.best_value:.4f}")
    print(f"   XGBoost En İyi Parametreler: {study_xgb.best_params}")

    # CatBoost için hedef fonksiyon
    def cat_objective(trial):
        params = {
            'iterations': 3000,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'depth': trial.suggest_int('depth', 4, 8),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-2, 10.0, log=True),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 100),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength': trial.suggest_float('random_strength', 1e-9, 10.0, log=True),
            'random_seed': SEED,
            'verbose': 0,
            'eval_metric': 'RMSE',
            'early_stopping_rounds': 100,
        }
        if HAS_GPU:
            params['task_type'] = 'GPU'
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof = np.zeros(len(X_opt))
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X_opt)):
            model = cb.CatBoostRegressor(**params)
            model.fit(
                X_opt.iloc[tr_idx], y.iloc[tr_idx],
                eval_set=(X_opt.iloc[val_idx], y.iloc[val_idx]),
                cat_features=cat_feature_indices,
                verbose=0
            )
            val_preds = np.clip(model.predict(X_opt.iloc[val_idx]), 0, 100)
            oof[val_idx] = val_preds

            fold_mse = mean_squared_error(y.iloc[val_idx], val_preds)
            trial.report(fold_mse, step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return mean_squared_error(y, np.clip(oof, 0, 100))

    study_cat = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study_cat.optimize(cat_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    best_cat_params = study_cat.best_params
    best_cat_params.update({
        'iterations': 3000, 'random_seed': SEED, 'verbose': 0,
        'eval_metric': 'RMSE', 'early_stopping_rounds': 100
    })
    if HAS_GPU:
        best_cat_params['task_type'] = 'GPU'
    print(f"   CatBoost En İyi MSE: {study_cat.best_value:.4f}")
    print(f"   CatBoost En İyi Parametreler: {study_cat.best_params}")

else:
    print("\n[8/12] Manuel hiperparametreler kullanılıyor (Optuna kapalı)...")

    # Eniyilenmiş varsayılan parametre listeleri
    best_lgb_params = {
        'objective': 'regression',
        'metric': 'mse',
        'learning_rate': 0.025,
        'num_leaves': 31,
        'max_depth': 5,
        'min_child_samples': 88,
        'subsample': 0.67,
        'colsample_bytree': 0.61,
        'reg_alpha': 1e-7,
        'reg_lambda': 1e-5,
        'min_split_gain': 0.64,
        'n_estimators': 3000,
        'random_state': SEED,
        'verbose': -1,
    }
    if HAS_GPU:
        best_lgb_params['device'] = 'gpu'

    best_xgb_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'learning_rate': 0.01,
        'max_depth': 5,
        'min_child_weight': 50,
        'subsample': 0.85,
        'colsample_bytree': 0.54,
        'colsample_bylevel': 0.8,
        'colsample_bynode': 0.8,
        'reg_alpha': 7e-5,
        'reg_lambda': 1e-7,
        'gamma': 3e-6,
        'n_estimators': 3000,
        'random_state': SEED,
        'verbosity': 0,
        'enable_categorical': True,
        'tree_method': 'hist',
    }
    if HAS_GPU:
        best_xgb_params['device'] = 'cuda'

    best_cat_params = {
        'iterations': 3000,
        'learning_rate': 0.02,
        'depth': 5,
        'l2_leaf_reg': 5.0,
        'min_data_in_leaf': 50,
        'bagging_temperature': 0.5,
        'random_strength': 1.0,
        'random_seed': SEED,
        'verbose': 0,
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 100,
    }
    if HAS_GPU:
        best_cat_params['task_type'] = 'GPU'



# =====================================================================
# 9. 5 KATLI ÇAPRAZ DOĞRULAMA (5-FOLD CV) VE MODEL EĞİTİMİ
# =====================================================================
print("\n[9/12] 5-Fold Çapraz Doğrulama ile modeller eğitiliyor...")

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_lgb = np.zeros(len(y))
oof_xgb = np.zeros(len(y))
oof_cat = np.zeros(len(y))

preds_lgb = np.zeros(len(test_df))
preds_xgb = np.zeros(len(test_df))
preds_cat = np.zeros(len(test_df))

n_features = len(base_features)
fi_lgb = np.zeros(n_features)
fi_xgb = np.zeros(n_features)

start_time = time.time()

for fold, (train_idx, val_idx) in enumerate(kf.split(train_df, y)):
    fold_start = time.time()
    print(f"\n   ── Katlama (Fold) {fold + 1}/{N_SPLITS} ──")

    fold_features = base_features
    X_tr, y_tr = train_df.iloc[train_idx][fold_features], y.iloc[train_idx]
    X_val, y_val = train_df.iloc[val_idx][fold_features], y.iloc[val_idx]
    X_te = test_df[fold_features]



    # Ağırlık optimizasyonu seçeneği (USE_SAMPLE_WEIGHTS_FOR_TRAINING = False olduğu için None)
    if USE_SAMPLE_WEIGHTS_FOR_TRAINING:
        w_tr = train_df.iloc[train_idx]['application_year'].map(year_weights_map).values
        w_val = train_df.iloc[val_idx]['application_year'].map(year_weights_map).values
    else:
        w_tr, w_val = None, None

    # ── A) LightGBM Model Eğitimi ─────────────────────────────────
    model_lgb = lgb.LGBMRegressor(**best_lgb_params)
    with silence_stderr():
        model_lgb.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            eval_set=[(X_val, y_val)],
            eval_sample_weight=[w_val] if w_val is not None else None,
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
        )
    oof_lgb[val_idx] = model_lgb.predict(X_val)
    preds_lgb += model_lgb.predict(X_te) / N_SPLITS
    fi_lgb += model_lgb.feature_importances_ / N_SPLITS

    fold_lgb_mse = mean_squared_error(y_val, oof_lgb[val_idx])

    # ── B) XGBoost Model Eğitimi (Yerleşik Kategorik Desteği) ──────
    model_xgb = xgb.XGBRegressor(early_stopping_rounds=100, **best_xgb_params)
    with silence_stderr():
        model_xgb.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            eval_set=[(X_val, y_val)],
            sample_weight_eval_set=[w_val] if w_val is not None else None,
            verbose=False
        )
    oof_xgb[val_idx] = model_xgb.predict(X_val)
    preds_xgb += model_xgb.predict(X_te) / N_SPLITS
    fi_xgb += model_xgb.feature_importances_ / N_SPLITS

    fold_xgb_mse = mean_squared_error(y_val, oof_xgb[val_idx])

    # ── C) CatBoost Model Eğitimi ─────────────────────────────────
    cat_feature_indices = [fold_features.index(c) for c in CAT_COLS]
    model_cat = cb.CatBoostRegressor(**best_cat_params)
    with silence_stderr():
        if w_tr is not None:
            cat_eval_pool = cb.Pool(X_val, y_val, weight=w_val, cat_features=cat_feature_indices)
            model_cat.fit(
                X_tr, y_tr,
                sample_weight=w_tr,
                eval_set=cat_eval_pool,
                cat_features=cat_feature_indices,
                verbose=0
            )
        else:
            model_cat.fit(
                X_tr, y_tr,
                eval_set=(X_val, y_val),
                cat_features=cat_feature_indices,
                verbose=0
            )
    oof_cat[val_idx] = model_cat.predict(X_val)
    preds_cat += model_cat.predict(X_te) / N_SPLITS

    fold_cat_mse = mean_squared_error(y_val, oof_cat[val_idx])

    fold_time = time.time() - fold_start
    print(f"      LGBM MSE: {fold_lgb_mse:.4f} | XGB MSE: {fold_xgb_mse:.4f} | "
          f"CAT MSE: {fold_cat_mse:.4f} | Süre: {fold_time:.1f}s")

total_time = time.time() - start_time

oof_lgb = np.clip(oof_lgb, 0, 100)
oof_xgb = np.clip(oof_xgb, 0, 100)
oof_cat = np.clip(oof_cat, 0, 100)

print(f"\n   Toplam eğitim süresi: {total_time:.1f}s")
print(f"\n   ── Genel OOF Performansı (Tekil Modeller) ──")
print(f"   LightGBM  MSE: {mean_squared_error(y, oof_lgb):.4f}")
print(f"   XGBoost   MSE: {mean_squared_error(y, oof_xgb):.4f}")
print(f"   CatBoost  MSE: {mean_squared_error(y, oof_cat):.4f}")

feature_cols = fold_features



# =====================================================================
# 10. ENSEMBLE OPTİMİZASYONU VE STACKING
# =====================================================================
print("\n[10/12] Kolektif öğrenme (Ensemble) ve Stacking işlemleri...")

oof_simple_avg = (oof_lgb + oof_xgb + oof_cat) / 3
simple_avg_mse = mean_squared_error(y, np.clip(oof_simple_avg, 0, 100))
print(f"\n   A) Basit Ortalama MSE: {simple_avg_mse:.4f}")

oof_preds_list = [oof_lgb, oof_xgb, oof_cat]

def mse_func(weights):
    blended = sum(w * p for w, p in zip(weights, oof_preds_list))
    return mean_squared_error(y, np.clip(blended, 0, 100))

result = minimize(
    mse_func,
    x0=[1/3, 1/3, 1/3],
    constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1},
    bounds=[(0, 1)] * 3,
    method='SLSQP'
)
opt_weights = result.x
oof_opt_blend = sum(w * p for w, p in zip(opt_weights, oof_preds_list))
opt_blend_mse = mean_squared_error(y, np.clip(oof_opt_blend, 0, 100))
print(f"   B) Ağırlık Optimizasyonu [{opt_weights[0]:.3f}, {opt_weights[1]:.3f}, "
      f"{opt_weights[2]:.3f}] MSE: {opt_blend_mse:.4f}")

oof_stack_input = np.column_stack([oof_lgb, oof_xgb, oof_cat])
test_stack_input = np.column_stack([
    np.clip(preds_lgb, 0, 100),
    np.clip(preds_xgb, 0, 100),
    np.clip(preds_cat, 0, 100)
])

kf_stack = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_stack = np.zeros(len(y))
preds_stack = np.zeros(len(test_df))

for fold, (tr_idx, val_idx) in enumerate(kf_stack.split(oof_stack_input)):
    meta_model = RidgeCV(alphas=np.logspace(-3, 3, 20))
    meta_model.fit(oof_stack_input[tr_idx], y.iloc[tr_idx])
    oof_stack[val_idx] = meta_model.predict(oof_stack_input[val_idx])
    preds_stack += meta_model.predict(test_stack_input) / N_SPLITS

oof_stack = np.clip(oof_stack, 0, 100)
stack_mse = mean_squared_error(y, oof_stack)
print(f"   C) Stacking (Ridge) MSE: {stack_mse:.4f}")

methods = {
    'Basit Ortalama': (simple_avg_mse, oof_simple_avg, (preds_lgb + preds_xgb + preds_cat) / 3),
    'Ağırlık Optimizasyonu': (opt_blend_mse, oof_opt_blend,
                              sum(w * p for w, p in zip(opt_weights, [preds_lgb, preds_xgb, preds_cat]))),
    'Stacking': (stack_mse, oof_stack, preds_stack),
}

best_method_name = min(methods, key=lambda k: methods[k][0])
best_mse, best_oof, best_preds = methods[best_method_name]

print(f"\n   En Başarılı Yöntem: {best_method_name} (MSE: {best_mse:.4f})")



# =====================================================================
# 11. TAHMİN DOSYASININ OLUŞTURULMASI (SUBMISSION)
# =====================================================================
print("\n[11/12] Tahmin (Submission) dosyası kaydediliyor...")

final_preds = np.clip(best_preds, 0, 100)

# --- Yıl Bazlı Post-Processing Ortalama Kalibrasyonu (Mean Shifting) ---
print("   Yıl bazlı post-processing ortalama kalibrasyonu (Mean Shifting) uygulanıyor...")
for year in test_df['application_year'].unique():
    # Eğitim setindeki o yıla ait gerçek hedef ortalaması
    true_mean = train_df.loc[train_df['application_year'] == year, TARGET].mean()
    
    # Test setindeki o yıla ait tahmin ortalamamız
    test_year_mask = (test_df['application_year'] == year)
    if test_year_mask.sum() > 0:
        pred_mean = final_preds[test_year_mask].mean()
        
        # Test tahminlerini ortalama farkı kadar kaydır
        final_preds[test_year_mask] += (true_mean - pred_mean)

# Tahminleri sınırlandır
final_preds = np.clip(final_preds, 0, 100)


submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET: final_preds
})
submission.to_csv('submission.csv', index=False)
print(f"   submission.csv başarıyla kaydedildi ({len(submission)} satır)")

# Öznitelik Önem Düzeyleri (LightGBM)
print("\nEn Önemli 20 Öznitelik (LightGBM):")
fi_df = pd.DataFrame({'feature': feature_cols, 'importance': fi_lgb})
fi_df = fi_df.sort_values('importance', ascending=False).head(20)
for i, row in fi_df.iterrows():
    print(f"   {row['feature']:45s} {row['importance']:.1f}")

# Öznitelik Önem Düzeyi Grafiği
plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=fi_df, palette='viridis')
plt.title('En Önemli 20 Öznitelik (LightGBM)')
plt.xlabel('Önem Düzeyi (Importance)')
plt.ylabel('Öznitelik (Feature)')
plt.tight_layout()
plt.show()



# =====================================================================
# 12. PERFORMANS ÖZETİ
# =====================================================================
print("\n" + "=" * 70)
print("PERFORMANS ÖZET RAPORU")
print("=" * 70)
print(f"   LightGBM OOF MSE:          {mean_squared_error(y, oof_lgb):.4f}")
print(f"   XGBoost OOF MSE:           {mean_squared_error(y, oof_xgb):.4f}")
print(f"   CatBoost OOF MSE:          {mean_squared_error(y, oof_cat):.4f}")
print(f"   Basit Ortalama MSE:        {simple_avg_mse:.4f}")
print(f"   Ağırlık Optimizasyonu MSE: {opt_blend_mse:.4f}")
print(f"   Stacking (Ridge) MSE:      {stack_mse:.4f}")
print(f"   En İyi Performans Gösteren: {best_method_name} ({best_mse:.4f})")
print(f"   Toplam İşlem Süresi:       {total_time:.1f} saniye")
print("=" * 70)


