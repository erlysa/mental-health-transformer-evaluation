"""
mh_utils.py — fungsi bersama untuk semua notebook klasifikasi mental health.

Semua notebook (nb1, nb1b_optuna, nb2, nb3, nb4, nb5) meng-import file ini supaya
logika training, model, dan evaluasi cuma ditulis SATU kali. Kalau ada yang mau
diubah (misal cara pooling), cukup ubah di sini dan semua notebook ikut berubah.

Isi:
  1. Platform & path   : deteksi Colab / Kaggle / lokal, ambil secret, cari folder
  2. Reproducibility   : set_seed
  3. Teks & tokenisasi : cleaning ringan, tokenisasi head+tail
  4. Model             : TransformerClassifier (nb2) dan HybridClassifier (nb3, nb4)
  5. Training          : param group per komponen, loop training + early stopping + resume
  6. Skenario          : run_scenario (train -> pilih epoch terbaik di val -> test sekali)
  7. Optuna            : search space, study yang bisa di-resume, simpan best params
"""

import os
import re
import json
import html
import time
import copy
import random
import shutil
import datetime
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, precision_score, recall_score)


warnings.filterwarnings('ignore', message=".*padding='same' with even kernel.*")
warnings.filterwarnings('ignore', category=FutureWarning)
try:
    import optuna as _optuna
    warnings.filterwarnings('ignore', category=_optuna.exceptions.ExperimentalWarning)
except ImportError:
    pass
try:
    from transformers.utils import logging as _hf_logging
    _hf_logging.set_verbosity_error()      # sembunyikan laporan 'MISSING/UNEXPECTED weights' yang normal
except ImportError:
    pass


# =============================================================================
# 1. PLATFORM & PATH
# =============================================================================

KAGGLE_DIR = os.environ.get('MH_KAGGLE_DIR', '/kaggle')   # env var hanya untuk uji lokal


def detect_platform():
    """Mengembalikan 'colab', 'kaggle', atau 'local'."""
    if os.path.exists(os.path.join(KAGGLE_DIR, 'working')):
        return 'kaggle'
    try:
        import google.colab  # noqa: F401
        return 'colab'
    except ImportError:
        return 'local'


def get_secret(name):
    """Ambil secret dari Colab Secrets / Kaggle Secrets / environment variable.
    Nilai secret TIDAK pernah dicetak dan TIDAK tersimpan di notebook."""
    platform = detect_platform()
    try:
        if platform == 'colab':
            from google.colab import userdata
            return userdata.get(name)
        if platform == 'kaggle':
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(name)
    except Exception:
        return None
    return os.environ.get(name)


def setup_project(colab_project_dir, local_project_dir='./project'):
    """Menentukan folder root project sesuai platform.
    - Colab : mount Google Drive, root = colab_project_dir
    - Kaggle: root = /kaggle/working (output notebook sebelumnya dibaca dari /kaggle/input)
    - Lokal : root = local_project_dir
    """
    platform = detect_platform()
    if platform == 'colab':
        from google.colab import drive
        if not os.path.exists('/content/drive/MyDrive'):
            drive.mount('/content/drive')
        root = colab_project_dir
        if not os.path.exists(root):
            raise FileNotFoundError(
                f'Folder project tidak ditemukan: {root}\n'
                'Kalau folder ini hasil share orang lain, klik kanan folder di Google Drive '
                '-> Organize -> Add shortcut -> My Drive, lalu sesuaikan PROJECT_DIR.')
    elif platform == 'kaggle':
        root = '/kaggle/working'
    else:
        root = os.path.abspath(local_project_dir)
    os.makedirs(root, exist_ok=True)
    return platform, root


def _find_kaggle_input(name):
    """Cari folder `name` di output notebook Kaggle lain yang di-attach (/kaggle/input/...)."""
    kin = os.path.join(KAGGLE_DIR, 'input')
    if not os.path.exists(kin):
        return None
    for base, dirs, _ in os.walk(kin):
        if os.path.basename(base) == name and os.listdir(base):
            return base
        if base.count(os.sep) - kin.count(os.sep) > 4:
            dirs[:] = []
    return None


def output_dir(root, name):
    """Folder untuk MENULIS output notebook ini (dibuat kalau belum ada).
    Di Kaggle: kalau output versi sebelumnya dari notebook ini di-attach sebagai input, isinya
    disalin dulu ke /kaggle/working, jadi Optuna / skenario yang sudah selesai tidak diulang."""
    path = os.path.join(root, name)
    if detect_platform() == 'kaggle' and not os.path.exists(path):
        prev = _find_kaggle_input(name)
        if prev:
            shutil.copytree(prev, path)
            print(f'Melanjutkan hasil sebelumnya dari {prev}')
    os.makedirs(path, exist_ok=True)
    return path


def input_dir(root, name):
    """Folder untuk MEMBACA output notebook sebelumnya.
    Di Kaggle, output notebook lain di-attach sebagai input, jadi dicari juga di /kaggle/input."""
    candidates = [os.path.join(root, name)]
    prev = _find_kaggle_input(name)
    if prev:
        candidates.append(prev)
    for c in candidates:
        if os.path.isdir(c) and os.listdir(c):
            return c
    raise FileNotFoundError(
        f'Folder "{name}" tidak ditemukan / masih kosong. Jalankan notebook sebelumnya dulu. '
        f'(dicari di: {candidates})')


def resolve_model_name(name):
    """Untuk smoke test lokal: nama model HuggingFace bisa dipetakan ke folder lokal lewat
    env var MH_MODEL_MAP (JSON). Di Colab/Kaggle tidak berpengaruh apa-apa."""
    mapping = os.environ.get('MH_MODEL_MAP')
    if mapping:
        return json.loads(mapping).get(name, name)
    return name


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def format_time(seconds):
    return str(datetime.timedelta(seconds=int(round(seconds))))


def slugify(name):
    s = name.lower().replace('+', 'plus')
    s = re.sub(r'[^a-z0-9]+', '_', s)
    return s.strip('_')


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# =============================================================================
# 2. REPRODUCIBILITY
# =============================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 3. TEKS & TOKENISASI
# =============================================================================

def clean_text(text):
    """Cleaning RINGAN untuk model transformer.
    - Hapus tag HTML, URL, dan mention (@user): ini noise, bukan isi postingan.
    - Hashtag: tanda # dibuang, katanya tetap disimpan.
    - Huruf besar/kecil dan tanda baca (? ! ...) TIDAK dibuang, karena tokenizer BERT/RoBERTa
      sudah dilatih dengan teks asli dan tanda baca ikut membawa konteks/emosi.
      (bert-base-uncased & MentalBERT otomatis lowercase di tokenizer-nya sendiri,
       MentalRoBERTa itu cased jadi butuh huruf aslinya.)
    - Tidak ada lemmatisasi & stopword removal (sesuai arahan dosen).
    """
    text = html.unescape(str(text))
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def dedup_key(text):
    """Kunci untuk deteksi duplikat: huruf kecil + spasi dirapikan."""
    return re.sub(r'\s+', ' ', str(text).lower()).strip()


def token_lengths(texts, tokenizer):
    enc = tokenizer([str(t) for t in texts], add_special_tokens=False, truncation=False)
    return np.array([len(x) for x in enc['input_ids']])


def encode_head_tail(texts, tokenizer, max_len, head_len=128, batch_size=1000):
    """Tokenisasi dengan strategi HEAD + TAIL (Sun et al., 2019, 'How to Fine-Tune BERT
    for Text Classification?').
    Kalau teks lebih panjang dari max_len, yang diambil = `head_len` token pertama +
    sisa kuota dari token TERAKHIR. Teks pendek tidak berubah sama sekali.
    head_len=None -> truncation biasa (hanya ambil bagian awal).
    """
    n_special = tokenizer.num_special_tokens_to_add(pair=False)
    budget = max_len - n_special
    n = len(texts)
    ids = np.full((n, max_len), tokenizer.pad_token_id, dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.int64)
    n_cut = 0
    for start in range(0, n, batch_size):
        chunk = [str(t) for t in texts[start:start + batch_size]]
        enc = tokenizer(chunk, add_special_tokens=False, truncation=False)['input_ids']
        for j, tok in enumerate(enc):
            if len(tok) > budget:
                n_cut += 1
                if head_len is None or head_len >= budget:
                    tok = tok[:budget]
                else:
                    tok = tok[:head_len] + tok[len(tok) - (budget - head_len):]
            full = _add_special_tokens(tokenizer, list(tok))
            ids[start + j, :len(full)] = full
            mask[start + j, :len(full)] = 1
    return torch.from_numpy(ids), torch.from_numpy(mask), n_cut


def _add_special_tokens(tokenizer, ids):
    """[CLS] ... [SEP] untuk BERT, <s> ... </s> untuk RoBERTa."""
    try:
        return tokenizer.build_inputs_with_special_tokens(ids)
    except AttributeError:      # transformers versi baru
        return [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]


def load_tokenizer(model_name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_model_name(model_name))
    tok.model_max_length = int(1e9)   # matikan warning panjang token, truncation kita atur sendiri
    return tok


def make_loader(dataset, shuffle, batch_size, seed=42, drop_last=False):
    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed)
        sampler = RandomSampler(dataset, generator=g)
    else:
        sampler = SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size,
                      num_workers=0, drop_last=drop_last)


def build_loaders(data, tokenizer, max_len, head_len, batch_size, seed=42, splits=('train', 'val', 'test')):
    """data: dict dari load_split_data(). Mengembalikan dict loader per split."""
    loaders = {}
    for split in splits:
        ids, mask, n_cut = encode_head_tail(data[f'X_{split}'], tokenizer, max_len, head_len)
        labels = torch.as_tensor(np.asarray(data[f'y_{split}'], dtype=np.int64))
        ds = TensorDataset(ids, mask, labels)
        loaders[split] = make_loader(ds, shuffle=(split == 'train'), batch_size=batch_size,
                                     seed=seed, drop_last=(split == 'train'))
        print(f'  {split:5s}: {len(ds):,} data | {n_cut:,} teks dipotong head+tail')
    return loaders


def load_split_data(nb1_dir):
    """Load hasil nb1: teks bersih, label, class weights, config."""
    data = {}
    for split in ['train', 'val', 'test']:
        data[f'X_{split}'] = np.load(os.path.join(nb1_dir, f'X_{split}.npy'), allow_pickle=True)
        data[f'y_{split}'] = np.load(os.path.join(nb1_dir, f'y_{split}.npy'), allow_pickle=True).astype(np.int64)
    data['class_weights'] = np.load(os.path.join(nb1_dir, 'class_weights.npy'))
    data['config'] = load_json(os.path.join(nb1_dir, 'config.json'))
    return data


# =============================================================================
# 4. MODEL
# =============================================================================

def masked_max(x, mask):
    """Global max pooling yang MENGABAIKAN token padding."""
    m = mask.unsqueeze(-1).bool()
    x = x.masked_fill(~m, torch.finfo(x.dtype).min)
    return x.max(dim=1).values


def masked_mean(x, mask):
    """Global average pooling yang MENGABAIKAN token padding."""
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau-style) attention pooling.
    score_t = v^T tanh(W_h h_t + W_s s), dengan s = max pooling dari seluruh h_t.
    Token padding diberi skor -inf sehingga bobot attention-nya 0."""

    def __init__(self, in_dim, attn_dim):
        super().__init__()
        self.W_h = nn.Linear(in_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(in_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)
        self.out_dim = in_dim

    def forward(self, x, mask):
        s_bar = masked_max(x, mask).unsqueeze(1)
        score = self.v(torch.tanh(self.W_h(x) + self.W_s(s_bar))).squeeze(-1)
        score = score.masked_fill(mask == 0, torch.finfo(score.dtype).min)
        alpha = torch.softmax(score.float(), dim=1).to(x.dtype)
        return (alpha.unsqueeze(-1) * x).sum(dim=1), alpha


class CNNBlock(nn.Module):
    """Conv1D di sepanjang token (1 atau lebih layer bertumpuk, jumlah filter & kernel sama).
    padding='same' supaya panjang sekuens tetap (berlaku juga untuk kernel size genap)."""

    def __init__(self, in_dim, num_filters, kernel_size, dropout, num_layers=1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_dim if i == 0 else num_filters, num_filters, kernel_size=kernel_size, padding='same')
            for i in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.out_dim = num_filters

    def forward(self, x, mask):
        m = mask.unsqueeze(-1)
        for conv in self.convs:
            x = x * m.to(x.dtype)                     # posisi [PAD] dinolkan sebelum konvolusi
            x = torch.relu(conv(x.transpose(1, 2))).transpose(1, 2)
        x = x * m.to(x.dtype)                         # output di posisi padding dinolkan lagi
        return self.drop(x)


class BiLSTMBlock(nn.Module):
    """BiLSTM dengan pack_padded_sequence, jadi arah backward mulai dari token asli
    terakhir, bukan dari ratusan token [PAD]."""

    def __init__(self, in_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_size, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * hidden_size

    def forward(self, x, mask):
        L = x.size(1)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x.float(), lengths, batch_first=True,
                                                   enforce_sorted=False)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
        return self.drop(out)


COMPONENT_ORDER = ['cnn', 'bilstm', 'attention']


class HybridClassifier(nn.Module):
    """Satu kelas untuk SEMUA skenario hybrid di nb3 & nb4 (dan objective Optuna komponen).

    encoder_name : nama model HF (mis. 'bert-base-uncased'), atau None kalau input berupa
                   hidden state yang sudah dihitung sebelumnya (dipakai saat Optuna).
    components   : subset terurut dari ['cnn', 'bilstm', 'attention']
    comp_params  : dict per komponen, mis. {'cnn': {'num_filters':128,'kernel_size':3,'dropout':0.3}}
    freeze_encoder: True  -> nb3 (BERT hanya feature extractor)
                    False -> nb4 (BERT ikut di-fine-tune)
    use_cls      : tambahkan representasi [CLS] ke fitur (dipakai di nb4, sama seperti versi lama)

    Alur: hidden state -> [CNN] -> [BiLSTM] -> pooling -> FC -> BN -> ReLU -> Dropout -> FC
    Pooling = masked max + masked mean (+ attention vector kalau ada 'attention').
    """

    def __init__(self, num_classes, components, comp_params, encoder_name=None,
                 freeze_encoder=True, use_cls=False, encoder_dropout=None,
                 hidden_size=768, fc_hidden=256, fc_dropout=0.3):
        super().__init__()
        assert all(c in COMPONENT_ORDER for c in components), components
        self.components = [c for c in COMPONENT_ORDER if c in components]
        self.freeze_encoder = freeze_encoder
        self.use_cls = use_cls

        self.encoder = None
        if encoder_name is not None:
            from transformers import AutoConfig, AutoModel
            name = resolve_model_name(encoder_name)
            cfg_kwargs = {}
            if encoder_dropout is not None and not freeze_encoder:
                cfg_kwargs['hidden_dropout_prob'] = encoder_dropout
            config = AutoConfig.from_pretrained(name, **cfg_kwargs)
            self.encoder = AutoModel.from_pretrained(name, config=config)
            hidden_size = self.encoder.config.hidden_size
            if freeze_encoder:
                for p in self.encoder.parameters():
                    p.requires_grad = False
                self.encoder.eval()

        dim = hidden_size
        self.blocks = nn.ModuleDict()
        if 'cnn' in self.components:
            p = comp_params['cnn']
            self.blocks['cnn'] = CNNBlock(dim, p['num_filters'], p['kernel_size'], p['dropout'],
                                          p.get('num_layers', 1))
            dim = self.blocks['cnn'].out_dim
        if 'bilstm' in self.components:
            p = comp_params['bilstm']
            self.blocks['bilstm'] = BiLSTMBlock(dim, p['hidden_size'], p['num_layers'], p['dropout'])
            dim = self.blocks['bilstm'].out_dim
        feat_dim = 2 * dim
        if 'attention' in self.components:
            p = comp_params['attention']
            self.blocks['attention'] = AdditiveAttention(dim, p['attn_dim'])
            feat_dim += dim
        if use_cls:
            feat_dim += hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, fc_hidden),
            nn.BatchNorm1d(fc_hidden),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.encoder is not None and self.freeze_encoder:
            self.encoder.eval()     # BERT beku selalu mode eval (dropout BERT mati)
        return self

    def encode(self, input_ids, attention_mask):
        if self.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state

    def forward(self, inputs, attention_mask):
        # inputs = input_ids (kalau ada encoder) atau hidden state (B, L, H) yang sudah dihitung
        x = self.encode(inputs, attention_mask) if self.encoder is not None else inputs
        x = x.float() if x.dtype == torch.float16 and not torch.is_autocast_enabled() else x
        cls = x[:, 0]
        mask = attention_mask
        if 'cnn' in self.blocks:
            x = self.blocks['cnn'](x, mask)
        if 'bilstm' in self.blocks:
            x = self.blocks['bilstm'](x, mask)
        feats = []
        if self.use_cls:
            feats.append(cls)
        if 'attention' in self.blocks:
            attn_vec, _ = self.blocks['attention'](x, mask)
            feats.append(attn_vec)
        feats += [masked_max(x, mask), masked_mean(x, mask)]
        return self.classifier(torch.cat([f.to(feats[-1].dtype) for f in feats], dim=1))


class TransformerClassifier(nn.Module):
    """BERT / MentalBERT / MentalRoBERTa + classification head bawaan HuggingFace (nb2).
    `dropout` = dropout LAPISAN TAMBAHAN (classification head). Dropout di dalam transformer
    tetap mengikuti konfigurasi model pralatih (sesuai tabel parameter di docx)."""

    def __init__(self, model_name, num_classes, dropout=None):
        super().__init__()
        from transformers import AutoConfig, AutoModelForSequenceClassification
        name = resolve_model_name(model_name)
        kwargs = {'num_labels': num_classes}
        if dropout is not None:
            kwargs.update(classifier_dropout=dropout)
        config = AutoConfig.from_pretrained(name, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, config=config)

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


# =============================================================================
# 5. TRAINING
# =============================================================================

NO_DECAY = ('bias', 'LayerNorm.weight', 'LayerNorm.bias', 'layer_norm.weight',
            'layer_norm.bias', 'bn.', 'classifier.1.')


def _split_decay(named_params, lr, weight_decay, tag):
    decay, no_decay = [], []
    for n, p in named_params:
        if not p.requires_grad:
            continue
        (no_decay if any(k in n for k in NO_DECAY) else decay).append(p)
    groups = []
    if decay:
        groups.append({'params': decay, 'lr': lr, 'weight_decay': weight_decay, 'name': tag})
    if no_decay:
        groups.append({'params': no_decay, 'lr': lr, 'weight_decay': 0.0, 'name': tag + '_nodecay'})
    return groups


def transformer_param_groups(model, lr, weight_decay):
    return _split_decay(model.named_parameters(), lr, weight_decay, 'transformer')


def hybrid_param_groups(model, encoder_cfg, comp_cfgs, classifier_cfg):
    """INI INTI 'masing-masing komponen pakai parameternya sendiri':
    setiap bagian model punya learning rate & weight decay sendiri di AdamW.
      encoder_cfg   : {'lr', 'weight_decay'} hasil Optuna BERT (diabaikan kalau encoder beku)
      comp_cfgs     : {'cnn': {'lr','weight_decay'}, 'bilstm': {...}, 'attention': {...}}
      classifier_cfg: {'lr','weight_decay'} untuk layer FC terakhir
    """
    def named(module, prefix):
        return [(f'{prefix}.{n}', p) for n, p in module.named_parameters()]

    groups = []
    if model.encoder is not None and not model.freeze_encoder:
        groups += _split_decay(named(model.encoder, 'encoder'), encoder_cfg['lr'],
                               encoder_cfg['weight_decay'], 'encoder')
    for name, block in model.blocks.items():
        groups += _split_decay(named(block, name), comp_cfgs[name]['lr'],
                               comp_cfgs[name]['weight_decay'], name)
    groups += _split_decay(named(model.classifier, 'classifier'), classifier_cfg['lr'],
                           classifier_cfg['weight_decay'], 'classifier')
    return groups


def trainable_state_dict(model):
    """State dict tanpa bobot encoder yang dibekukan (hemat ruang Drive ~400MB per file)."""
    sd = model.state_dict()
    if getattr(model, 'freeze_encoder', False) and getattr(model, 'encoder', None) is not None:
        sd = {k: v for k, v in sd.items() if not k.startswith('encoder.')}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def load_trainable_state(model, sd):
    strict = not (getattr(model, 'freeze_encoder', False) and getattr(model, 'encoder', None) is not None)
    model.load_state_dict(sd, strict=strict)


def _get_rng_state():
    st = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        st['cuda'] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    random.setstate(st['python'])
    np.random.set_state(st['numpy'])
    torch.set_rng_state(st['torch'])
    if 'cuda' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['cuda'])


def evaluate(model, loader, criterion, device, use_amp=True):
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    amp = use_amp and device.type == 'cuda'
    with torch.no_grad():
        for batch in loader:
            x, mask, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x, mask)
                loss = criterion(logits.float(), y)
            total_loss += loss.item()
            preds.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(y.cpu().numpy())
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    return {
        'loss': total_loss / max(len(loader), 1),
        'acc': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        'f1_micro': f1_score(labels, preds, average='micro', zero_division=0),
        'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0),
        'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
        'preds': preds, 'labels': labels,
    }


def train_model(model, loaders, param_groups, *, epochs, warmup_ratio, label_smoothing,
                class_weights, device, patience=2, use_amp=True, max_grad_norm=1.0,
                ckpt_path=None, trial=None, log_every=200, name='model', keep_best_state=True, seed=42,
                accum_steps=1):
    """Loop training umum.
    - accum_steps: gradient accumulation. Batch efektif = batch loader x accum_steps
      (mis. loader 8 x 4 = batch 32) supaya batch besar tetap muat di memori GPU T4.
    - Model terbaik dipilih dari F1-macro VALIDATION (test tidak disentuh di sini).
    - Early stopping kalau F1-macro val tidak naik selama `patience` epoch.
    - ckpt_path: checkpoint per epoch (bisa lanjut kalau Colab putus).
    - trial: objek Optuna; F1 val dilaporkan tiap epoch supaya trial jelek bisa di-prune.
    Return: (history, best_state_dict, best_val_metrics, best_epoch)
    """
    from transformers import get_linear_schedule_with_warmup

    optimizer = torch.optim.AdamW(param_groups, eps=1e-8)
    accum_steps = max(int(accum_steps), 1)
    steps_per_epoch = -(-len(loaders['train']) // accum_steps)
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(warmup_ratio * total_steps), num_training_steps=total_steps)
    weight = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    amp = use_amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    history = defaultdict(list)
    best_f1, best_state, best_val, best_epoch, bad_epochs, start_epoch = -1.0, None, None, 0, 0, 1

    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        load_trainable_state(model, ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        history = defaultdict(list, ck['history'])
        best_f1, best_state, best_val = ck['best_f1'], ck['best_state'], ck['best_val']
        best_epoch, bad_epochs, start_epoch = ck['best_epoch'], ck['bad_epochs'], ck['epoch'] + 1
        if 'rng' in ck:
            _set_rng_state(ck['rng'])
        print(f'==> Checkpoint ditemukan, lanjut dari epoch {start_epoch}/{epochs} '
              f'(best val F1-macro sejauh ini {best_f1:.4f})')

    for epoch in range(start_epoch, epochs + 1):
        if bad_epochs >= patience:
            break
        model.train()
        # urutan shuffle tiap epoch ditentukan oleh (seed, epoch) -> hasil sama walau notebook
        # dijalankan ulang / dilanjutkan dari checkpoint / urutan skenario berbeda
        sampler = getattr(loaders['train'], 'sampler', None)
        if getattr(sampler, 'generator', None) is not None:
            sampler.generator.manual_seed(seed * 1000 + epoch)
        t0, running = time.time(), 0.0
        n_batches = len(loaders['train'])
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loaders['train'], 1):
            x, mask, y = [b.to(device, non_blocking=True) for b in batch]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x, mask)
            loss = criterion(logits.float(), y)
            scaler.scale(loss / accum_steps).backward()
            if step % accum_steps == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            if log_every and step % log_every == 0:
                print(f'  [{name}] epoch {epoch} batch {step}/{len(loaders["train"])} '
                      f'| loss {running / step:.4f} | {format_time(time.time() - t0)}')
        train_loss = running / max(len(loaders['train']), 1)
        val = evaluate(model, loaders['val'], criterion, device, use_amp)

        for k, v in [('train_loss', train_loss), ('val_loss', val['loss']), ('val_acc', val['acc']),
                     ('f1_macro', val['f1_macro']), ('f1_micro', val['f1_micro']),
                     ('f1_weighted', val['f1_weighted'])]:
            history[k].append(float(v))
        print(f'[{name}] epoch {epoch}/{epochs} | train loss {train_loss:.4f} | val loss {val["loss"]:.4f} '
              f'| val acc {val["acc"]:.4f} | val F1-macro {val["f1_macro"]:.4f} | {format_time(time.time() - t0)}')

        if val['f1_macro'] > best_f1:
            best_f1, best_epoch, bad_epochs = val['f1_macro'], epoch, 0
            best_state = trainable_state_dict(model) if keep_best_state else None
            best_val = {k: float(v) for k, v in val.items() if k not in ('preds', 'labels')}
        else:
            bad_epochs += 1
            print(f'  tidak ada peningkatan ({bad_epochs}/{patience})')

        if trial is not None:
            import optuna
            trial.report(val['f1_macro'], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if ckpt_path:
            torch.save({'model': trainable_state_dict(model), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                        'history': dict(history), 'best_f1': best_f1, 'best_state': best_state,
                        'best_val': best_val, 'best_epoch': best_epoch, 'bad_epochs': bad_epochs,
                        'epoch': epoch, 'rng': _get_rng_state()}, ckpt_path + '.tmp')
            os.replace(ckpt_path + '.tmp', ckpt_path)

    if bad_epochs >= patience and best_epoch < epochs:
        print(f'  early stopping, epoch terbaik = {best_epoch}')
    return dict(history), best_state, best_val, best_epoch


# =============================================================================
# 6. SKENARIO (nb2, nb3, nb4)
# =============================================================================

def run_scenario(name, category, build_model, build_param_groups, train_cfg, loaders,
                 class_weights, label_names, out_dir, seed, device, used_params,
                 keep_weights=False, use_amp=True, plot=True):
    """Menjalankan 1 skenario untuk 1 seed:
    train -> ambil epoch terbaik (val F1-macro) -> evaluasi test SATU kali -> simpan hasil.
    Kalau hasil skenario+seed ini sudah ada, langsung di-load (tidak training ulang).
    """
    slug = f'{slugify(name)}_seed{seed}'
    res_dir = output_dir(out_dir, 'results')
    res_path = os.path.join(res_dir, f'{slug}.json')
    if os.path.exists(res_path):
        res = load_json(res_path)
        print(f'==> [{name} | seed {seed}] sudah selesai sebelumnya, hasil di-load dari {res_path}')
        print(f'    Test acc {res["test"]["acc"] * 100:.2f}% | Test F1-macro {res["test"]["f1_macro"] * 100:.2f}%')
        return res

    print(f'\n{"=" * 70}\n{name}  (seed {seed})\n{"=" * 70}')
    set_seed(seed)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = build_model().to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'total params {n_total:,} | trainable {n_train:,}')
    for g in build_param_groups(model):
        print(f'  param group {g["name"]:22s} lr={g["lr"]:.2e} wd={g["weight_decay"]}')

    t0 = time.time()
    ckpt_path = os.path.join(out_dir, f'ckpt_{slug}.pt')
    history, best_state, best_val, best_epoch = train_model(
        model, loaders, build_param_groups(model), class_weights=class_weights, device=device,
        ckpt_path=ckpt_path, use_amp=use_amp, name=name, seed=seed, **train_cfg)
    train_time = time.time() - t0

    load_trainable_state(model, best_state)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device))
    test = evaluate(model, loaders['test'], criterion, device, use_amp)
    print(f'\n[{name}] TEST | acc {test["acc"] * 100:.2f}% | F1-macro {test["f1_macro"] * 100:.2f}% '
          f'| F1-micro {test["f1_micro"] * 100:.2f}% | F1-weighted {test["f1_weighted"] * 100:.2f}%')
    print(classification_report(test['labels'], test['preds'], target_names=label_names, digits=4,
                                zero_division=0))

    res = {
        'model_name': name, 'category': category, 'seed': seed, 'best_epoch': best_epoch,
        'train_time_sec': train_time, 'params_used': used_params, 'train_cfg': train_cfg,
        'n_params_total': n_total, 'n_params_trainable': n_train,
        'val': best_val,
        'test': {k: float(v) for k, v in test.items() if k not in ('preds', 'labels')},
        'test_preds': test['preds'].tolist(), 'test_labels': test['labels'].tolist(),
        'classification_report': classification_report(
            test['labels'], test['preds'], target_names=label_names, output_dict=True, zero_division=0),
        'history': history,
    }
    if plot:
        plot_history(history, name, os.path.join(out_dir, f'history_{slug}.png'))
        plot_confusion(test['labels'], test['preds'], label_names, name,
                       os.path.join(out_dir, f'cm_{slug}.png'))
    if keep_weights:
        torch.save(best_state, os.path.join(out_dir, f'best_{slug}.pt'))
    save_json(res, res_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


def plot_history(history, title, path=None):
    import matplotlib.pyplot as plt
    if not history or not history.get('val_acc'):
        return
    ep = range(1, len(history['val_acc']) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(ep, history['train_loss'], '-o', label='train loss')
    ax[0].plot(ep, history['val_loss'], '-o', label='val loss')
    ax[0].set_title('Loss per epoch')
    ax[1].plot(ep, history['val_acc'], '-o', color='seagreen', label='val accuracy')
    ax[1].set_title('Val accuracy per epoch')
    ax[2].plot(ep, history['f1_macro'], '-o', label='F1-macro')
    ax[2].plot(ep, history['f1_weighted'], '-^', label='F1-weighted')
    ax[2].set_title('Val F1 per epoch')
    for a in ax:
        a.set_xlabel('epoch')
        a.legend()
        a.grid(alpha=0.3)
    plt.suptitle(f'Training history - {title}')
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_confusion(labels, preds, label_names, title, path=None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    cm = confusion_matrix(labels, preds, labels=list(range(len(label_names))))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_names,
                yticklabels=label_names, linewidths=0.5, ax=ax)
    ax.set_title(f'Confusion matrix - {title}')
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    plt.xticks(rotation=30)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)


def extract_features(encoder_name, loader, device, use_amp=True):
    """Hitung last_hidden_state BERT BEKU satu kali untuk seluruh data (dipakai saat Optuna
    CNN/BiLSTM/Attention). Karena BERT-nya beku, hasilnya sama persis tiap epoch, jadi tidak
    perlu dihitung ulang di setiap trial. Disimpan float16 di RAM."""
    from transformers import AutoModel
    enc = AutoModel.from_pretrained(resolve_model_name(encoder_name)).to(device).eval()
    H = enc.config.hidden_size
    n = len(loader.dataset)
    L = loader.dataset.tensors[0].shape[1]
    feats = torch.empty((n, L, H), dtype=torch.float16)
    masks, labels, i = [], [], 0
    amp = use_amp and device.type == 'cuda'
    with torch.no_grad():
        for x, mask, y in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                h = enc(input_ids=x.to(device), attention_mask=mask.to(device)).last_hidden_state
            feats[i:i + len(x)] = h.to(torch.float16).cpu()
            masks.append(mask)
            labels.append(y)
            i += len(x)
    del enc
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'  fitur {tuple(feats.shape)} = {feats.numel() * 2 / 1024 ** 3:.2f} GB')
    return TensorDataset(feats, torch.cat(masks), torch.cat(labels))


# =============================================================================
# 7. OPTUNA
# =============================================================================

def suggest_from_space(trial, space):
    """space: {'lr': {'type': 'float', 'low': 1e-5, 'high': 5e-5, 'log': True}, ...}
    Tipe: 'float', 'int', 'categorical'. Key yang diawali '_' (catatan sumber) diabaikan."""
    params = {}
    for name, s in space.items():
        if name.startswith('_'):
            continue
        t = s['type']
        if t == 'float':
            params[name] = trial.suggest_float(name, s['low'], s['high'], log=s.get('log', False),
                                               step=s.get('step'))
        elif t == 'int':
            params[name] = trial.suggest_int(name, s['low'], s['high'], step=s.get('step', 1))
        elif t == 'categorical':
            params[name] = trial.suggest_categorical(name, s['choices'])
        else:
            raise ValueError(f'tipe tidak dikenal: {t}')
    return params


def open_study(study_name, persist_dir, seed=42, n_startup_trials=3, n_warmup_steps=1, tpe_startup_trials=10):
    """Study Optuna yang AMAN kalau Colab putus.
    tpe_startup_trials: jumlah trial acak di awal sebelum TPE mulai memilih parameter berdasarkan
    hasil trial sebelumnya. n_startup_trials / n_warmup_steps: pengaturan MedianPruner
    (pruning baru aktif setelah n_startup_trials trial selesai dan setelah epoch ke-n_warmup_steps).
    Database sqlite dikerjakan di disk lokal (/tmp, lebih stabil daripada sqlite langsung di
    Google Drive), lalu disalin ke `persist_dir` setiap 1 trial selesai. Saat notebook
    dijalankan ulang, database dari Drive disalin balik dan study dilanjutkan."""
    import optuna
    local_dir = os.path.join('/tmp', 'optuna_db')
    os.makedirs(local_dir, exist_ok=True)
    os.makedirs(persist_dir, exist_ok=True)
    fname = f'{study_name}.db'
    local_db, persist_db = os.path.join(local_dir, fname), os.path.join(persist_dir, fname)
    # salinan di Drive = sumber utama. Kalau di Drive tidak ada (mis. sengaja dihapus untuk
    # mengulang dari nol), salinan lokal lama juga dibuang supaya tidak ikut ter-load.
    if os.path.exists(persist_db):
        shutil.copy(persist_db, local_db)
    elif os.path.exists(local_db):
        os.remove(local_db)
    study = optuna.create_study(
        study_name=study_name, storage=f'sqlite:///{local_db}', load_if_exists=True,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=tpe_startup_trials),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup_trials,
                                           n_warmup_steps=n_warmup_steps))

    def backup_callback(study_, trial_):
        shutil.copy(local_db, persist_db + '.tmp')
        os.replace(persist_db + '.tmp', persist_db)

    return study, backup_callback


def n_finished_trials(study):
    import optuna
    return len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                        optuna.trial.TrialState.PRUNED)])


def run_study(study, objective, n_trials, callback, timeout=None):
    """Menjalankan trial yang BELUM ada saja (study bisa dilanjutkan).
    timeout (detik): tidak memulai trial baru setelah lewat batas ini.
    Return best trial, atau None kalau belum ada trial yang selesai."""
    import optuna
    remaining = n_trials - n_finished_trials(study)
    # trial yang 'RUNNING' di database berarti terputus di tengah jalan -> dianggap gagal
    print(f'[{study.study_name}] trial selesai: {n_finished_trials(study)} | sisa: {max(remaining, 0)}')
    if remaining > 0 and objective is not None:
        study.optimize(objective, n_trials=remaining, callbacks=[callback], timeout=timeout,
                       gc_after_trial=True, catch=(torch.cuda.OutOfMemoryError,))
        left = n_trials - n_finished_trials(study)
        if left > 0:
            print(f'[{study.study_name}] berhenti karena batas waktu sesi, sisa {left} trial di sesi berikutnya.')
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        print(f'[{study.study_name}] belum ada trial yang selesai.')
        return None
    best = study.best_trial
    print(f'[{study.study_name}] best val F1-macro = {best.value:.4f} (trial #{best.number})')
    for k, v in best.params.items():
        print(f'    {k:16s} = {v}')
    return best


def update_best_params(path, key, best_trial, fixed=None):
    """Simpan best params satu model ke best_params.json (digabung dengan model lain)."""
    allp = load_json(path) if os.path.exists(path) else {}
    entry = dict(best_trial.params)
    if fixed:
        entry.update({k: v for k, v in fixed.items() if k not in entry})
    entry['_best_val_f1_macro'] = best_trial.value
    entry['_best_epoch'] = best_trial.user_attrs.get('best_epoch')
    entry['_trial_number'] = best_trial.number
    allp[key] = entry
    save_json(allp, path)
    return entry


def export_study(study, out_dir):
    """Simpan tabel semua trial (CSV) + grafik optimization history & param importance (PNG)
    untuk lampiran / bab hasil."""
    import matplotlib.pyplot as plt
    import optuna
    df = study.trials_dataframe()
    df.to_csv(os.path.join(out_dir, f'trials_{study.study_name}.csv'), index=False)
    try:
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
        plot_optimization_history(study)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'history_{study.study_name}.png'), dpi=150)
        plt.show()
        n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        if n_complete >= 2 and len(study.best_trial.params) > 1:
            plot_param_importances(study)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f'importance_{study.study_name}.png'), dpi=150)
            plt.show()
    except Exception as e:
        print(f'(grafik optuna dilewati: {e})')
    return df


def scenario_settings(components, best, freeze_encoder, head_fixed, encoder_key='bert', micro_batch=8):
    """Aturan penggabungan parameter untuk skenario hybrid (nb3 & nb4):
    - Tiap komponen (CNN/BiLSTM/Attention) memakai arsitektur, dropout, lr & weight decay
      hasil Optuna komponen itu sendiri.
    - Layer FC terakhir ikut parameter komponen TERAKHIR sebelum FC (urutan CNN -> BiLSTM ->
      Attention), karena output komponen itulah yang langsung masuk ke FC.
    - nb4 (BERT di-fine-tune): bagian BERT memakai lr & weight decay hasil Optuna BERT;
      epoch, batch size, warmup, label smoothing juga ikut BERT karena BERT yang paling menentukan
      proses training. Dropout internal BERT tetap bawaan model pralatih.
    - nb3 (BERT beku): epoch & label smoothing = hasil Optuna komponen (untuk gabungan beberapa
      komponen, ikut komponen TERAKHIR, sama dengan aturan layer FC). Batch size, warmup, patience
      mengikuti setting tetap (`head_fixed`), sama dengan setting saat Optuna komponen.
    """
    comps = [c for c in COMPONENT_ORDER if c in components]
    comp_params, comp_opt = {}, {}
    for c in comps:
        b = best[c]
        comp_opt[c] = {'lr': b['lr'], 'weight_decay': b.get('weight_decay', head_fixed['weight_decay'])}
        if c == 'cnn':
            comp_params[c] = {'num_filters': b['num_filters'], 'kernel_size': b['kernel_size'],
                              'num_layers': int(b.get('num_layers', 1)), 'dropout': b['dropout']}
        elif c == 'bilstm':
            comp_params[c] = {'hidden_size': b['hidden_size'], 'num_layers': b['num_layers'],
                              'dropout': b['dropout']}
        else:
            comp_params[c] = {'attn_dim': b['attn_dim'], 'dropout': b['dropout']}
    last = comps[-1]
    classifier_opt = dict(comp_opt[last])
    fc_dropout = best[last]['dropout']

    if freeze_encoder:
        encoder_opt, encoder_dropout = None, None
        batch_size = int(head_fixed.get('batch_size', micro_batch))
        train_cfg = {'epochs': int(best[last].get('epochs', head_fixed['epochs'])),
                     'warmup_ratio': best[last].get('warmup_ratio', head_fixed['warmup_ratio']),
                     'label_smoothing': best[last].get('label_smoothing', head_fixed['label_smoothing']),
                     'patience': head_fixed['patience'], 'accum_steps': max(batch_size // micro_batch, 1)}
    else:
        e = best[encoder_key]
        encoder_opt = {'lr': e['lr'], 'weight_decay': e['weight_decay']}
        encoder_dropout = None                     # dropout internal BERT = bawaan model pralatih
        batch_size = int(e.get('batch_size', micro_batch))
        train_cfg = {'epochs': int(e['epochs']), 'warmup_ratio': e['warmup_ratio'],
                     'label_smoothing': e['label_smoothing'], 'patience': head_fixed['patience'],
                     'accum_steps': max(batch_size // micro_batch, 1)}
    used = {'components': comps, 'comp_params': comp_params, 'comp_opt': comp_opt,
            'classifier_opt': classifier_opt, 'fc_dropout': fc_dropout,
            'encoder_opt': encoder_opt, 'encoder_dropout': encoder_dropout,
            'classifier_follows': last, 'batch_size': batch_size,
            'epochs_follows': last if freeze_encoder else encoder_key}
    return used, train_cfg
