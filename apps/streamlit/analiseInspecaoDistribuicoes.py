#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dashboard Interativo para Análise e Inspeção de Distribuições de Emoções.

Funcionalidades:
1. Distribuição das emoções prevalentes com base na emoção mais provável (Top-1 da distribuição).
2. Distribuição das emoções prevalentes com base na emoção anotada (coluna 'emotion').
3. Discrepância multidimensional entre Valence/Arousal (VA) e a emoção anotada.
4. Matriz de Confusão e Mismatch entre Anotação e Distribuição.
5. Detecção de Pontos de Atenção (erros de anotação, ruído de label e ambiguidade).
6. Inspetor individual de amostras e faces (com suporte a pasta local e URL).
"""

import os
import re
import urllib.parse
from typing import Dict, List, Optional, Tuple

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# Configuração da página
st.set_page_config(
    page_title="Inspeção de Distribuições de Emoções & VA",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constantes canônicas das emoções
CANONICAL_EMOTIONS = ['happy', 'sad', 'surprised', 'fearful', 'disgusted', 'angry', 'contempt', 'neutral']

SYNONYM_MAP = {
    'disgust': 'disgusted',
    'disgusted': 'disgusted',
    'fear': 'fearful',
    'fearful': 'fearful',
    'surprise': 'surprised',
    'surprised': 'surprised',
    'happiness': 'happy',
    'happy': 'happy',
    'sadness': 'sad',
    'sad': 'sad',
    'anger': 'angry',
    'angry': 'angry',
    'neutral': 'neutral',
    'contempt': 'contempt',
    'contemptuous': 'contempt'
}

EMOTION_COLORS = {
    'happy': '#22c55e',       # Verde vivo
    'sad': '#3b82f6',         # Azul
    'surprised': '#eab308',   # Amarelo
    'fearful': '#a855f7',     # Roxo
    'disgusted': '#84cc16',   # Lima/Verde escuro
    'angry': '#ef4444',       # Vermelho
    'contempt': '#f97316',    # Laranja
    'neutral': '#6b7280'      # Cinza
}

# Médias e desvios-padrão teóricos canônicos de Valence, Arousal e Dominance
DEFAULT_VA_CENTROIDS = {
    'happy': {'valence': 0.81, 'valence_std': 0.21, 'arousal': 0.51, 'arousal_std': 0.26, 'dominance': 0.46, 'dominance_std': 0.38, 'quadrant': 'Q1 (V+, A+)'},
    'sad': {'valence': -0.63, 'valence_std': 0.23, 'arousal': -0.27, 'arousal_std': 0.34, 'dominance': -0.33, 'dominance_std': 0.22, 'quadrant': 'Q3 (V-, A-)'},
    'surprised': {'valence': 0.40, 'valence_std': 0.30, 'arousal': 0.67, 'arousal_std': 0.27, 'dominance': -0.13, 'dominance_std': 0.38, 'quadrant': 'Q1 (V+, A+)'},
    'fearful': {'valence': -0.64, 'valence_std': 0.20, 'arousal': 0.60, 'arousal_std': 0.32, 'dominance': -0.21, 'dominance_std': 0.27, 'quadrant': 'Q2 (V-, A+)'},
    'disgusted': {'valence': -0.60, 'valence_std': 0.20, 'arousal': 0.35, 'arousal_std': 0.41, 'dominance': 0.11, 'dominance_std': 0.34, 'quadrant': 'Q2 (V-, A+)'},
    'angry': {'valence': -0.51, 'valence_std': 0.20, 'arousal': 0.59, 'arousal_std': 0.33, 'dominance': 0.25, 'dominance_std': 0.39, 'quadrant': 'Q2 (V-, A+)'},
    'contempt': {'valence': -0.23, 'valence_std': 0.39, 'arousal': 0.31, 'arousal_std': 0.33, 'dominance': 0.18, 'dominance_std': 0.29, 'quadrant': 'Q2 (V-, A+)'},
    'neutral': {'valence': 0.00, 'valence_std': 0.15, 'arousal': 0.00, 'arousal_std': 0.15, 'dominance': 0.00, 'dominance_std': 0.15, 'quadrant': 'Centro'}
}
THEORETICAL_VA_CENTROIDS = DEFAULT_VA_CENTROIDS


# ==============================================================================
# Funções Utilitárias & Processamento de Dados
# ==============================================================================

def is_url(path_or_url: str) -> bool:
    """Verifica se a string fornecida representa uma URL HTTP/HTTPS."""
    if not path_or_url:
        return False
    s = str(path_or_url).strip().lower()
    return s.startswith(("http://", "https://", "ftp://", "localhost:", "127.0.0.1:"))


def normalize_url(path_or_url: str) -> str:
    """Normaliza string de URL adicionando esquema se necessário."""
    s = str(path_or_url).strip()
    if s.lower().startswith(("localhost:", "127.0.0.1:")):
        return f"http://{s}"
    return s


@st.cache_data
def scan_candidate_csv_files() -> Dict[str, str]:
    """Varre pastas locais do repositório procurando CSVs com layouts de distribuição."""
    candidates = {}
    search_dirs = [".", "data/annotations", "csvs", "outputs", "data/predictions"]
    for s_dir in search_dirs:
        if os.path.exists(s_dir):
            try:
                for fname in sorted(os.listdir(s_dir)):
                    if fname.endswith(".csv") and not fname.endswith("_labels.csv"):
                        fpath = os.path.join(s_dir, fname)
                        if os.path.isfile(fpath):
                            try:
                                with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                                    first_line = fp.readline().lower()
                                    if "valence" in first_line and any(e in first_line for e in ['happy', 'sad', 'angry']):
                                        label = f"{fname} ({s_dir})" if s_dir != "." else fname
                                        candidates[label] = fpath
                            except Exception:
                                pass
            except Exception:
                pass
    return candidates


@st.cache_data
def scan_centroid_csv_files() -> Dict[str, str]:
    """Varre pastas locais procurando arquivos CSV de centróides e parâmetros VAD."""
    candidates = {}
    search_dirs = [".", "data/annotations", "csvs", "data"]
    for s_dir in search_dirs:
        if os.path.exists(s_dir):
            try:
                for fname in sorted(os.listdir(s_dir)):
                    if fname.lower().endswith(".csv") and not fname.endswith("_labels.csv"):
                        fpath = os.path.join(s_dir, fname)
                        if os.path.isfile(fpath):
                            try:
                                with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                                    first_line = fp.readline().lower()
                                    if "valence mean" in first_line or "valence std" in first_line or ("class" in first_line and "valence" in first_line):
                                        label = f"{fname} ({s_dir})" if s_dir != "." else fname
                                        candidates[label] = fpath
                            except Exception:
                                pass
            except Exception:
                pass
    return candidates


def parse_centroids_csv(source) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame, str]:
    """
    Carrega e normaliza os centróides e desvios-padrão a partir de um arquivo CSV,
    Streamlit UploadedFile ou DataFrame.
    """
    if source is None:
        df_default = pd.DataFrame([
            {
                'Classe': k,
                'Valence (Média)': v['valence'],
                'Valence (Std)': v['valence_std'],
                'Arousal (Média)': v['arousal'],
                'Arousal (Std)': v['arousal_std'],
                'Dominance (Média)': v.get('dominance', 0.0),
                'Dominance (Std)': v.get('dominance_std', 0.25),
                'Quadrante': v['quadrant']
            }
            for k, v in DEFAULT_VA_CENTROIDS.items()
        ])
        return DEFAULT_VA_CENTROIDS.copy(), df_default, "Padrão Canônico (AffectNet)"
        
    try:
        if isinstance(source, pd.DataFrame):
            df_c = source.copy()
            source_label = "DataFrame Fornecido"
        elif hasattr(source, 'read'):
            # UploadedFile do Streamlit
            if hasattr(source, 'seek'):
                source.seek(0)
            df_c = pd.read_csv(source)
            source_label = getattr(source, 'name', 'Arquivo Enviado via Upload')
        elif isinstance(source, str):
            if not os.path.exists(source):
                return DEFAULT_VA_CENTROIDS.copy(), pd.DataFrame(), f"Arquivo não encontrado: {source}"
            df_c = pd.read_csv(source)
            source_label = os.path.basename(source)
        else:
            return DEFAULT_VA_CENTROIDS.copy(), pd.DataFrame(), "Fonte Inválida"
    except Exception as e:
        return DEFAULT_VA_CENTROIDS.copy(), pd.DataFrame(), f"Erro ao ler CSV: {e}"

    # Normalizar nomes de colunas
    col_mapping = {}
    for c in df_c.columns:
        low = str(c).strip().lower()
        if low in ['class', 'classe', 'emotion', 'label', 'name', 'emo']:
            col_mapping[c] = 'class'
        elif low in ['valence mean', 'valence_mean', 'val_mean', 'val_m', 'valence', 'val', 'mu_v', 'mean_v', 'mean_valence']:
            col_mapping[c] = 'valence'
        elif low in ['valence std', 'valence_std', 'val_std', 'std_v', 'sigma_v', 'desvio_v', 'desvio_valence']:
            col_mapping[c] = 'valence_std'
        elif low in ['arousal mean', 'arousal_mean', 'aro_mean', 'aro_m', 'arousal', 'aro', 'mu_a', 'mean_a', 'mean_arousal']:
            col_mapping[c] = 'arousal'
        elif low in ['arousal std', 'arousal_std', 'aro_std', 'std_a', 'sigma_a', 'desvio_a', 'desvio_arousal']:
            col_mapping[c] = 'arousal_std'
        elif low in ['dominance mean', 'dominance_mean', 'dom_mean', 'dom_m', 'dominance', 'dom', 'mu_d', 'mean_d', 'mean_dominance']:
            col_mapping[c] = 'dominance'
        elif low in ['dominance std', 'dominance_std', 'dom_std', 'std_d', 'sigma_d', 'desvio_d', 'desvio_dominance']:
            col_mapping[c] = 'dominance_std'
            
    df_norm = df_c.rename(columns=col_mapping)
    
    if 'class' not in df_norm.columns:
        # Se a primeira coluna for texto, usar como classe
        first_col = df_norm.columns[0]
        df_norm = df_norm.rename(columns={first_col: 'class'})
        
    centroids = {}
    records_display = []
    
    for _, row in df_norm.iterrows():
        raw_name = str(row['class']).strip().lower()
        canon_name = SYNONYM_MAP.get(raw_name, raw_name)
        
        v_mean = float(pd.to_numeric(row.get('valence', 0.0), errors='coerce') if pd.notnull(row.get('valence')) else 0.0)
        v_std = float(pd.to_numeric(row.get('valence_std', 0.20), errors='coerce') if pd.notnull(row.get('valence_std')) else 0.20)
        
        a_mean = float(pd.to_numeric(row.get('arousal', 0.0), errors='coerce') if pd.notnull(row.get('arousal')) else 0.0)
        a_std = float(pd.to_numeric(row.get('arousal_std', 0.25), errors='coerce') if pd.notnull(row.get('arousal_std')) else 0.25)
        
        d_mean = float(pd.to_numeric(row.get('dominance', 0.0), errors='coerce') if pd.notnull(row.get('dominance')) else 0.0)
        d_std = float(pd.to_numeric(row.get('dominance_std', 0.30), errors='coerce') if pd.notnull(row.get('dominance_std')) else 0.30)
        
        # Determinar quadrante
        if np.sqrt(v_mean**2 + a_mean**2) < 0.25:
            quadrant = 'Centro (Neutro)'
        elif v_mean >= 0 and a_mean >= 0:
            quadrant = 'Q1 (V+, A+)'
        elif v_mean < 0 and a_mean >= 0:
            quadrant = 'Q2 (V-, A+)'
        elif v_mean < 0 and a_mean < 0:
            quadrant = 'Q3 (V-, A-)'
        else:
            quadrant = 'Q4 (V+, A-)'
            
        centroids[canon_name] = {
            'valence': v_mean,
            'valence_std': max(v_std, 1e-4),
            'arousal': a_mean,
            'arousal_std': max(a_std, 1e-4),
            'dominance': d_mean,
            'dominance_std': max(d_std, 1e-4),
            'quadrant': quadrant
        }
        
        records_display.append({
            'Classe': canon_name,
            'Valence (Média)': round(v_mean, 3),
            'Valence (Std)': round(v_std, 3),
            'Arousal (Média)': round(a_mean, 3),
            'Arousal (Std)': round(a_std, 3),
            'Dominance (Média)': round(d_mean, 3),
            'Dominance (Std)': round(d_std, 3),
            'Quadrante': quadrant
        })
        
    # Se 'neutral' não estiver no CSV, injetar com valores canônicos (0, 0, 0)
    if 'neutral' not in centroids:
        centroids['neutral'] = {
            'valence': 0.0,
            'valence_std': 0.15,
            'arousal': 0.0,
            'arousal_std': 0.15,
            'dominance': 0.0,
            'dominance_std': 0.15,
            'quadrant': 'Centro (Neutro)'
        }
        records_display.append({
            'Classe': 'neutral',
            'Valence (Média)': 0.0,
            'Valence (Std)': 0.15,
            'Arousal (Média)': 0.0,
            'Arousal (Std)': 0.15,
            'Dominance (Média)': 0.0,
            'Dominance (Std)': 0.15,
            'Quadrante': 'Centro (Neutro) [Auto]'
        })
        
    df_display = pd.DataFrame(records_display)
    return centroids, df_display, source_label


def compute_distance(v: float, a: float, d: float, c_dict: Dict[str, float], metric: str = "euclidean_va") -> float:
    """Calcula a distância afetiva entre o ponto e o centróide usando a métrica selecionada."""
    mu_v = c_dict.get('valence', 0.0)
    mu_a = c_dict.get('arousal', 0.0)
    mu_d = c_dict.get('dominance', 0.0)
    std_v = max(c_dict.get('valence_std', 0.20), 1e-4)
    std_a = max(c_dict.get('arousal_std', 0.25), 1e-4)
    std_d = max(c_dict.get('dominance_std', 0.30), 1e-4)
    
    if metric == "normalized_va":
        # Distância Euclidiana Ponderada pelo Desvio-Padrão (Z-Score 2D)
        return float(np.sqrt(((v - mu_v) / std_v)**2 + ((a - mu_a) / std_a)**2))
    elif metric == "euclidean_vad":
        # Distância Euclidiana 3D
        return float(np.sqrt((v - mu_v)**2 + (a - mu_a)**2 + (d - mu_d)**2))
    elif metric == "normalized_vad":
        # Normalizada 3D
        return float(np.sqrt(((v - mu_v) / std_v)**2 + ((a - mu_a) / std_a)**2 + ((d - mu_d) / std_d)**2))
    else:
        # Padrão: Euclidiana 2D no plano Valence x Arousal
        return float(np.sqrt((v - mu_v)**2 + (a - mu_a)**2))


def standardize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Identifica e padroniza as colunas de probabilidades e metadados."""
    df_copy = df.copy()
    col_map = {}
    
    # 1. Mapear sinônimos de emoções
    for col in df_copy.columns:
        low = str(col).lower().strip()
        if low in SYNONYM_MAP:
            col_map[col] = SYNONYM_MAP[low]
        elif low in ['val', 'valence_mean']:
            col_map[col] = 'valence'
        elif low in ['aro', 'arousal_mean']:
            col_map[col] = 'arousal'
        elif low in ['dom', 'dominance_mean']:
            col_map[col] = 'dominance'
        elif low in ['label', 'actual_emotion', 'ground_truth']:
            col_map[col] = 'emotion'
        elif low in ['file', 'image', 'filepath']:
            col_map[col] = 'path'
            
    if col_map:
        df_copy = df_copy.rename(columns=col_map)
        
    # Detectar colunas de emoções presentes no DataFrame
    detected_emotions = [e for e in CANONICAL_EMOTIONS if e in df_copy.columns]
    
    # Padronizar coluna 'emotion' (Ground Truth)
    if 'emotion' in df_copy.columns:
        def clean_emotion_val(val):
            if pd.isna(val):
                return 'unknown'
            s_val = str(val).strip().lower()
            if s_val.isdigit():
                idx = int(s_val)
                affectnet_order = ["neutral", "happy", "sad", "surprised", "fearful", "disgusted", "angry", "contempt"]
                if 0 <= idx < len(affectnet_order):
                    return affectnet_order[idx]
            return SYNONYM_MAP.get(s_val, s_val)
            
        df_copy['emotion'] = df_copy['emotion'].apply(clean_emotion_val)
        
    return df_copy, detected_emotions


@st.cache_data
def process_distribution_dataset(
    df_raw: pd.DataFrame,
    sample_size: Optional[int] = None,
    custom_centroids: Optional[Dict[str, Dict[str, float]]] = None,
    centroids_source: str = "Padrão",
    df_centroids_display: Optional[pd.DataFrame] = None,
    dist_metric: str = "euclidean_va",
    dist_metric_name: str = "Euclidiana 2D (Valence, Arousal)"
) -> Tuple[pd.DataFrame, Dict]:
    """Processa o DataFrame, calcula métricas de consistência, rankings e discrepâncias VA."""
    df, emotion_cols = standardize_columns(df_raw)
    
    # Aplicar amostragem se solicitada
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        
    eps = 1e-12
    # Normalizar linhas de probabilidades se necessário
    prob_sums = df[emotion_cols].sum(axis=1)
    # Evita divisão por zero
    safe_sums = np.where(prob_sums <= eps, 1.0, prob_sums)
    for c in emotion_cols:
        df[c] = df[c] / safe_sums

    # 1. Emoção Mais Provável da Distribuição (Top-1)
    df['top_1_dist'] = df[emotion_cols].idxmax(axis=1)
    df['top_1_prob'] = df[emotion_cols].max(axis=1)
    
    # 2. Probabilidade atribuída à Emoção Anotada
    def get_annotated_prob(row):
        gt = row.get('emotion')
        if gt in emotion_cols:
            return float(row[gt])
        return 0.0
        
    df['annotated_prob'] = df.apply(get_annotated_prob, axis=1)
    
    # 3. Discrepância / Mismatch
    df['is_discrepant'] = df['emotion'] != df['top_1_dist']
    df['status'] = np.where(df['is_discrepant'], 'Discrepante (Mismatch)', 'Concordante (Match)')
    
    # 4. Margem de Discrepância: P(Top-1) - P(Anotada)
    df['discrepancy_margin'] = df['top_1_prob'] - df['annotated_prob']
    
    # 5. Posição de Rank da Emoção Anotada (1 = 1º lugar, 2 = 2º lugar, etc.)
    def get_annotated_rank(row):
        gt = row.get('emotion')
        if gt not in emotion_cols:
            return np.nan
        sorted_classes = list(row[emotion_cols].sort_values(ascending=False).index)
        try:
            return sorted_classes.index(gt) + 1
        except Exception:
            return np.nan
            
    df['annotated_rank'] = df.apply(get_annotated_rank, axis=1)
    
    # 6. Entropia de Shannon da Distribuição: H(P) = -sum(P * log2(P))
    probs_matrix = df[emotion_cols].values
    probs_safe = np.maximum(probs_matrix, eps)
    df['entropy'] = -np.sum(probs_safe * np.log2(probs_safe), axis=1)
    
    # 7. Métricas de Valence e Arousal
    has_va = 'valence' in df.columns and 'arousal' in df.columns
    if has_va:
        df['valence'] = pd.to_numeric(df['valence'], errors='coerce').fillna(0.0)
        df['arousal'] = pd.to_numeric(df['arousal'], errors='coerce').fillna(0.0)
        if 'dominance' in df.columns:
            df['dominance'] = pd.to_numeric(df['dominance'], errors='coerce').fillna(0.0)
        else:
            df['dominance'] = 0.0
            
        # Intensidade no plano VA: r = sqrt(V^2 + A^2)
        df['va_magnitude'] = np.sqrt(df['valence']**2 + df['arousal']**2)
        df['va_angle_deg'] = np.degrees(np.arctan2(df['arousal'], df['valence']))
        
        # Quadrante real do ponto
        def get_actual_quadrant(row):
            v, a = row['valence'], row['arousal']
            if np.sqrt(v**2 + a**2) < 0.25:
                return 'Centro (Neutro)'
            if v >= 0 and a >= 0:
                return 'Q1 (V+, A+)'
            elif v < 0 and a >= 0:
                return 'Q2 (V-, A+)'
            elif v < 0 and a < 0:
                return 'Q3 (V-, A-)'
            else:
                return 'Q4 (V+, A-)'
                
        df['actual_quadrant'] = df.apply(get_actual_quadrant, axis=1)
        
        # Centroides Ativos: utiliza os informados ou calcula empiricamente do dataset
        if custom_centroids is not None and len(custom_centroids) > 0:
            active_centroids = custom_centroids.copy()
        else:
            active_centroids = {}
            records = []
            for emo in emotion_cols:
                sub = df[df['emotion'] == emo]
                if len(sub) > 0:
                    v_m = float(sub['valence'].mean())
                    v_s = float(sub['valence'].std()) if len(sub) > 1 else 0.20
                    a_m = float(sub['arousal'].mean())
                    a_s = float(sub['arousal'].std()) if len(sub) > 1 else 0.25
                    d_m = float(sub['dominance'].mean()) if 'dominance' in sub else 0.0
                    d_s = float(sub['dominance'].std()) if len(sub) > 1 and 'dominance' in sub else 0.30
                else:
                    th = DEFAULT_VA_CENTROIDS.get(emo, {'valence': 0.0, 'arousal': 0.0, 'dominance': 0.0, 'valence_std': 0.2, 'arousal_std': 0.25, 'dominance_std': 0.3})
                    v_m, v_s = th['valence'], th.get('valence_std', 0.2)
                    a_m, a_s = th['arousal'], th.get('arousal_std', 0.25)
                    d_m, d_s = th.get('dominance', 0.0), th.get('dominance_std', 0.3)
                    
                quadrant = 'Centro (Neutro)' if np.sqrt(v_m**2 + a_m**2) < 0.25 else ('Q1 (V+, A+)' if v_m >= 0 and a_m >= 0 else ('Q2 (V-, A+)' if v_m < 0 and a_m >= 0 else ('Q3 (V-, A-)' if v_m < 0 and a_m < 0 else 'Q4 (V+, A-)')))
                active_centroids[emo] = {
                    'valence': v_m,
                    'valence_std': max(v_s, 1e-4),
                    'arousal': a_m,
                    'arousal_std': max(a_s, 1e-4),
                    'dominance': d_m,
                    'dominance_std': max(d_s, 1e-4),
                    'quadrant': quadrant
                }
                records.append({
                    'Classe': emo,
                    'Valence (Média)': round(v_m, 3),
                    'Valence (Std)': round(v_s, 3),
                    'Arousal (Média)': round(a_m, 3),
                    'Arousal (Std)': round(a_s, 3),
                    'Dominance (Média)': round(d_m, 3),
                    'Dominance (Std)': round(d_s, 3),
                    'Quadrante': quadrant
                })
            df_centroids_display = pd.DataFrame(records)
            centroids_source = "Médias Empíricas do Dataset Carregado"

        # Garantir neutral se ausente
        if 'neutral' not in active_centroids:
            active_centroids['neutral'] = {
                'valence': 0.0, 'valence_std': 0.15,
                'arousal': 0.0, 'arousal_std': 0.15,
                'dominance': 0.0, 'dominance_std': 0.15,
                'quadrant': 'Centro (Neutro)'
            }
                
        # Distância aos Centroides (Anotada vs Top-1)
        def compute_centroid_distances(row):
            v, a = row['valence'], row['arousal']
            d = row['dominance'] if 'dominance' in row else 0.0
            gt = row['emotion']
            top1 = row['top_1_dist']
            
            c_gt = active_centroids.get(gt, {'valence': v, 'arousal': a, 'dominance': d, 'valence_std': 0.2, 'arousal_std': 0.2, 'dominance_std': 0.2})
            c_top1 = active_centroids.get(top1, {'valence': v, 'arousal': a, 'dominance': d, 'valence_std': 0.2, 'arousal_std': 0.2, 'dominance_std': 0.2})
            
            d_gt = compute_distance(v, a, d, c_gt, metric=dist_metric)
            d_top1 = compute_distance(v, a, d, c_top1, metric=dist_metric)
            
            return pd.Series([d_gt, d_top1], index=['dist_va_annotated', 'dist_va_top1'])
            
        dist_res = df.apply(compute_centroid_distances, axis=1)
        df['dist_va_annotated'] = dist_res['dist_va_annotated']
        df['dist_va_top1'] = dist_res['dist_va_top1']
        
        # Qual centroide está mais próximo?
        threshold = 0.05 if "normalized" not in dist_metric else 0.25
        def determine_closer(row):
            if not row['is_discrepant']:
                return 'Concordante'
            diff = row['dist_va_annotated'] - row['dist_va_top1']
            if diff > threshold:
                return 'Mais Próximo da Predição (VA corrobora Top-1)'
            elif diff < -threshold:
                return 'Mais Próximo do Ground Truth (VA corrobora Anotado)'
            else:
                return 'Equidistante'
                
        df['va_closer_to'] = df.apply(determine_closer, axis=1)
        
        # Inconsistência Severa de Polaridade de Valência
        def check_polarity_inconsistency(row):
            gt = row['emotion']
            v = row['valence']
            r = row['va_magnitude']
            
            # Emoções positivas com valência negativa severa
            if gt in ['happy'] and v < -0.15:
                return 'Inversão Crítica (Feliz com Valência Negativa)'
            # Emoções negativas com valência positiva severa
            elif gt in ['sad', 'angry', 'fearful', 'disgusted'] and v > 0.15:
                return f'Inversão Crítica ({gt.capitalize()} com Valência Positiva)'
            # Neutro com magnitude alta
            elif gt in ['neutral'] and r > 0.45:
                return 'Neutro Hiperativo (Alta Intensidade VA)'
            return 'Compatível'
            
        df['va_inconsistency'] = df.apply(check_polarity_inconsistency, axis=1)
        df['has_va_inconsistency'] = df['va_inconsistency'] != 'Compatível'
    else:
        active_centroids = {}
        df['has_va_inconsistency'] = False
        
    summary_stats = {
        'total_samples': len(df),
        'emotion_cols': emotion_cols,
        'has_va': has_va,
        'empirical_centroids': active_centroids,
        'active_centroids': active_centroids,
        'centroids_source': centroids_source,
        'df_centroids_display': df_centroids_display,
        'dist_metric': dist_metric,
        'dist_metric_name': dist_metric_name,
        'overall_match_rate': float((~df['is_discrepant']).mean()),
        'overall_mismatch_rate': float(df['is_discrepant'].mean()),
        'mean_confidence': float(df['top_1_prob'].mean()),
        'mean_entropy': float(df['entropy'].mean())
    }
    
    return df, summary_stats


# ==============================================================================
# Interface Streamlit - Barra Lateral
# ==============================================================================

with st.sidebar:
    st.header("⚙️ Configurações & Dados")
    
    # 1. Modo de Seleção do Arquivo
    input_mode = st.radio(
        "Fonte do Arquivo CSV:",
        options=["Selecionar do Repositório", "Fazer Upload de CSV", "Digitar Caminho Local"],
        index=0
    )
    
    file_path = None
    uploaded_file = None
    
    if input_mode == "Fazer Upload de CSV":
        uploaded_file = st.file_uploader(
            "Carregar arquivo CSV de Distribuição:",
            type=["csv"],
            help="Arquivo CSV contendo as colunas de probabilidades, VAD, emotion e path."
        )
    elif input_mode == "Selecionar do Repositório":
        candidates = scan_candidate_csv_files()
        if candidates:
            # Tentar selecionar por padrão o LIKELIHOOD_OLD ou val_set
            default_idx = 0
            for idx, k in enumerate(candidates.keys()):
                if "val_set_emotion_distribution.csv" in k or "LIKELIHOOD_OLD" in k:
                    default_idx = idx
                    break
            selected_key = st.selectbox(
                "CSVs detectados no projeto:",
                options=list(candidates.keys()),
                index=default_idx
            )
            file_path = candidates[selected_key]
        else:
            st.warning("Nenhum CSV compatível detectado automaticamente. Digite o caminho abaixo.")
            file_path = st.text_input("Caminho do arquivo CSV:", value="val_set_emotion_distribution.csv")
    else:
        file_path = st.text_input(
            "Caminho absoluto ou relativo do CSV:",
            value="train_set_emotion_distribution_LIKELIHOOD_OLD.csv"
        )
        
    st.divider()
    
    # 2. Fonte de Centróides / Parâmetros VAD
    st.subheader("📍 2. Centróides & Parâmetros VAD")
    centroid_mode = st.radio(
        "Fonte dos Centróides das Emoções:",
        options=[
            "Fazer Upload de CSV de Centróides",
            "Selecionar do Repositório",
            "Digitar Caminho do Arquivo",
            "Calcular Empiricamente do Dataset"
        ],
        index=0,
        help="Permite carregar parâmetros de centróides e desvios-padrão (std) de um arquivo CSV externo, selecionar um CSV existente ou computar diretamente das amostras."
    )
    
    uploaded_centroid_file = None
    selected_centroid_path = None
    
    if centroid_mode == "Fazer Upload de CSV de Centróides":
        uploaded_centroid_file = st.file_uploader(
            "Upload do CSV de Centróides / VAD:",
            type=["csv"],
            key="centroid_uploader",
            help="Colunas esperadas: class, valence mean, valence std, arousal mean, arousal std, dominance mean, dominance std"
        )
    elif centroid_mode == "Selecionar do Repositório":
        centroid_candidates = scan_centroid_csv_files()
        if centroid_candidates:
            default_c_idx = 0
            for idx, k in enumerate(centroid_candidates.keys()):
                if "universal_distros.CSV" in k:
                    default_c_idx = idx
                    break
            selected_c_key = st.selectbox(
                "CSVs de centróides detectados:",
                options=list(centroid_candidates.keys()),
                index=default_c_idx
            )
            selected_centroid_path = centroid_candidates[selected_c_key]
        else:
            selected_centroid_path = "data/annotations/universal_distros.CSV"
            st.info(f"Usando: `{selected_centroid_path}`")
    elif centroid_mode == "Digitar Caminho do Arquivo":
        selected_centroid_path = st.text_input(
            "Caminho do CSV de centróides:",
            value="data/annotations/universal_distros.CSV"
        )
        
    # Métrica de Distância Afetiva
    dist_metric_label = st.selectbox(
        "Métrica de Distância aos Centróides:",
        options=[
            "Euclidiana 2D (Valence, Arousal)",
            "Normalizada por Std 2D (Z-score ponderado)",
            "Euclidiana 3D (Valence, Arousal, Dominance)",
            "Normalizada por Std 3D (Z-score VAD)"
        ],
        index=0,
        help="A métrica normalizada utiliza os desvios-padrão (valence std, arousal std) fornecidos no CSV para ponderar a distância de cada ponto."
    )
    metric_code_map = {
        "Euclidiana 2D (Valence, Arousal)": "euclidean_va",
        "Normalizada por Std 2D (Z-score ponderado)": "normalized_va",
        "Euclidiana 3D (Valence, Arousal, Dominance)": "euclidean_vad",
        "Normalizada por Std 3D (Z-score VAD)": "normalized_vad"
    }
    dist_metric_code = metric_code_map.get(dist_metric_label, "euclidean_va")

    # Parsing dos centróides
    parsed_centroids = None
    df_centroids_display = None
    centroids_source_name = "Padrão"
    
    if centroid_mode == "Fazer Upload de CSV de Centróides":
        if uploaded_centroid_file is not None:
            parsed_centroids, df_centroids_display, centroids_source_name = parse_centroids_csv(uploaded_centroid_file)
        else:
            if os.path.exists("data/annotations/universal_distros.CSV"):
                parsed_centroids, df_centroids_display, _ = parse_centroids_csv("data/annotations/universal_distros.CSV")
                centroids_source_name = "universal_distros.CSV (Padrão Repositório)"
            else:
                parsed_centroids, df_centroids_display, centroids_source_name = parse_centroids_csv(None)
    elif centroid_mode == "Selecionar do Repositório":
        parsed_centroids, df_centroids_display, centroids_source_name = parse_centroids_csv(selected_centroid_path)
    elif centroid_mode == "Digitar Caminho do Arquivo":
        parsed_centroids, df_centroids_display, centroids_source_name = parse_centroids_csv(selected_centroid_path)
    elif centroid_mode == "Calcular Empiricamente do Dataset":
        parsed_centroids = None
        centroids_source_name = "Médias Empíricas do Dataset"

    if df_centroids_display is not None and not df_centroids_display.empty:
        with st.expander("👁️ Ver Centróides e Desvios Ativos", expanded=False):
            st.dataframe(df_centroids_display, use_container_width=True, hide_index=True)
            st.caption(f"Fonte: **{centroids_source_name}** ({len(parsed_centroids) if parsed_centroids else 0} classes)")
        
    st.divider()
    
    # 3. Configuração de Amostragem (para datasets gigantes)
    st.subheader("⚡ 3. Performance & Amostragem")
    enable_sampling = st.checkbox("Amostrar dados para carregamento ultra-rápido", value=False)
    sample_size = None
    if enable_sampling:
        sample_size = st.select_slider(
            "Número máximo de amostras:",
            options=[2000, 5000, 10000, 25000, 50000],
            value=10000
        )
        
    st.divider()
    
    # 4. Localização das Imagens das Faces (Local ou URL)
    st.subheader("🖼️ 4. Visualização das Faces")
    faces_image_input = st.text_input(
        "Pasta Local ou URL Base das Imagens (Opcional):",
        value="",
        placeholder="ex: amostras_selecionadas ou http://servidor/faces/",
        help="Informe o diretório local ou uma URL HTTP/HTTPS. Quando for uma URL, o sistema buscará a imagem pelo nome do arquivo."
    )
    is_img_url = is_url(faces_image_input)
    
    st.divider()
    st.markdown("💡 **Dica**: Use as abas no topo da página para navegar entre as análises macro, discrepâncias de VA e detecção de pontos de atenção.")


# ==============================================================================
# Carregamento do Arquivo
# ==============================================================================

df_raw = None
source_name = ""

if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)
        source_name = uploaded_file.name
    except Exception as e:
        st.error(f"Erro ao ler arquivo enviado: {e}")
elif file_path:
    if os.path.exists(file_path):
        try:
            df_raw = pd.read_csv(file_path)
            source_name = os.path.basename(file_path)
        except Exception as e:
            st.error(f"Erro ao ler arquivo '{file_path}': {e}")
    else:
        st.warning(f"Arquivo '{file_path}' não encontrado no disco.")

if df_raw is None or df_raw.empty:
    st.info("👋 Por favor, selecione ou faça o upload de um arquivo CSV de distribuições na barra lateral para iniciar a análise.")
    st.stop()


# Processar dados
with st.spinner("Processando e calculando métricas multidimensionais..."):
    df, stats = process_distribution_dataset(
        df_raw,
        sample_size=sample_size,
        custom_centroids=parsed_centroids,
        centroids_source=centroids_source_name,
        df_centroids_display=df_centroids_display,
        dist_metric=dist_metric_code,
        dist_metric_name=dist_metric_label
    )

emotion_cols = stats['emotion_cols']
has_va = stats['has_va']


# ==============================================================================
# Cabeçalho Principal
# ==============================================================================

st.title("📊 Inspeção de Distribuições de Emoções & Discrepâncias VA")
st.markdown(
    f"Visualização e diagnóstico de consistência emocional para o arquivo: **`{source_name}`** "
    f"({len(df):,} amostras avaliadas | {len(emotion_cols)} classes de emoção)"
)

# Cards de Resumo Executivo (KPIs)
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.metric("Total de Amostras", f"{len(df):,}")
with kpi2:
    st.metric(
        "Concordância Top-1",
        f"{stats['overall_match_rate'] * 100:.2f}%",
        help="Porcentagem de amostras onde a emoção anotada é idêntica à classe mais provável da distribuição."
    )
with kpi3:
    st.metric(
        "Discrepâncias (Mismatch)",
        f"{stats['overall_mismatch_rate'] * 100:.2f}%",
        delta=f"{df['is_discrepant'].sum():,} casos",
        delta_color="inverse",
        help="Casos onde o modelo e o rótulo humano discordam."
    )
with kpi4:
    if has_va:
        inv_pct = float(df['has_va_inconsistency'].mean() * 100)
        inv_count = int(df['has_va_inconsistency'].sum())
        st.metric(
            "Inversões de Polaridade VA",
            f"{inv_pct:.2f}%",
            delta=f"{inv_count:,} alertas",
            delta_color="inverse",
            help="Amostras onde o Valence ou Arousal contradizem diretamente a definição da emoção anotada."
        )
    else:
        st.metric("Confiança Média Top-1", f"{stats['mean_confidence'] * 100:.1f}%")
with kpi5:
    st.metric(
        "Entropia Média",
        f"{stats['mean_entropy']:.3f} bits",
        help="Entropia de Shannon média da distribuição de probabilidades (maior valor indica maior ambiguidade emocional)."
    )

st.divider()


# ==============================================================================
# Abas de Navegação Principal
# ==============================================================================

tab_distros, tab_va, tab_confusion, tab_attention, tab_inspector = st.tabs([
    "📈 1. Distribuições Prevalentes (Top-1 vs. Anotado)",
    "🧭 2. Discrepância entre VA e Emoção Anotada",
    "🔀 3. Matriz de Confusão & Mismatches",
    "⚠️ 4. Detecção de Pontos de Atenção & Incerteza",
    "🔬 5. Inspetor de Casos & Visualizador de Imagens"
])


# ==============================================================================
# ABA 1: Distribuições Prevalentes (Top-1 vs. Anotado)
# ==============================================================================

with tab_distros:
    st.subheader("1. Distribuição das Emoções Prevalentes no Dataset")
    st.markdown(
        "Comparação entre a **distribuição mais provável calculada (Top-1 da Distribuição)** "
        "e a **emoção anotada pelo humano (Ground Truth)**."
    )
    
    # Contagens e percentuais
    counts_gt = df['emotion'].value_counts()
    counts_top1 = df['top_1_dist'].value_counts()
    
    all_classes = sorted(list(set(counts_gt.index).union(set(counts_top1.index))))
    
    cmp_records = []
    for emo in all_classes:
        c_gt = int(counts_gt.get(emo, 0))
        p_gt = (c_gt / len(df)) * 100
        c_top1 = int(counts_top1.get(emo, 0))
        p_top1 = (c_top1 / len(df)) * 100
        diff_pct = p_top1 - p_gt
        diff_abs = c_top1 - c_gt
        
        cmp_records.append({
            'Emoção': emo,
            'Qtd Anotada': c_gt,
            '% Anotada': round(p_gt, 2),
            'Qtd Top-1 Distribuição': c_top1,
            '% Top-1 Distribuição': round(p_top1, 2),
            'Diferença (pp)': round(diff_pct, 2),
            'Variação Absoluta': diff_abs
        })
        
    df_cmp = pd.DataFrame(cmp_records)
    
    col_bar1, col_bar2 = st.columns([3, 2])
    
    with col_bar1:
        # Gráfico de barras agrupado comparativo
        df_melted = df_cmp.melt(
            id_vars=['Emoção'],
            value_vars=['% Anotada', '% Top-1 Distribuição'],
            var_name='Tipo de Avaliação',
            value_name='Percentual (%)'
        )
        
        fig_bar_cmp = px.bar(
            df_melted,
            x='Emoção',
            y='Percentual (%)',
            color='Tipo de Avaliação',
            barmode='group',
            title="<b>Comparativo Percentual por Classe: Emoção Anotada vs. Top-1 Distribuição</b>",
            color_discrete_map={
                '% Anotada': '#4f46e5',              # Índigo profundo
                '% Top-1 Distribuição': '#10b981'   # Verde esmeralda
            },
            text_auto='.1f'
        )
        fig_bar_cmp.update_layout(
            yaxis_title="Prevalência no Dataset (%)",
            xaxis_title="Classe de Emoção",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_bar_cmp, use_container_width=True)
        
    with col_bar2:
        st.markdown("##### 📋 Resumo Numérico das Prevalências")
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)
        
    st.divider()
    
    # Gráficos de Pizza/Rosca Lado a Lado
    col_pie1, col_pie2 = st.columns(2)
    
    with col_pie1:
        st.markdown("#### 👤 Distribuição das Emoções Anotadas (Ground Truth)")
        fig_pie_gt = px.pie(
            df_cmp,
            names='Emoção',
            values='Qtd Anotada',
            color='Emoção',
            color_discrete_map=EMOTION_COLORS,
            hole=0.45
        )
        fig_pie_gt.update_traces(textinfo='percent+label', pull=[0.05 if x == 'happy' else 0 for x in df_cmp['Emoção']])
        fig_pie_gt.update_layout(showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_pie_gt, use_container_width=True)
        
    with col_pie2:
        st.markdown("#### 🤖 Distribuição das Emoções Top-1 da Distribuição")
        fig_pie_top1 = px.pie(
            df_cmp,
            names='Emoção',
            values='Qtd Top-1 Distribuição',
            color='Emoção',
            color_discrete_map=EMOTION_COLORS,
            hole=0.45
        )
        fig_pie_top1.update_traces(textinfo='percent+label', pull=[0.05 if x == 'happy' else 0 for x in df_cmp['Emoção']])
        fig_pie_top1.update_layout(showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_pie_top1, use_container_width=True)


# ==============================================================================
# ABA 2: Discrepância entre VA e a Emoção Anotada
# ==============================================================================

with tab_va:
    st.subheader("2. Discrepância entre Valence/Arousal (VA) e a Emoção Anotada")
    st.markdown(
        "Avaliação da coerência entre as coordenadas contínuas de **Valência e Arousal** e a categoria discreta anotada. "
        "Permite detectar amostras onde o rótulo humano contradiz as propriedades afetivas fundamentais."
    )
    
    if not has_va:
        st.warning("⚠️ O arquivo carregado não contém as colunas 'valence' e 'arousal'. Esta seção requer valores VA.")
    else:
        # Tabela e Metadados dos Centróides Ativos
        with st.expander(f"📋 Tabela de Centróides & Parâmetros VAD Ativos (Fonte: {stats['centroids_source']})", expanded=False):
            st.dataframe(stats['df_centroids_display'], use_container_width=True, hide_index=True)
            st.caption(f"Distância afetiva calculada com: **{stats['dist_metric_name']}**")
            
        # Filtros de visualização VA
        col_vaf1, col_vaf2, col_vaf3, col_vaf4 = st.columns([1.1, 1.1, 1, 0.9])
        with col_vaf1:
            va_color_by = st.selectbox(
                "Colorir dispersão VA por:",
                options=["Emoção Anotada (Ground Truth)", "Emoção Top-1 Distribuição", "Status de Discrepância", "Inversão de Polaridade"],
                index=0
            )
        with col_vaf2:
            va_filter_status = st.selectbox(
                "Filtrar amostras:",
                options=["Todas as Amostras", "Apenas Discrepantes (Mismatch)", "Apenas Concordantes (Match)", "Apenas com Inversão de Polaridade"],
                index=0
            )
        with col_vaf3:
            va_subsample = st.slider(
                "Máximo de pontos:",
                min_value=1000, max_value=min(20000, len(df)),
                value=min(5000, len(df)), step=1000,
                help="Limitar o número de pontos renderizados garante máxima fluidez e interatividade no navegador."
            )
        with col_vaf4:
            show_std_ellipses = st.checkbox(
                "Elipses 1σ dos Centróides",
                value=True,
                help="Desenha o raio de 1 desvio-padrão (std de Valence e Arousal) especificado no arquivo de centróides."
            )
            
        # Filtrar DataFrame para plotagem
        df_va_plot = df.copy()
        if va_filter_status == "Apenas Discrepantes (Mismatch)":
            df_va_plot = df_va_plot[df_va_plot['is_discrepant'] == True]
        elif va_filter_status == "Apenas Concordantes (Match)":
            df_va_plot = df_va_plot[df_va_plot['is_discrepant'] == False]
        elif va_filter_status == "Apenas com Inversão de Polaridade":
            df_va_plot = df_va_plot[df_va_plot['has_va_inconsistency'] == True]
            
        if len(df_va_plot) > va_subsample:
            df_va_plot = df_va_plot.sample(n=va_subsample, random_state=42)
            
        # Mapeamento de cor
        color_col = 'emotion'
        color_discrete = EMOTION_COLORS
        if va_color_by == "Emoção Top-1 Distribuição":
            color_col = 'top_1_dist'
        elif va_color_by == "Status de Discrepância":
            color_col = 'status'
            color_discrete = {'Concordante (Match)': '#10b981', 'Discrepante (Mismatch)': '#ef4444'}
        elif va_color_by == "Inversão de Polaridade":
            color_col = 'va_inconsistency'
            color_discrete = None
            
        # Scatter Plot 2D de Valence x Arousal
        fig_scatter_va = px.scatter(
            df_va_plot,
            x='valence',
            y='arousal',
            color=color_col,
            color_discrete_map=color_discrete,
            hover_data=['emotion', 'top_1_dist', 'top_1_prob', 'annotated_prob', 'discrepancy_margin'],
            title=f"<b>Espaço Afetivo Circunplexo (Valence x Arousal) - Colorido por: {va_color_by}</b>",
            opacity=0.65
        )
        
        # Adicionar linhas divisórias de quadrantes
        fig_scatter_va.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.6)
        fig_scatter_va.add_vline(x=0.0, line_dash="dash", line_color="gray", opacity=0.6)
        
        centroids = stats['active_centroids']
        
        # Desenhar Elipses de Dispersão 1-sigma baseadas no CSV
        if show_std_ellipses:
            theta = np.linspace(0, 2 * np.pi, 60)
            for emo, c_vals in centroids.items():
                v_std = c_vals.get('valence_std', 0.20)
                a_std = c_vals.get('arousal_std', 0.25)
                x_el = c_vals['valence'] + v_std * np.cos(theta)
                y_el = c_vals['arousal'] + a_std * np.sin(theta)
                fig_scatter_va.add_trace(go.Scatter(
                    x=x_el,
                    y=y_el,
                    mode='lines',
                    line=dict(color=EMOTION_COLORS.get(emo, '#666666'), width=1.5, dash='dot'),
                    name=f"1σ {emo.capitalize()}",
                    hoverinfo='text',
                    text=[f"1σ {emo.capitalize()}: V={c_vals['valence']:.2f}±{v_std:.2f}, A={c_vals['arousal']:.2f}±{a_std:.2f}"] * len(theta),
                    showlegend=False
                ))
        
        # Adicionar Centroides das Classes
        for emo, c_vals in centroids.items():
            v_std = c_vals.get('valence_std', 0.20)
            a_std = c_vals.get('arousal_std', 0.25)
            d_val = c_vals.get('dominance', 0.0)
            d_std = c_vals.get('dominance_std', 0.25)
            fig_scatter_va.add_trace(go.Scatter(
                x=[c_vals['valence']],
                y=[c_vals['arousal']],
                mode='markers+text',
                marker=dict(symbol='star', size=15, color=EMOTION_COLORS.get(emo, '#000000'), line=dict(width=1.5, color='black')),
                text=[f"★ {emo.capitalize()}"],
                textposition="top center",
                name=f"★ Centróide: {emo}",
                hoverinfo='text',
                hovertext=f"<b>Centróide: {emo.capitalize()}</b><br>Valence: {c_vals['valence']:.3f} ± {v_std:.3f}<br>Arousal: {c_vals['arousal']:.3f} ± {a_std:.3f}<br>Dominance: {d_val:.3f} ± {d_std:.3f}"
            ))
            
        fig_scatter_va.update_layout(
            xaxis=dict(title="Valence (Desprazer [-1] → Prazer [+1])", range=[-1.05, 1.05]),
            yaxis=dict(title="Arousal (Calmaria [-1] → Excitação [+1])", range=[-1.05, 1.05]),
            height=620,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_scatter_va, use_container_width=True)
        
        st.divider()
        
        # Análise de Violações de Polaridade e Boxplots
        col_box1, col_box2 = st.columns(2)
        
        with col_box1:
            st.markdown("#### 📦 Distribuição de Valência por Emoção Anotada")
            fig_box_v = px.box(
                df,
                x='emotion',
                y='valence',
                color='emotion',
                color_discrete_map=EMOTION_COLORS,
                points="outliers",
                title="Valência por Classe (Identificação de Outliers Inconsistentes)"
            )
            fig_box_v.add_hline(y=0.0, line_dash="dash", line_color="red", annotation_text="Limiar V=0")
            fig_box_v.update_layout(showlegend=False, xaxis_title="Emoção Anotada", yaxis_title="Valence")
            st.plotly_chart(fig_box_v, use_container_width=True)
            
        with col_box2:
            st.markdown("#### 📦 Distribuição de Arousal por Emoção Anotada")
            fig_box_a = px.box(
                df,
                x='emotion',
                y='arousal',
                color='emotion',
                color_discrete_map=EMOTION_COLORS,
                points="outliers",
                title="Arousal por Classe (Identificação de Outliers de Ativação)"
            )
            fig_box_a.add_hline(y=0.0, line_dash="dash", line_color="gray")
            fig_box_a.update_layout(showlegend=False, xaxis_title="Emoção Anotada", yaxis_title="Arousal")
            st.plotly_chart(fig_box_a, use_container_width=True)
            
        st.divider()
        
        # Prova Matemática via Distância aos Centroides nos Casos Discrepantes
        st.markdown("#### 🎯 Prova de Ruído de Anotação via Distância aos Centroides")
        st.markdown(
            f"Quando a predição da distribuição discorda da anotação humana, calculamos a distância afetiva "
            f"(métrica ativa: **{stats['dist_metric_name']}**) ao centróide da classe anotada e ao centróide da classe predita, "
            f"utilizando os parâmetros de **{stats['centroids_source']}**.\n\n"
            f"Se o ponto estiver matematicamente mais próximo da predição, as coordenadas afetivas corroboram a hipótese do modelo "
            f"contra o rótulo discreto do anotador humano."
        )
        
        df_mismatch = df[df['is_discrepant'] == True]
        if not df_mismatch.empty:
            closer_counts = df_mismatch['va_closer_to'].value_counts().reset_index()
            closer_counts.columns = ['Status do Ponto VA', 'Quantidade']
            closer_counts['Percentual (%)'] = (closer_counts['Quantidade'] / len(df_mismatch)) * 100
            
            c_vad1, c_vad2 = st.columns([1, 1])
            with c_vad1:
                st.dataframe(closer_counts, use_container_width=True, hide_index=True)
                
                # Cálculo de "Acurácia Justificada por VA"
                closer_pred_count = (df_mismatch['va_closer_to'] == 'Mais Próximo da Predição (VA corrobora Top-1)').sum()
                justified_acc = ((~df['is_discrepant']).sum() + closer_pred_count) / len(df) * 100
                st.metric(
                    "Acurácia Justificada pelo Espaço VA",
                    f"{justified_acc:.2f}%",
                    help="Acurácia estrita (Match Top-1) + Casos discrepantes onde o VA corrobora matematicamente a predição da distribuição contra o rótulo humano."
                )
                
            with c_vad2:
                fig_closer_pie = px.pie(
                    closer_counts,
                    names='Status do Ponto VA',
                    values='Quantidade',
                    hole=0.45,
                    color='Status do Ponto VA',
                    color_discrete_map={
                        'Mais Próximo da Predição (VA corrobora Top-1)': '#10b981',
                        'Mais Próximo do Ground Truth (VA corrobora Anotado)': '#3b82f6',
                        'Equidistante': '#9ca3af'
                    }
                )
                fig_closer_pie.update_traces(textinfo='percent+label')
                fig_closer_pie.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_closer_pie, use_container_width=True)


# ==============================================================================
# ABA 3: Matriz de Confusão & Mismatches
# ==============================================================================

with tab_confusion:
    st.subheader("3. Matriz de Confusão & Fluxo de Discrepâncias")
    st.markdown(
        "Mapeamento cruzado entre a **Emoção Anotada (Linhas)** e a **Emoção Top-1 Prevista pelas Distribuições (Colunas)**."
    )
    
    col_cm1, col_cm2 = st.columns([3, 1])
    with col_cm2:
        cm_norm = st.radio(
            "Normalização da Matriz:",
            options=["Por Linha (Ground Truth %)", "Contagens Absolutas (N)", "Por Coluna (Predição %)"],
            index=0
        )
        
    # Calcular matriz de confusão
    norm_param = None
    if cm_norm == "Por Linha (Ground Truth %)":
        norm_param = 'index'
    elif cm_norm == "Por Coluna (Predição %)":
        norm_param = 'columns'
        
    cm = pd.crosstab(
        df['emotion'],
        df['top_1_dist'],
        rownames=['Anotada (Humano)'],
        colnames=['Top-1 Distribuição'],
        normalize=norm_param
    )
    
    # Reordenar para manter formato quadrado uniforme
    common_idx = [e for e in CANONICAL_EMOTIONS if e in cm.index or e in cm.columns]
    cm = cm.reindex(index=common_idx, columns=common_idx, fill_value=0.0)
    
    if norm_param is not None:
        cm_display = cm * 100
        z_text = [[f"{val:.1f}%" for val in row] for row in cm_display.values]
    else:
        cm_display = cm
        z_text = [[f"{int(val):,}" for val in row] for row in cm_display.values]
        
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=cm_display.values,
        x=[c.capitalize() for c in cm_display.columns],
        y=[c.capitalize() for c in cm_display.index],
        text=z_text,
        texttemplate="%{text}",
        colorscale='Viridis',
        colorbar=dict(title="% " if norm_param else "Qtd")
    ))
    
    fig_heatmap.update_layout(
        title=f"<b>Matriz de Confusão ({cm_norm})</b>",
        xaxis_title="<b>Emoção Prevista (Top-1 da Distribuição)</b>",
        yaxis_title="<b>Emoção Anotada (Ground Truth)</b>",
        height=580,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    with col_cm1:
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
    st.divider()
    
    # Distribuição do Rank da Classe Anotada
    st.markdown("#### 🏆 Histograma de Posição de Rank da Emoção Anotada")
    st.markdown(
        "Indica em qual posição ordinal a classe anotada pelo humano ficou na distribuição gerada. "
        "Se estiver frequentemente em 2º lugar, indica sutil ambiguidade de fronteira. "
        "Se estiver em 7º ou 8º lugar, trata-se de uma contradição extrema entre a distribuição e a anotação."
    )
    
    rank_counts = df['annotated_rank'].value_counts().sort_index().reset_index()
    rank_counts.columns = ['Rank da Emoção Anotada', 'Contagem']
    rank_counts['Percentual (%)'] = (rank_counts['Contagem'] / len(df)) * 100
    
    fig_rank = px.bar(
        rank_counts,
        x='Rank da Emoção Anotada',
        y='Percentual (%)',
        text_auto='.1f',
        color='Rank da Emoção Anotada',
        color_continuous_scale='Turbo',
        title="<b>Posição de Rank da Classe Anotada na Distribuição (1 = Match Perfeito)</b>"
    )
    fig_rank.update_layout(
        xaxis=dict(tickmode='linear', tick0=1, dtick=1),
        yaxis_title="Percentual de Ocorrência (%)",
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig_rank, use_container_width=True)


# ==============================================================================
# ABA 4: Detecção de Pontos de Atenção & Incerteza
# ==============================================================================

with tab_attention:
    st.subheader("4. Detecção de Pontos de Atenção, Incerteza & Ruído de Label")
    st.markdown(
        "Visualizações especializadas para diagnosticar anotações inconsistentes e delimitar amostras limpas vs. ambíguas."
    )
    
    col_att1, col_att2 = st.columns(2)
    
    with col_att1:
        # 1. Margem de Discrepância: P(Top-1) - P(Anotada)
        st.markdown("#### ⚡ Distribuição da Margem de Discrepância")
        st.markdown(
            "Margem $= P(\\text{Top-1}) - P(\\text{Anotada})$. Amostras com margem muito alta ($> 0.7$) representam "
            "casos onde o modelo rejeita frontalmente a anotação com altíssima certeza."
        )
        
        fig_margin = px.histogram(
            df[df['is_discrepant'] == True],
            x='discrepancy_margin',
            nbins=30,
            color_discrete_sequence=['#ef4444'],
            title="<b>Severidade da Discordância nos Casos Discrepantes</b>"
        )
        fig_margin.update_layout(
            xaxis_title="Margem de Discrepância: P(Top-1) - P(Anotada)",
            yaxis_title="Quantidade de Amostras",
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_margin, use_container_width=True)
        
    with col_att2:
        # 2. Entropia de Shannon (Incerteza vs Certeza)
        st.markdown("#### 🎲 Distribuição da Entropia de Shannon")
        st.markdown(
            "Mede o grau de espalhamento da distribuição. Entropia baixa ($< 0.8$ bits) indica distribuição concentrada "
            "em uma única emoção; entropia alta ($> 1.8$ bits) indica mistura de emoções / ambiguidade facial."
        )
        
        fig_ent = px.histogram(
            df,
            x='entropy',
            color='status',
            nbins=35,
            barmode='overlay',
            color_discrete_map={'Concordante (Match)': '#10b981', 'Discrepante (Mismatch)': '#ef4444'},
            title="<b>Entropia de Shannon: Concordantes vs. Discrepantes</b>",
            opacity=0.7
        )
        fig_ent.update_layout(
            xaxis_title="Entropia (bits)",
            yaxis_title="Quantidade de Amostras",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_ent, use_container_width=True)
        
    st.divider()
    
    # 3. Diagrama de Dispersão: Entropia vs Margem (Mapa de Diagnóstico de Ruído)
    st.markdown("#### 🗺️ Mapa de Diagnóstico: Entropia vs. Margem de Discrepância")
    st.markdown(
        "Permite isolar diretamente os **erros mais graves**: "
        "- **Canto Inferior Direito (Alta Margem, Baixa Entropia)**: Predições ultra-confiantes do modelo que contradizem o label. Forte indício de erro humano na anotação original. "
        "- **Canto Superior Esquerdo (Alta Entropia, Baixa Margem)**: Casos de ambiguidade genuína na expressão facial."
    )
    
    subsample_att = min(5000, len(df))
    df_att_sample = df.sample(n=subsample_att, random_state=42) if len(df) > subsample_att else df
    
    fig_diag = px.scatter(
        df_att_sample,
        x='discrepancy_margin',
        y='entropy',
        color='status',
        color_discrete_map={'Concordante (Match)': '#10b981', 'Discrepante (Mismatch)': '#ef4444'},
        hover_data=['emotion', 'top_1_dist', 'top_1_prob', 'annotated_prob'],
        opacity=0.6,
        title="<b>Diagnóstico de Ambiguidade vs. Convicção de Mismatch</b>"
    )
    fig_diag.add_vline(x=0.7, line_dash="dash", line_color="red", annotation_text="Margem Crítica > 0.7")
    fig_diag.update_layout(
        xaxis_title="Margem de Discrepância: P(Top-1) - P(Anotada)",
        yaxis_title="Entropia de Shannon (bits)",
        height=520,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig_diag, use_container_width=True)


# ==============================================================================
# ABA 5: Inspetor de Casos & Visualizador de Imagens
# ==============================================================================

with tab_inspector:
    st.subheader("5. Inspetor Interativo de Casos & Visualizador de Imagens")
    st.markdown(
        "Filtre e explore amostras específicas do dataset, visualizando a imagem correspondente, "
        "a distribuição de probabilidades das 8 classes e sua posição no espaço Valence x Arousal."
    )
    
    # Filtros para a tabela
    col_if1, col_if2, col_if3, col_if4 = st.columns(4)
    with col_if1:
        f_gt = st.selectbox("Filtrar por Emoção Anotada:", options=["Todas"] + all_classes, index=0)
    with col_if2:
        f_top1 = st.selectbox("Filtrar por Emoção Top-1:", options=["Todas"] + all_classes, index=0)
    with col_if3:
        f_type = st.selectbox(
            "Tipo de Amostra:",
            options=["Todas", "Apenas Discrepâncias (Mismatch)", "Apenas Casos Críticos (Margem > 0.7)", "Apenas Inversões de Polaridade VA"],
            index=1
        )
    with col_if4:
        f_search = st.text_input("Buscar por Nome/Caminho do Arquivo:", placeholder="ex: 157014 ou affwild")
        
    df_filtered = df.copy()
    if f_gt != "Todas":
        df_filtered = df_filtered[df_filtered['emotion'] == f_gt]
    if f_top1 != "Todas":
        df_filtered = df_filtered[df_filtered['top_1_dist'] == f_top1]
    if f_type == "Apenas Discrepâncias (Mismatch)":
        df_filtered = df_filtered[df_filtered['is_discrepant'] == True]
    elif f_type == "Apenas Casos Críticos (Margem > 0.7)":
        df_filtered = df_filtered[df_filtered['discrepancy_margin'] > 0.7]
    elif f_type == "Apenas Inversões de Polaridade VA" and has_va:
        df_filtered = df_filtered[df_filtered['has_va_inconsistency'] == True]
        
    if f_search:
        s_term = f_search.strip().lower()
        if 'path' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['path'].astype(str).str.lower().str.contains(s_term)]
            
    st.markdown(f"**Amostras encontradas:** {len(df_filtered):,} registros")
    
    # Colunas de exibição da tabela
    disp_cols = ['emotion', 'top_1_dist', 'top_1_prob', 'annotated_prob', 'discrepancy_margin', 'annotated_rank']
    if has_va:
        disp_cols += ['valence', 'arousal', 'dominance', 'va_inconsistency']
    if 'path' in df_filtered.columns:
        disp_cols.append('path')
        
    st.dataframe(df_filtered[disp_cols].head(100), use_container_width=True)
    
    # Download dos dados filtrados
    csv_filtered = df_filtered[disp_cols].to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Baixar Tabela Filtrada em CSV",
        data=csv_filtered,
        file_name="amostras_filtradas_discrepancias.csv",
        mime="text/csv"
    )
    
    st.divider()
    
    # Inspecionar amostra específica
    if not df_filtered.empty:
        st.markdown("#### 🔬 Inspeção Aprofundada da Amostra")
        
        sample_indices = df_filtered.index.tolist()[:100]
        
        def format_sample_option(idx):
            r = df.loc[idx]
            p_val = os.path.basename(str(r.get('path', ''))) if 'path' in r else f"ID: {idx}"
            return f"[{idx}] {p_val} | Anotado: {r['emotion']} → Pred: {r['top_1_dist']} (Margem: {r['discrepancy_margin']:.2f})"
            
        selected_idx = st.selectbox(
            "Selecione uma amostra para examinar detalhadamente:",
            options=sample_indices,
            format_func=format_sample_option
        )
        
        sample_row = df.loc[selected_idx]
        
        col_view1, col_view2 = st.columns([1, 2])
        
        with col_view1:
            st.markdown("##### 👤 Imagem da Face")
            img_rendered = False
            raw_path = str(sample_row.get('path', '')).strip()
            img_basename = os.path.basename(raw_path)
            
            # 1. Se for URL: constrói URL da imagem
            if is_img_url:
                base_url = normalize_url(faces_image_input).rstrip('/')
                target_url = f"{base_url}/{urllib.parse.quote(img_basename, safe='/')}"
                try:
                    st.image(target_url, caption=f"Face: {img_basename}", width=250)
                    st.caption(f"[🔗 Abrir imagem original via URL]({target_url})")
                    img_rendered = True
                except Exception as e:
                    st.warning(f"Erro ao renderizar imagem da URL: {e}")
            else:
                # 2. Se for arquivo local: busca nos caminhos candidatos
                candidate_paths = [
                    raw_path,
                    os.path.join(faces_image_input, img_basename) if faces_image_input else '',
                    os.path.join(faces_image_input, sample_row['emotion'], img_basename) if faces_image_input else '',
                    os.path.join("amostras_selecionadas", img_basename),
                    os.path.join("amostras_selecionadas", sample_row['emotion'], img_basename)
                ]
                
                for c_p in candidate_paths:
                    if c_p and os.path.isfile(c_p):
                        try:
                            img = Image.open(c_p)
                            st.image(img, caption=f"Face: {img_basename}", width=250)
                            img_rendered = True
                            break
                        except Exception:
                            pass
                            
            if not img_rendered:
                st.info(f"📷 Arquivo: `{img_basename}` (Informe a pasta ou URL na barra lateral para exibir a foto)")
                
            st.markdown(f"**Emoção Anotada:** `{sample_row['emotion'].capitalize()}`")
            st.markdown(f"**Top-1 da Distribuição:** `{sample_row['top_1_dist'].capitalize()}` ({sample_row['top_1_prob']*100:.1f}%)")
            st.markdown(f"**Probabilidade no Rótulo Anotado:** `{sample_row['annotated_prob']*100:.2f}%`")
            st.markdown(f"**Posição de Rank:** `{sample_row['annotated_rank']}`º lugar")
            if has_va:
                st.markdown(f"**Valence:** `{sample_row['valence']:.4f}` | **Arousal:** `{sample_row['arousal']:.4f}`")
                st.markdown(f"**Diagnóstico VA:** `{sample_row['va_inconsistency']}`")
                
        with col_view2:
            st.markdown("##### 📊 Distribuição Completa de Probabilidades")
            dist_vals = [sample_row[c] for c in emotion_cols]
            
            fig_sample_bar = go.Figure()
            fig_sample_bar.add_trace(go.Bar(
                x=[c.capitalize() for c in emotion_cols],
                y=dist_vals,
                marker_color=[
                    '#ef4444' if c == sample_row['top_1_dist'] and sample_row['is_discrepant']
                    else '#22c55e' if c == sample_row['top_1_dist']
                    else '#3b82f6' if c == sample_row['emotion']
                    else '#9ca3af'
                    for c in emotion_cols
                ],
                text=[f"{v*100:.1f}%" for v in dist_vals],
                textposition='auto'
            ))
            fig_sample_bar.update_layout(
                yaxis=dict(title="Probabilidade", range=[0, 1.05]),
                xaxis=dict(title="Classe"),
                height=320,
                margin=dict(l=10, r=10, t=30, b=10)
            )
            st.plotly_chart(fig_sample_bar, use_container_width=True)
            
            if has_va:
                # Mini radar ou posição VA
                st.markdown("##### 🧭 Posição no Espaço Valence x Arousal")
                fig_mini_va = go.Figure()
                fig_mini_va.add_hline(y=0.0, line_dash="dash", line_color="gray")
                fig_mini_va.add_vline(x=0.0, line_dash="dash", line_color="gray")
                
                # Plotar todos os centroides ativos
                for emo, c_vals in stats['active_centroids'].items():
                    fig_mini_va.add_trace(go.Scatter(
                        x=[c_vals['valence']],
                        y=[c_vals['arousal']],
                        mode='markers+text',
                        marker=dict(size=9, symbol='star', color=EMOTION_COLORS.get(emo, '#9ca3af')),
                        text=[emo.capitalize()],
                        textposition="top center",
                        showlegend=False
                    ))
                    
                # Destacar o ponto desta amostra
                fig_mini_va.add_trace(go.Scatter(
                    x=[sample_row['valence']],
                    y=[sample_row['arousal']],
                    mode='markers',
                    marker=dict(size=14, color='#ef4444' if sample_row['is_discrepant'] else '#22c55e', symbol='diamond'),
                    name="Amostra Atual"
                ))
                
                fig_mini_va.update_layout(
                    xaxis=dict(title="Valence", range=[-1.05, 1.05]),
                    yaxis=dict(title="Arousal", range=[-1.05, 1.05]),
                    height=280,
                    margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(fig_mini_va, use_container_width=True)
    else:
        st.info("Nenhuma amostra encontrada com os filtros selecionados.")

