import os
import json
import unicodedata
from collections import OrderedDict
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm


def _normalize_video_path_parts(video_path):
    """Divide video_path de forma segura para Linux/Windows."""
    if not video_path:
        return ()
    cleaned = str(video_path).replace("\\", "/").strip()
    return Path(cleaned).parts


def extract_experiment_name(item, fallback_name="Experimento Desconhecido"):
    """Retorna o nome do experimento a partir do item do JSON ou do video_path."""
    exp_name = item.get("experiment_name")
    if exp_name is not None and str(exp_name).strip():
        return str(exp_name).strip()

    parts = _normalize_video_path_parts(item.get("video_path", ""))
    if len(parts) >= 3:
        return parts[-3]
    return fallback_name


def is_valid_hedonic_json_data(data):
    """Verifica se o conteúdo JSON carregado segue o formato de anotações hedônicas."""
    if not isinstance(data, list) or len(data) == 0:
        return False
    return any(
        isinstance(entry, dict) and ("video_path" in entry or "experiment_name" in entry)
        for entry in data
    )


def inspect_json_file(json_path):
    """
    Lê e resume um arquivo JSON de anotações hedônicas.

    Returns:
        dict ou None: Metadados do JSON (caminho, itens, experimentos e contagens),
                      ou None caso não seja um JSON de experimento válido.
    """
    json_path = Path(json_path)
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Aviso: Não foi possível ler o JSON {json_path}: {exc}")
        return None

    if not is_valid_hedonic_json_data(data):
        return None

    valid_items = [item for item in data if isinstance(item, dict) and item.get("video_path")]
    experiments_summary = OrderedDict()
    for item in valid_items:
        exp_name = extract_experiment_name(item, fallback_name=json_path.stem)
        if exp_name not in experiments_summary:
            experiments_summary[exp_name] = {
                "videos": 0,
                "participants": set(),
                "aspects": set(),
            }
        experiments_summary[exp_name]["videos"] += 1
        participant_id = item.get("participant_id")
        if participant_id:
            experiments_summary[exp_name]["participants"].add(str(participant_id))
        aspect_name = item.get("aspect_name")
        if aspect_name:
            experiments_summary[exp_name]["aspects"].add(str(aspect_name))

    return {
        "path": json_path,
        "items": valid_items,
        "total_items": len(valid_items),
        "experiments": experiments_summary,
    }


def discover_json_files(root_dir):
    """
    Descobre arquivos .json de anotações hedônicas a partir da pasta raiz do dataset.
    Prioriza arquivos localizados diretamente na raiz e depois subdiretórios, ordenados por nome.
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        return []

    all_jsons = list(root_path.rglob("*.json"))
    all_jsons.sort(key=lambda p: (len(p.relative_to(root_path).parts), str(p.relative_to(root_path)).lower()))

    discovered = []
    for json_path in all_jsons:
        info = inspect_json_file(json_path)
        if info is not None:
            discovered.append(info)
    return discovered


def group_items_by_experiment(items, fallback_name="Experimento Desconhecido"):
    """Agrupa uma lista de itens de anotação por experiment_name preservando a ordem."""
    grouped = OrderedDict()
    for item in items:
        exp_name = extract_experiment_name(item, fallback_name=fallback_name)
        grouped.setdefault(exp_name, []).append(item)
    return grouped


def _resolve_existing_dir(candidate_path):
    """Verifica se o diretório existe, testando também normalizações Unicode NFC/NFD."""
    if os.path.isdir(candidate_path):
        return candidate_path
    for form in ("NFC", "NFD"):
        normalized = unicodedata.normalize(form, candidate_path)
        if os.path.isdir(normalized):
            return normalized
    return None


def resolve_frames_dir(root_dir, video_path):
    """Resolve o diretório onde os frames extraídos do vídeo estão armazenados."""
    parts = _normalize_video_path_parts(video_path)
    if len(parts) < 3:
        return None

    exp_folder = parts[-3]
    participant_folder = parts[-2]
    aspect_folder = Path(parts[-1]).stem

    candidates = [
        os.path.join(str(root_dir), "videos", exp_folder, "cropped_aligned", participant_folder, aspect_folder),
        os.path.join(str(root_dir), "videos", "cropped_aligned", exp_folder, participant_folder, aspect_folder),
        os.path.join(str(root_dir), "cropped_aligned", exp_folder, participant_folder, aspect_folder),
        os.path.join(str(root_dir), "videos", exp_folder, participant_folder, aspect_folder),
    ]

    for candidate in candidates:
        resolved = _resolve_existing_dir(candidate)
        if resolved is not None:
            return resolved
    return None


class VideoFramesDataset(Dataset):
    def __init__(
        self,
        root_dir,
        transform=None,
        json_paths=None,
        experiments=None,
        items=None,
        require_annotations=False,
    ):
        """
        Args:
            root_dir (str ou Path): Diretório raiz do dataset que contém a pasta 'videos/'
                                    e os arquivos JSON dos experimentos.
            transform (callable, optional): Transformações para aplicar nas imagens.
            json_paths (str, Path ou list, optional): Caminho(s) específico(s) de JSON(s) a carregar.
                                                      Se None (e items=None), busca todos os JSONs em root_dir.
            experiments (list ou set, optional): Lista de experiment_name para filtrar. Se None, carrega todos.
            items (list, optional): Lista de anotações já carregadas do(s) JSON(s).
            require_annotations (bool): Se True, ignora vídeos sem characteristics/questions.
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.json_paths = json_paths
        self.experiments_filter = set(experiments) if experiments is not None else None
        self.require_annotations = require_annotations
        self.samples = []  # Armazenará tuplas (caminho_da_imagem, (chave, valor))
        self.missing_dirs = []
        self.frames_per_experiment = OrderedDict()

        self._discover_and_load(preloaded_items=items)

    def _load_annotations(self, preloaded_items=None):
        if preloaded_items is not None:
            return list(preloaded_items)

        if self.json_paths is not None:
            if isinstance(self.json_paths, (str, Path)):
                target_jsons = [Path(self.json_paths)]
            else:
                target_jsons = [Path(p) for p in self.json_paths]
        else:
            target_jsons = sorted(self.root_dir.rglob("*.json"))

        all_annotations = []
        for json_path in target_jsons:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        all_annotations.extend(data)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Aviso: Não foi possível ler o JSON {json_path}: {exc}")
                continue
        return all_annotations

    def _discover_and_load(self, preloaded_items=None):
        all_annotations = self._load_annotations(preloaded_items=preloaded_items)
        seen_paths = set()

        for item in tqdm(all_annotations, desc="Carregando frames e anotações", unit="item"):
            if not isinstance(item, dict):
                continue

            exp_name = extract_experiment_name(item)
            if self.experiments_filter is not None and exp_name not in self.experiments_filter:
                continue

            # Extrair a tupla (chave, valor) do label
            annotations = item.get("annotations", {}) or {}
            characteristics = annotations.get("characteristics", {}) or {}
            questions = annotations.get("questions", {}) or {}

            label_tuple = None
            if characteristics:
                key = next(iter(characteristics.keys()))
                label_tuple = (key, characteristics[key])
            elif questions:
                key = next(iter(questions.keys()))
                label_tuple = (key, questions[key])
            elif not self.require_annotations:
                label_tuple = ("aspect_name", item.get("aspect_name", ""))

            if label_tuple is None:
                continue

            video_path = item.get("video_path", "")
            frames_dir = resolve_frames_dir(self.root_dir, video_path)

            if frames_dir is None:
                self.missing_dirs.append(video_path)
                continue

            frame_count = 0
            for img_name in sorted(os.listdir(frames_dir)):
                if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(frames_dir, img_name)
                    if img_path not in seen_paths:
                        seen_paths.add(img_path)
                        self.samples.append((str(img_path), label_tuple))
                        frame_count += 1

            self.frames_per_experiment[exp_name] = self.frames_per_experiment.get(exp_name, 0) + frame_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_tuple = self.samples[idx]

        # Abre a imagem e garante que está em RGB
        image = Image.open(img_path).convert("RGB")

        # Aplica as transformações (ex: Resize, ToTensor)
        if self.transform:
            image = self.transform(image)

        # Converter a chave e o valor para string garante consistência no batch
        safe_label_tuple = (str(label_tuple[0]), str(label_tuple[1]))

        return image, safe_label_tuple, img_path