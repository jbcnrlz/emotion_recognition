import argparse
import os
import re
import sys
import unicodedata
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import tqdm
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
for _p in (PROJECT_ROOT, os.path.dirname(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

from DatasetClasses.HedonicDataset import (
    VideoFramesDataset,
    discover_json_files,
    group_items_by_experiment,
    inspect_json_file,
)
from networks.EmotionResnetVA import (
    Glint360kResNetWithCrossAttention,
    ResNet50WithAttentionGMM,
    ResNet50WithAttentionLikelihood,
    ResNet50WithAttentionLikelihoodNoVA,
    ResNet50WithCrossAttention,
    ResnetWithBayesianGMMHead,
    ResnetWithBayesianHead,
)


def normalize_text(text):
    """Remove acentos e normaliza para comparação case-insensitive."""
    normalized = unicodedata.normalize("NFKD", str(text))
    return normalized.encode("ascii", "ignore").decode("ascii").strip().lower()


def slugify_name(name):
    """Converte o nome de um experimento em um identificador seguro para nome de arquivo."""
    ascii_name = normalize_text(name)
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name).strip("_")
    return slug or "experimento"


def saveToCSV(preds, files, pathCSV, emoHeaders=None):
    """Salva as predições de emoções e caminhos dos frames em CSV compatível com os dashboards."""
    if preds is None or len(preds) == 0:
        print(f"[Aviso] Nenhuma predição para salvar em {pathCSV}.")
        return False

    num_classes = preds.shape[1] if hasattr(preds, "shape") and len(preds.shape) > 1 else len(preds[0])

    if emoHeaders is None:
        emotion_headers = [f"class_{i:03d}" for i in range(num_classes)]
    else:
        emotion_headers = list(emoHeaders)

    out_dir = os.path.dirname(os.path.abspath(pathCSV))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(pathCSV, "w", encoding="utf-8") as pcsv:
        pcsv.write("%s,file\n" % (",".join(emotion_headers)))

        for idx, p in enumerate(preds):
            if hasattr(p, "__len__"):
                values = ",".join(str(fp) for fp in p)
            else:
                values = str(p)
            safe_file = str(files[idx]).replace('"', '""')
            pcsv.write(f'{values},"{safe_file}"\n')

    return True


def parse_index_selection(raw_input, max_idx, allow_empty_all=False):
    """
    Faz parse da escolha do usuário no terminal.
    Aceita: '1', '1,3', '1 3', '1-3', '0'/'all'/'todos', ou vazio (se allow_empty_all=True).
    """
    cleaned = raw_input.strip().lower()
    if cleaned in ("q", "quit", "sair", "exit"):
        raise KeyboardInterrupt("Execução cancelada pelo usuário.")

    if cleaned == "":
        if allow_empty_all:
            return list(range(1, max_idx + 1))
        return None

    if cleaned in ("0", "all", "todos", "todas", "t", "*"):
        return list(range(1, max_idx + 1))

    tokens = [tok for tok in re.split(r"[\s,;]+", cleaned) if tok]
    selected = []
    seen = set()

    for tok in tokens:
        if "-" in tok:
            bounds = tok.split("-", 1)
            if len(bounds) != 2 or not (bounds[0].isdigit() and bounds[1].isdigit()):
                return None
            start, end = int(bounds[0]), int(bounds[1])
            if start < 1 or end > max_idx or start > end:
                return None
            for idx in range(start, end + 1):
                if idx not in seen:
                    seen.add(idx)
                    selected.append(idx)
        elif tok.isdigit():
            idx = int(tok)
            if idx == 0:
                return list(range(1, max_idx + 1))
            if idx < 1 or idx > max_idx:
                return None
            if idx not in seen:
                seen.add(idx)
                selected.append(idx)
        else:
            return None

    return selected if selected else None


def select_json_files(root_dir, cli_jsons=None):
    """Descobre e seleciona qual(is) arquivo(s) JSON serão utilizados na extração."""
    root_path = Path(root_dir)
    discovered = discover_json_files(root_path)

    # Modo não-interativo via --json
    if cli_jsons:
        if any(str(j).strip().lower() in ("all", "todos", "*") for j in cli_jsons):
            if not discovered:
                raise FileNotFoundError(f"Nenhum arquivo JSON hedônico encontrado em: {root_path}")
            return discovered

        selected = []
        seen_paths = set()
        for entry in cli_jsons:
            candidate = Path(entry)
            resolved_path = None

            if candidate.is_file():
                resolved_path = candidate.resolve()
            elif (root_path / entry).is_file():
                resolved_path = (root_path / entry).resolve()
            else:
                norm_entry = normalize_text(entry)
                for info in discovered:
                    rel_str = str(info["path"].relative_to(root_path))
                    if (
                        normalize_text(info["path"].name) == norm_entry
                        or normalize_text(info["path"].stem) == norm_entry
                        or normalize_text(rel_str) == norm_entry
                    ):
                        resolved_path = info["path"].resolve()
                        break

            if resolved_path is None:
                raise FileNotFoundError(
                    f"Arquivo JSON '{entry}' não encontrado (nem como caminho direto nem em '{root_path}')."
                )

            if resolved_path not in seen_paths:
                info = inspect_json_file(resolved_path)
                if info is None:
                    raise ValueError(f"O arquivo '{resolved_path}' não possui formato de anotações hedônicas válido.")
                seen_paths.add(resolved_path)
                selected.append(info)
        return selected

    if not discovered:
        raise FileNotFoundError(f"Nenhum arquivo JSON de experimento válido foi encontrado em: {root_path}")

    print("\n" + "=" * 75)
    print(f"ARQUIVOS JSON ENCONTRADOS EM: {root_path}")
    print("=" * 75)
    for idx, info in enumerate(discovered, start=1):
        rel_path = info["path"].relative_to(root_path)
        exps = info["experiments"]
        print(f"  [{idx}] {rel_path}")
        print(f"      -> {info['total_items']} vídeo(s) | {len(exps)} experimento(s):")
        for exp_name, exp_stats in exps.items():
            print(
                f"         • {exp_name} "
                f"({exp_stats['videos']} vídeos, {len(exp_stats['participants'])} participantes)"
            )
    if len(discovered) > 1:
        print("  [0] TODOS os arquivos JSON acima")
    print("-" * 75)

    while True:
        if len(discovered) == 1:
            prompt = "Pressione Enter (ou 1) para usar este JSON, ou 'q' para sair: "
            indices = parse_index_selection(input(prompt), len(discovered), allow_empty_all=True)
        else:
            prompt = "Qual(is) JSON(s) deseja utilizar? (ex: 1, ou 1,2, ou 0 para todos, 'q' para sair): "
            indices = parse_index_selection(input(prompt), len(discovered), allow_empty_all=False)

        if indices is not None:
            return [discovered[i - 1] for i in indices]
        print("Opção inválida. Informe o(s) número(s) listado(s) acima (ex: 1 ou 1,3 ou 0).")


def select_experiments(grouped_experiments, cli_experiments=None):
    """Permite selecionar todos ou apenas alguns experimentos presentes no(s) JSON(s) escolhido(s)."""
    exp_names = list(grouped_experiments.keys())
    if len(exp_names) <= 1:
        return grouped_experiments

    # Modo não-interativo via --experiments
    if cli_experiments:
        if any(str(e).strip().lower() in ("all", "todos", "*") for e in cli_experiments):
            return grouped_experiments

        requested_norm = {normalize_text(e) for e in cli_experiments}
        filtered = OrderedDict()
        for name, items in grouped_experiments.items():
            if normalize_text(name) in requested_norm:
                filtered[name] = items

        if not filtered:
            raise ValueError(
                f"Nenhum experimento correspondeu a {cli_experiments}. Disponíveis: {exp_names}"
            )
        return filtered

    print("\n" + "=" * 75)
    print("EXPERIMENTOS ENCONTRADOS NO(S) JSON(S) SELECIONADO(S):")
    print("=" * 75)
    for idx, (exp_name, items) in enumerate(grouped_experiments.items(), start=1):
        participants = {str(it.get("participant_id")) for it in items if it.get("participant_id")}
        aspects = {str(it.get("aspect_name")) for it in items if it.get("aspect_name")}
        print(
            f"  [{idx}] {exp_name} "
            f"({len(items)} vídeos | {len(participants)} participantes | {len(aspects)} aspecto(s))"
        )
    print("  [0] TODOS os experimentos (padrão)")
    print("-" * 75)

    while True:
        raw = input("Quais experimentos deseja extrair? (ex: 1,3 ou 0/Enter para todos, 'q' para sair): ")
        indices = parse_index_selection(raw, len(exp_names), allow_empty_all=True)
        if indices is not None:
            selected = OrderedDict()
            for i in indices:
                name = exp_names[i - 1]
                selected[name] = grouped_experiments[name]
            return selected
        print("Opção inválida. Informe números separados por vírgula, faixa (1-3) ou Enter para todos.")


def select_output_mode(num_experiments, cli_output_mode=None):
    """Define se os resultados de múltiplos experimentos vão para CSVs separados, unificado ou ambos."""
    if num_experiments <= 1:
        return "unified"

    if cli_output_mode in ("separate", "unified", "both"):
        return cli_output_mode

    print("\n" + "=" * 75)
    print(f"MODO DE SALVAMENTO PARA {num_experiments} EXPERIMENTOS:")
    print("=" * 75)
    print("  [1] Um CSV separado por experimento (padrão)")
    print("  [2] Um único CSV unificado com todos os experimentos")
    print("  [3] Ambos (um CSV por experimento + um CSV unificado)")
    print("-" * 75)

    mode_map = {"": "separate", "1": "separate", "2": "unified", "3": "both"}
    while True:
        choice = input("Escolha o modo de salvamento [1/2/3] (Enter = 1): ").strip().lower()
        if choice in ("q", "quit", "sair", "exit"):
            raise KeyboardInterrupt("Execução cancelada pelo usuário.")
        if choice in mode_map:
            return mode_map[choice]
        print("Opção inválida. Digite 1, 2 ou 3.")


def build_experiment_output_path(base_output, exp_name, used_slugs):
    """Gera o caminho do CSV de saída para um experimento específico."""
    base_slug = slugify_name(exp_name)
    slug = base_slug
    counter = 2
    while slug in used_slugs:
        slug = f"{base_slug}_{counter}"
        counter += 1
    used_slugs.add(slug)

    if str(base_output).lower().endswith(".csv"):
        stem, ext = os.path.splitext(base_output)
        return f"{stem}_{slug}{ext}"
    return os.path.join(base_output, f"{slug}.csv")


def build_unified_output_path(base_output):
    """Gera o caminho do CSV unificado."""
    if str(base_output).lower().endswith(".csv"):
        return base_output
    return os.path.join(base_output, "hedonic_features.csv")


def load_emotion_model(args, device):
    """Instancia o modelo escolhido e carrega os pesos do checkpoint."""
    model = None
    if args.emotionModel == "resnetBayesGMM":
        model = ResnetWithBayesianGMMHead(classes=args.classQuantity, resnetModel=args.resnetInnerModel)
    elif args.emotionModel == "resnetBayes":
        model = ResnetWithBayesianHead(args.classQuantity, resnetModel=args.resnetInnerModel)
    elif args.emotionModel == "resnetAttentionGMM":
        model = ResNet50WithAttentionGMM(num_classes=args.classQuantity, bottleneck="none", bayesianHeadType="VAD")
    elif args.emotionModel == "resnetAttentionLikelihood":
        model = ResNet50WithAttentionLikelihood(
            num_classes=args.classQuantity, bottleneck="none", bayesianHeadType="VAD"
        )
    elif args.emotionModel == "simpleNetwork":
        model = ResNet50WithAttentionLikelihoodNoVA(num_classes=args.classQuantity, bottleneck="none")
    elif args.emotionModel == "simpleNetworkCrossAtt":
        model = ResNet50WithCrossAttention(num_classes=args.classQuantity, bottleneck="none", num_sectors=8)
    elif args.emotionModel == "glint360ksimpleNetworkCrossAtt":
        model = Glint360kResNetWithCrossAttention(num_classes=args.classQuantity, pretrained_path=None, num_sectors=7)
    else:
        raise ValueError(f"Modelo '{args.emotionModel}' não suportado.")

    checkpoint = torch.load(args.weights, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def extract_for_dataset(model, dataset, device, batch_size, num_workers=0, desc="Extraindo features"):
    """Executa inferência em todos os frames do dataset mantendo a ordem exata entre predições e arquivos."""
    if len(dataset) == 0:
        return None, []

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    soft = nn.Softmax(dim=1)
    is_single_output_model = isinstance(
        model,
        (
            ResNet50WithAttentionLikelihoodNoVA,
            ResNet50WithCrossAttention,
            Glint360kResNetWithCrossAttention,
        ),
    )

    paths = []
    prediction_batches = []

    with torch.no_grad():
        for images, _, pathFile in tqdm.tqdm(dataloader, desc=desc, unit="batch"):
            paths.extend(pathFile)
            images = images.to(device)
            if not is_single_output_model:
                outputs, _, _ = model(images)
            else:
                outputs = model(images)
            outputs = soft(outputs)
            prediction_batches.append(outputs.cpu().numpy())

    predictions = np.concatenate(prediction_batches, axis=0) if prediction_batches else None
    return predictions, paths


def main():
    parser = argparse.ArgumentParser(description="Extract features from resnet emotion (Hedonic Dataset)")
    parser.add_argument("--weights", help="Weights", required=True)
    parser.add_argument("--pathBase", help="Root path for the hedonic dataset", required=True)
    parser.add_argument("--batch", type=int, help="Size of the batch", required=True)
    parser.add_argument("--output", default=None, help="File or directory to save CSV(s)", required=True)
    parser.add_argument("--emotionModel", help="Model for feature extraction", required=False, default="resnetBayesGMM")
    parser.add_argument("--resnetInnerModel", help="Inner ResNet backbone (for Bayes models)", required=False, default="resnet50")
    parser.add_argument("--classQuantity", type=int, help="Number of emotion classes", required=True)
    parser.add_argument("--emotion_labels", type=str, default=None, help="Custom emotion labels (comma-separated)")
    parser.add_argument("--imageSize", type=int, default=112, help="Input image size (default: 112)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers (default: 0)")
    parser.add_argument(
        "--json",
        nargs="+",
        default=None,
        help="Arquivo(s) JSON específico(s) para extração (ou 'all'). Se omitido, pergunta interativamente.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Nome(s) de experimento(s) dentro do JSON (ou 'all'). Se omitido, pergunta quando houver múltiplos.",
    )
    parser.add_argument(
        "--output_mode",
        choices=["separate", "unified", "both"],
        default=None,
        help="Modo de salvamento quando houver múltiplos experimentos: separate, unified ou both.",
    )

    args = parser.parse_args()

    try:
        # 1. Seleção do(s) arquivo(s) JSON ANTES de carregar o modelo
        selected_jsons = select_json_files(args.pathBase, cli_jsons=args.json)
        print("\nJSON(s) selecionado(s):")
        all_items = []
        for info in selected_jsons:
            print(f"  - {info['path']}")
            all_items.extend(info["items"])

        # 2. Agrupamento e seleção dos experimentos dentro do(s) JSON(s)
        grouped_experiments = group_items_by_experiment(all_items)
        selected_experiments = select_experiments(grouped_experiments, cli_experiments=args.experiments)

        # 3. Modo de salvamento (um CSV por experimento, unificado ou ambos)
        output_mode = select_output_mode(len(selected_experiments), cli_output_mode=args.output_mode)
    except KeyboardInterrupt as exc:
        print(f"\n{exc}")
        sys.exit(0)

    emotion_labels = None
    if args.emotion_labels:
        emotion_labels = [label.strip() for label in args.emotion_labels.split(",")]
        print(f"\nCustom emotion labels: {emotion_labels}")

    transform = transforms.Compose(
        [
            transforms.Resize((args.imageSize, args.imageSize)),
            transforms.ToTensor(),
        ]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nCarregando modelo '{args.emotionModel}' em {device}...")
    model = load_emotion_model(args, device)

    all_predictions = []
    all_paths = []
    saved_files = []
    used_slugs = set()
    total_exps = len(selected_experiments)

    for exp_idx, (exp_name, exp_items) in enumerate(selected_experiments.items(), start=1):
        print("\n" + "=" * 75)
        print(f"[{exp_idx}/{total_exps}] Experimento: {exp_name} ({len(exp_items)} vídeos no JSON)")
        print("=" * 75)

        dataset = VideoFramesDataset(
            root_dir=args.pathBase,
            transform=transform,
            items=exp_items,
        )

        print(f"Total de frames carregados para '{exp_name}': {len(dataset)}")
        if dataset.missing_dirs:
            print(
                f"[Aviso] {len(dataset.missing_dirs)} vídeo(s) sem pasta de frames encontrada "
                f"(ex: {dataset.missing_dirs[0]})."
            )

        if len(dataset) == 0:
            print(f"[Aviso] Pulando '{exp_name}': nenhum frame encontrado em disco.")
            continue

        preds, paths = extract_for_dataset(
            model=model,
            dataset=dataset,
            device=device,
            batch_size=args.batch,
            num_workers=args.num_workers,
            desc=f"Extraindo [{exp_idx}/{total_exps}] {exp_name[:35]}",
        )

        if preds is None or len(paths) == 0:
            continue

        if output_mode in ("separate", "both"):
            exp_csv_path = build_experiment_output_path(args.output, exp_name, used_slugs)
            if saveToCSV(preds, paths, exp_csv_path, emoHeaders=emotion_labels):
                saved_files.append((exp_name, exp_csv_path, len(paths)))
                print(f"[OK] CSV salvo: {exp_csv_path} ({len(paths)} frames)")

        if output_mode in ("unified", "both"):
            all_predictions.append(preds)
            all_paths.extend(paths)

    if output_mode in ("unified", "both") and all_predictions:
        unified_preds = np.concatenate(all_predictions, axis=0)
        unified_path = build_unified_output_path(args.output)
        if saveToCSV(unified_preds, all_paths, unified_path, emoHeaders=emotion_labels):
            label = "Unificado" if total_exps > 1 else next(iter(selected_experiments.keys()))
            saved_files.append((label, unified_path, len(all_paths)))
            print(f"\n[OK] CSV salvo: {unified_path} ({len(all_paths)} frames)")

    print("\n" + "=" * 75)
    print("RESUMO DA EXTRAÇÃO")
    print("=" * 75)
    if saved_files:
        for label, csv_path, count in saved_files:
            print(f"  • {label}: {csv_path} ({count} frames)")
    else:
        print("  Nenhum arquivo CSV foi gerado (nenhum frame encontrado).")
    print("=" * 75)


if __name__ == "__main__":
    main()
