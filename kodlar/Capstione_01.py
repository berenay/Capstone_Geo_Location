"""Excel'deki referans verisini doğrulayan ve CLIP ile eşleştiren demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

try:
    import numpy as np
    import torch
    from transformers import CLIPModel, CLIPProcessor
except ImportError as exc:
    missing = getattr(exc, "name", "bilinmeyen paket")
    raise SystemExit(
        f"Eksik Python paketi: {missing}. "
        "Proje .venv ortamını kullanıp requirements.txt dosyasını kurun."
    ) from exc

try:
    import faiss
except ImportError:
    faiss = None

from src.data.image_loader import inspect_image, load_rgb_image
from src.data.metadata_loader import load_metadata

IMAGE_DIR = PROJECT_DIR / "raw_images"
METADATA_PATH = IMAGE_DIR / "metadata.xlsx"
MODEL_ID = "openai/clip-vit-large-patch14"


def load_reference_data():
    """Excel metaverisini ve çözümlenmiş görsel yollarını yükler."""
    data, warnings = load_metadata(METADATA_PATH, IMAGE_DIR)
    return data, data["image_path"].tolist(), warnings


def encode_image(path: Path, processor: CLIPProcessor, model: CLIPModel, device: str) -> np.ndarray:
    image = load_rgb_image(path)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.get_image_features(**inputs, return_dict=True)
        # Transformers 5 havuzlanmış vektörü çıktı nesnesinin içinde sunar.
        features = getattr(output, "pooler_output", output)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return features.cpu().numpy().astype("float32")


def rank_references(
    query_vector: np.ndarray,
    reference_vectors: np.ndarray,
    paths: list[Path],
    query_path: Path,
    top_k: int,
) -> list[tuple[int, float]]:
    """FAISS varsa onu, yoksa NumPy cosine sıralamasını kullanır."""
    query_path = query_path.resolve()
    allowed = [i for i, path in enumerate(paths) if path.resolve() != query_path]
    if not allowed:
        raise ValueError("Sorgu dosyasıyla aynı olmayan referans kalmadı.")

    k = min(top_k, len(allowed))
    if faiss is not None:
        index = faiss.IndexFlatIP(reference_vectors.shape[1])
        index.add(reference_vectors)
        scores, indices = index.search(query_vector, len(paths))
        ranked = [
            (int(index_value), float(score))
            for index_value, score in zip(indices[0], scores[0])
            if int(index_value) in allowed
        ]
    else:
        scores = (reference_vectors @ query_vector[0]).astype("float32")
        ranked = [(i, float(scores[i])) for i in allowed]
        ranked.sort(key=lambda item: item[1], reverse=True)

    return ranked[:k]


def print_data_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        print(f"Uyarı: {warning}")


def validate_all_images(data, paths: list[Path]) -> int:
    """Excel'deki tüm görselleri model indirmeden açıp doğrular."""
    problems: list[str] = []
    print(f"Excel kaydı: {len(data)} | Görsel klasörü: {IMAGE_DIR}")
    for row_index, (row, path) in enumerate(zip(data.itertuples(index=False), paths), start=1):
        try:
            details = inspect_image(path)
            print(
                f"OK {row_index:02d}. {row.filename} | "
                f"{details['width']}x{details['height']} | "
                f"({row.lat_deg:.6f}, {row.lon_deg:.6f}) | "
                f"{row.location_name or 'Açıklama yok'}"
            )
        except (OSError, ValueError) as exc:
            problems.append(f"{path}: {exc}")

    if problems:
        print("\nGörsel doğrulama hataları:")
        for problem in problems:
            print(f" - {problem}")
        return 1

    print(f"\nBaşarılı: {len(paths)} referans görselinin tamamı açıldı ve doğrulandı.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Metadata doğrulaması veya CLIP tabanlı benzer görsel araması."
    )
    parser.add_argument("query", nargs="?", help="Sorgu JPEG/PNG dosyasının yolu")
    parser.add_argument("--top-k", type=int, default=3, help="Gösterilecek eşleşme sayısı (varsayılan: 3)")
    parser.add_argument(
        "--geometric-rerank",
        action="store_true",
        help="CLIP adaylarını SuperPoint + LightGlue + RANSAC ile yeniden sırala",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
        help="Geometrik kontrolden geçirilecek CLIP adayı (varsayılan: 10)",
    )
    parser.add_argument(
        "--validate-data",
        action="store_true",
        help="Excel ve tüm referans görsellerini model indirmeden doğrula",
    )
    args = parser.parse_args()

    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("--top-k ve --candidate-k en az 1 olmalı.")

    try:
        data, reference_paths, warnings = load_reference_data()
        print_data_warnings(warnings)

        if args.validate_data:
            return validate_all_images(data, reference_paths)

        query_text = args.query or input("Karşılaştırılacak JPEG/PNG dosyasının tam yolunu girin: ").strip().strip('"')
        query_path = Path(query_text).expanduser()
        if not query_path.is_absolute():
            query_path = (Path.cwd() / query_path).resolve()
        else:
            query_path = query_path.resolve()
        if not query_path.is_file():
            print(f"Hata: sorgu dosyası bulunamadı: {query_path}", file=sys.stderr)
            return 2

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Referans kaydı: {len(data)} | Çalışma aygıtı: {device.upper()}")
        print(f"Görsel arama: {'FAISS' if faiss is not None else 'NumPy (FAISS yok)'}")
        print(f"CLIP modeli yükleniyor: {MODEL_ID}")
        if device == "cpu":
            print("Not: İlk kullanımda model internetten indirilir; CPU'da işlem yavaş olabilir.")

        processor = CLIPProcessor.from_pretrained(MODEL_ID)
        model = CLIPModel.from_pretrained(MODEL_ID).to(device)
        model.eval()

        print("Referans görsellerinin özellikleri çıkarılıyor...")
        reference_vectors = np.vstack(
            [encode_image(path, processor, model, device) for path in reference_paths]
        )
        query_vector = encode_image(query_path, processor, model, device)
        candidate_count = max(args.top_k, args.candidate_k) if args.geometric_rerank else args.top_k
        clip_results = rank_references(
            query_vector, reference_vectors, reference_paths, query_path, candidate_count
        )
        if args.geometric_rerank:
            from src.prediction.geometric_reranker import load_matcher, rerank_candidates

            matcher = load_matcher(0 if device == "cuda" else -1)
            results = rerank_candidates(query_path, reference_paths, clip_results, matcher)[: args.top_k]
        else:
            results = [(index, score, None, None, None) for index, score in clip_results]

        print(f"\nSorgu: {query_path.name}")
        print("Benzerlik puanı cosine skorudur; olasılık veya kalibre edilmiş güven değildir.\n")
        for rank, (row_index, score, inliers, local_matches, _inlier_ratio) in enumerate(results, start=1):
            row = data.iloc[row_index]
            label = row["location_name"] or "Açıklama yok"
            print(f"#{rank} {row['filename']} | {label}")
            print(f"   Koordinat: {row['lat_deg']:.6f}, {row['lon_deg']:.6f}")
            print(f"   Cosine benzerliği: {score:.4f}")
            if inliers is not None:
                print(f"   RANSAC iç-örneği: {inliers} / {local_matches} LightGlue eşleşmesi")
            print(f"   Referans yolu: {reference_paths[row_index]}")

        if args.geometric_rerank:
            print("\nSıralama: CLIP top-K adayları, RANSAC iç-örnek sayısı ve CLIP skoru.")
            print("RANSAC iç-örnek sayısı kalibre edilmiş güven değildir.")
        else:
            print("\nBaseline tahmini, ilk CLIP eşleşen referansın koordinatıdır.")
        return 0
    except Exception as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

