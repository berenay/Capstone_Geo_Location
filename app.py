"""AGÜ kampüsünde görsel konum tahmini için Streamlit arayüzü."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import folium
import numpy as np
import streamlit as st
import torch
from transformers import CLIPModel, CLIPProcessor
from streamlit_folium import st_folium

from kodlar.Capstione_01 import MODEL_ID, encode_image, rank_references
from src.data.metadata_loader import load_metadata
from src.prediction.geometric_reranker import load_matcher, rerank_candidates

PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_DIR / "raw_images"
METADATA_PATH = IMAGE_DIR / "metadata.xlsx"
CAMPUS_GEOJSON = PROJECT_DIR / "data" / "agu_sumer_campus.geojson"

st.set_page_config(page_title="AGÜ GeoLocation Guesser", page_icon="📍", layout="wide")


@st.cache_resource(show_spinner="CLIP modeli yükleniyor…")
def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model, device


@st.cache_resource(show_spinner="SuperPoint + LightGlue modeli yükleniyor…")
def load_geometric_matcher(device: str):
    return load_matcher(0 if device == "cuda" else -1)


@st.cache_data(show_spinner="Referans görselleri hazırlanıyor…")
def reference_vectors(signature: tuple[tuple[str, int, int], ...], _processor, _model, device: str):
    paths = [Path(item[0]) for item in signature]
    vectors = [encode_image(path, _processor, _model, device) for path in paths]
    return np.vstack(vectors).astype("float32")


@st.cache_data(show_spinner=False)
def reference_hashes(signature: tuple[tuple[str, int, int], ...]) -> frozenset[str]:
    return frozenset(
        hashlib.sha256(Path(item[0]).read_bytes()).hexdigest() for item in signature
    )


def reference_signature(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
        for path in paths
    )


def make_map(prediction: dict | None) -> folium.Map:
    campus_data = json.loads(CAMPUS_GEOJSON.read_text(encoding="utf-8"))
    campus_center = [38.73835, 35.47488]
    map_object = folium.Map(location=campus_center, zoom_start=16, control_scale=True)
    folium.GeoJson(
        campus_data,
        name="AGÜ Sümer Kampüsü (OpenStreetMap sınırı)",
        style_function=lambda _feature: {
            "color": "#1d4ed8",
            "weight": 3,
            "fillColor": "#60a5fa",
            "fillOpacity": 0.10,
        },
        tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=["Alan"]),
    ).add_to(map_object)

    if prediction:
        lat = prediction["lat"]
        lon = prediction["lon"]
        folium.CircleMarker(
            location=[lat, lon],
            radius=13,
            color="#b91c1c",
            weight=3,
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.35,
            tooltip=f"1. tahmin: {prediction['location_name']}",
        ).add_to(map_object)
        folium.Marker(
            location=[lat, lon],
            tooltip="Tahmin edilen koordinat",
            popup=(
                f"{prediction['location_name']}<br>"
                f"Enlem: {lat:.6f}<br>Boylam: {lon:.6f}<br>"
                f"Cosine benzerliği: {prediction['score']:.4f}"
            ),
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(map_object)
        map_object.location = [lat, lon]
        map_object.zoom_start = 17

    folium.LayerControl(collapsed=True).add_to(map_object)
    return map_object


st.title("AGÜ GeoLocation Guesser")
st.write(
    "Bir fotoğraf yükleyin. Sistem fotoğrafı yerel referans arşiviyle karşılaştırır, "
    "en benzer konumu bulur ve sonucu AGÜ Sümer Kampüsü haritasında gösterir."
)

with st.sidebar:
    st.header("Sorgu ayarları")
    uploaded = st.file_uploader(
        "JPEG veya PNG fotoğrafı",
        type=["jpg", "jpeg", "png"],
        help="Fotoğraf tahmin sırasında geçici olarak işlenir; raw_images klasörüne eklenmez.",
    )
    candidate_k = st.slider("CLIP ile getirilecek aday sayısı", min_value=3, max_value=10, value=10)
    use_geometric_reranking = st.checkbox(
        "SuperPoint + LightGlue + RANSAC ile yeniden sırala", value=True
    )
    st.caption("Test koordinatları tahmin adımında kullanılmaz. Değerlendirme etiketleri ayrı tutulmalıdır.")

query_hash = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None
prediction_key = (query_hash, use_geometric_reranking, candidate_k)
if st.session_state.get("prediction_key") != prediction_key:
    st.session_state.pop("prediction", None)
    st.session_state["prediction_key"] = prediction_key

reference_data = None
reference_paths: list[Path] = []
data_warnings: list[str] = []
try:
    reference_data, data_warnings = load_metadata(METADATA_PATH, IMAGE_DIR)
    reference_paths = reference_data["image_path"].tolist()
except Exception as exc:
    st.error(f"Referans verisi yüklenemedi: {exc}")
    st.info("raw_images/metadata.xlsx dosyasını ve listedeki referans fotoğraflarını kontrol edin.")
    st.stop()

for warning in data_warnings:
    st.warning(warning)

st.caption(f"Hazır referans sayısı: {len(reference_paths)}")

if uploaded is not None:
    st.image(uploaded.getvalue(), caption=f"Yüklenen sorgu: {Path(uploaded.name).name}", width=320)
    if st.button("Konumu tahmin et", type="primary"):
        if query_hash in reference_hashes(reference_signature(reference_paths)):
            st.error("Bu dosyanın aynısı referans kümesinde bulunuyor. Aynı fotoğrafı sorgu olarak değerlendiremeyiz.")
        else:
            try:
                with st.spinner("Görsel eşleştiriliyor… ilk çalıştırmada model indirilebilir."):
                    processor, model, device = load_clip_model()
                    signature = reference_signature(reference_paths)
                    vectors = reference_vectors(signature, processor, model, device)
                    suffix = Path(uploaded.name).suffix.lower() or ".jpg"
                    with tempfile.TemporaryDirectory(prefix="agu_geoloc_query_") as temp_dir:
                        query_path = Path(temp_dir) / f"query{suffix}"
                        query_path.write_bytes(uploaded.getvalue())
                        query_vector = encode_image(query_path, processor, model, device)
                        clip_ranked = rank_references(
                            query_vector, vectors, reference_paths, query_path, candidate_k
                        )
                        if use_geometric_reranking:
                            matcher = load_geometric_matcher(device)
                            geometric_ranked = rerank_candidates(
                                query_path, reference_paths, clip_ranked, matcher
                            )
                            ranked = geometric_ranked[:3]
                        else:
                            ranked = [
                                (index, score, None, None, None)
                                for index, score in clip_ranked[:3]
                            ]

                    clip_positions = {index: pos for pos, (index, _score) in enumerate(clip_ranked, 1)}

                matches = []
                for index, score, inliers, local_matches, inlier_ratio in ranked:
                    row = reference_data.iloc[index]
                    matches.append(
                        {
                            "filename": str(row["filename"]),
                            "location_name": str(row["location_name"] or "Açıklama yok"),
                            "lat": float(row["lat_deg"]),
                            "lon": float(row["lon_deg"]),
                            "score": float(score),
                            "clip_rank": int(clip_positions.get(index, 0)),
                            "inliers": inliers,
                            "local_matches": local_matches,
                            "inlier_ratio": inlier_ratio,
                            "image_path": str(reference_paths[index]),
                        }
                    )
                st.session_state["prediction"] = {
                    "prediction_key": prediction_key,
                    "matches": matches,
                    "ranking_method": "geometric" if use_geometric_reranking else "clip",
                    **matches[0],
                }
            except Exception as exc:
                st.error(f"Tahmin sırasında hata oluştu: {exc}")

prediction = st.session_state.get("prediction")
if prediction and prediction.get("prediction_key") == prediction_key:
    st.subheader("Tahmin sonucu")
    left, right = st.columns([1, 1])
    with left:
        st.metric("En benzer konum", prediction["location_name"])
        st.write(f"**Koordinat:** {prediction['lat']:.6f}, {prediction['lon']:.6f}")
        st.write(f"**Cosine benzerliği:** {prediction['score']:.4f}")
        if prediction["ranking_method"] == "geometric":
            st.write(
                f"**RANSAC iç-örneği:** {prediction['inliers']} / "
                f"{prediction['local_matches']} LightGlue eşleşmesi"
            )
            st.caption(f"İlk CLIP sırası: #{prediction['clip_rank']}")
        st.caption(
            "Cosine skoru olasılık veya kalibre edilmiş güven değildir. "
            "RANSAC iç-örnek sayısı da tek başına tahmin güveni değildir."
        )
    with right:
        st.write("**En iyi referans fotoğrafı**")
        st.image(prediction["image_path"], caption=prediction["filename"], width=360)

    st.subheader("AGÜ Sümer Kampüsü haritası")
    st_folium(make_map(prediction), height=560, key="agu_prediction_map")
    st.caption(
        "Daire koordinatı görsel olarak vurgular; metre cinsinden güven yarıçapı değildir. "
        "Kampüs çevresi OpenStreetMap’teki üniversite alanı çizgisidir, resmî mülkiyet sınırı değildir."
    )

    st.subheader("Diğer benzer referanslar")
    columns = st.columns(min(3, len(prediction["matches"])))
    for index, match in enumerate(prediction["matches"]):
        with columns[index % len(columns)]:
            st.image(
                match["image_path"],
                caption=(
                    f"#{index + 1} {match['location_name']} · "
                    f"CLIP #{match['clip_rank']} · cosine {match['score']:.4f} · "
                    + (
                        f"RANSAC {match['inliers']}/{match['local_matches']} · "
                        if match["inliers"] is not None
                        else ""
                    )
                    + f"{match['lat']:.6f}, {match['lon']:.6f}"
                ),
            )
else:
    st.subheader("AGÜ Sümer Kampüsü")
    st_folium(make_map(None), height=560, key="agu_campus_map")

st.caption("Harita tabanı ve alan çizgisi: © OpenStreetMap contributors (ODbL).")

