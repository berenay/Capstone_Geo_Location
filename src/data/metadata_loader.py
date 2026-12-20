"""Excel metadata tablosunu yükler, koordinatları doğrular ve görselleri çözer."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"filename", "lat", "lon", "location_name"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def resolve_image_path(filename: object, image_dir: Path) -> Path:
    """Excel'deki dosya adını görsel klasöründe tam yola çözer."""
    name = str(filename).strip()
    if not name or name.lower() == "nan":
        raise ValueError("filename alanı boş.")

    direct = image_dir / name
    if direct.is_file():
        return direct.resolve()

    if Path(name).suffix:
        raise FileNotFoundError(f"Görsel bulunamadı: {direct}")

    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{name}{extension}"
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"Görsel bulunamadı: {direct} (uzantısız ad da denendi)")


def coordinate_degrees(value: object, field: str, excel_row: int) -> float:
    """Ondalık dereceyi veya 1.000.000 ile ölçeklenmiş sayıyı dereceye çevirir."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Excel {excel_row}. satırında {field} sayısal değil: {value!r}") from exc

    if not math.isfinite(number):
        raise ValueError(f"Excel {excel_row}. satırında {field} boş veya sonlu değil.")
    if abs(number) > 180:
        number /= 1_000_000

    limit = 90 if field == "lat" else 180
    if not -limit <= number <= limit:
        raise ValueError(f"Excel {excel_row}. satırında {field} aralık dışında: {number}")
    return number


def _companion_csv_warning(csv_path: Path, excel_count: int) -> str | None:
    """Yan CSV'nin kayıt sayısı farklıysa Excel'i kaynak kabul ettiğini bildirir."""
    if not csv_path.is_file():
        return None

    try:
        try:
            content = csv_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            content = csv_path.read_text(encoding="cp1254")
        rows = [row for row in csv.reader(io.StringIO(content), delimiter="\t") if any(cell.strip() for cell in row)]
        csv_count = max(0, len(rows) - 1)
    except (OSError, csv.Error) as exc:
        return f"Eşlik eden CSV okunamadı ({exc}); Excel kullanılmaya devam ediliyor."

    if csv_count != excel_count:
        return (
            f"Eşlik eden metadata.csv {csv_count} kayıt, Excel {excel_count} kayıt içeriyor. "
            "Kaynak olarak Excel kullanıldı; CSV birleştirilmedi."
        )
    return None


def load_metadata(metadata_path: Path, image_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Metadata'yı doğrulanmış sütunlar ve çözümlenmiş görsel yollarıyla döndürür."""
    metadata_path = Path(metadata_path)
    image_dir = Path(image_dir)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Excel metadata dosyası bulunamadı: {metadata_path}")

    try:
        data = pd.read_excel(metadata_path, engine="openpyxl")
    except ImportError as exc:
        raise RuntimeError("Excel okumak için openpyxl gerekli; requirements.txt dosyasını kurun.") from exc

    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(f"Excel'de gerekli sütun(lar) yok: {', '.join(sorted(missing_columns))}")

    # Tamamen boş biçimlendirilmiş satırları ve yalnızca image_id içeren
    # boş yer tutucuları kayıt sayma; atlanan satırları kullanıcıya bildir.
    data = data.dropna(how="all").copy()
    warnings: list[str] = []
    required_values = ["filename", "lat", "lon", "location_name"]
    placeholder_indices = [
        index
        for index, row in data.iterrows()
        if all(
            pd.isna(row[column]) or (isinstance(row[column], str) and not row[column].strip())
            for column in required_values
        )
    ]
    if placeholder_indices:
        excel_rows = ", ".join(str(int(index) + 2) for index in placeholder_indices)
        warnings.append(
            f"Excel satırları {excel_rows}: filename/lat/lon/location_name boş olduğu için "
            "yer tutucu kayıtlar kullanılmadı."
        )
        data = data.drop(index=placeholder_indices).copy()
    if data.empty:
        raise ValueError("Excel'de hiç kullanılabilir referans kaydı bulunamadı.")

    problems: list[str] = []
    resolved_paths: list[Path | None] = []
    latitudes: list[float | None] = []
    longitudes: list[float | None] = []

    if "image_id" in data.columns:
        duplicate_ids = data["image_id"].dropna().astype(str).str.strip()
        duplicate_ids = duplicate_ids[duplicate_ids.duplicated(keep=False)]
        if not duplicate_ids.empty:
            problems.append(f"Tekrarlanan image_id değerleri: {', '.join(sorted(set(duplicate_ids)))}")

    for index, row in data.iterrows():
        excel_row = int(index) + 2  # İlk satır sütun başlıklarıdır.
        try:
            resolved_paths.append(resolve_image_path(row["filename"], image_dir))
        except (ValueError, FileNotFoundError) as exc:
            resolved_paths.append(None)
            problems.append(f"Satır {excel_row}: {exc}")

        try:
            latitudes.append(coordinate_degrees(row["lat"], "lat", excel_row))
        except ValueError as exc:
            latitudes.append(None)
            problems.append(str(exc))

        try:
            longitudes.append(coordinate_degrees(row["lon"], "lon", excel_row))
        except ValueError as exc:
            longitudes.append(None)
            problems.append(str(exc))

        label = "" if pd.isna(row["location_name"]) else str(row["location_name"]).strip()
        if not label:
            warnings.append(f"Excel {excel_row}. satırında location_name boş.")

    names = [str(value).strip().casefold() for value in data["filename"] if not pd.isna(value)]
    duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicate_names:
        problems.append(f"Tekrarlanan filename değerleri: {', '.join(duplicate_names)}")

    if "split" in data.columns:
        missing_split = data["split"].isna() | data["split"].astype(str).str.strip().eq("")
        if missing_split.any():
            rows = ", ".join(str(int(index) + 2) for index in data.index[missing_split])
            warnings.append(f"split alanı boş olan Excel satırları: {rows}; değerler otomatik atanmadı.")

    if problems:
        raise ValueError("Metadata doğrulaması başarısız:\n - " + "\n - ".join(problems))

    data["filename"] = data["filename"].astype(str).str.strip()
    data["location_name"] = data["location_name"].fillna("").astype(str).str.strip()
    data["lat_deg"] = [float(value) for value in latitudes]
    data["lon_deg"] = [float(value) for value in longitudes]
    data["image_path"] = [Path(value) for value in resolved_paths if value is not None]

    csv_warning = _companion_csv_warning(metadata_path.with_suffix(".csv"), len(data))
    if csv_warning:
        warnings.append(csv_warning)

    return data.reset_index(drop=True), warnings

