"""
Descarga los recursos externos del proyecto:
  * MRL Eye Dataset (~342 MB) -> data/mrl/
  * Modelo MediaPipe Face Landmarker (~3.7 MB) -> models/face_landmarker.task

Uso:
    python src/download_data.py
"""
import urllib.request
import zipfile

import config as C


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[ya existe] {dest.name}")
        return

    def hook(blocks, block_size, total):
        if total > 0:
            print(f"\r  {min(100, blocks * block_size * 100 // total):3d}%", end="")

    print(f"Descargando {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    tmp.rename(dest)
    print()


def main():
    download(C.FACE_MODEL_URL, C.FACE_MODEL)
    zip_path = C.DOWNLOADS_DIR / "mrlEyes_2018_01.zip"
    download(C.MRL_URL, zip_path)
    if not any(C.MRL_DIR.rglob("*.png")):
        print("Descomprimiendo MRL...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(C.MRL_DIR)
    n = sum(1 for _ in C.MRL_DIR.rglob("*.png"))
    print(f"MRL listo: {n} imágenes en {C.MRL_DIR}")


if __name__ == "__main__":
    main()
