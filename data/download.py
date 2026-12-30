"""Скачивает наборы Kosarak и Retail из репозитория FIMI и сверяет SHA-256."""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://fimi.uantwerpen.be/data/{}"
SHA256 = {
    "kosarak.dat.gz": "b7f575183ba6e7f61e9a7b51ec386d33ce503a14227832ad5986bb57baaf0102",
    "retail.dat.gz": "4a512799ac811b813e7c88bf3e2082403b7e10502785e1330e04177b17b3da84",
}
ATTEMPTS = 3


def is_valid(path, digest):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def fetch(name, digest, folder):
    path, part = folder / name, folder / f"{name}.part"
    if is_valid(path, digest):
        print(f"{name}: уже есть")
        return True
    for attempt in range(1, ATTEMPTS + 1):
        try:
            urllib.request.urlretrieve(URL.format(name), part)
        except OSError as error:                # в том числе оборванная загрузка
            print(f"{name}: попытка {attempt} не удалась ({error})")
            continue
        if is_valid(part, digest):
            part.replace(path)
            print(f"{name}: готово")
            return True
        print(f"{name}: попытка {attempt}, контрольная сумма не совпала")
    part.unlink(missing_ok=True)
    return False


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.exit(0 if all([fetch(n, d, here) for n, d in SHA256.items()]) else 1)
