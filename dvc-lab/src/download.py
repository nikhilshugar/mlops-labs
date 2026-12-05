import os
import urllib.request

from common import RAW_PATH, load_params


def download(url, out_path):
    """Downloads the dataset from url and saves it to out_path."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    urllib.request.urlretrieve(url, out_path)
    print(f"Downloaded {url} to {out_path}")


if __name__ == "__main__":
    params = load_params()
    download(params["data"]["url"], RAW_PATH)