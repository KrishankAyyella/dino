from icrawler.builtin import BingImageCrawler
import os
from PIL import Image
from tqdm import tqdm
import hashlib

def hash_image(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def remove_duplicates_and_invalid(folder):
    hashes = set()
    for filename in tqdm(os.listdir(folder), desc=f"Cleaning {folder}"):
        path = os.path.join(folder, filename)
        try:
            img = Image.open(path)
            img.verify()

            img_hash = hash_image(path)
            if img_hash in hashes:
                os.remove(path)
            else:
                hashes.add(img_hash)

        except Exception:
            os.remove(path)

def scrape_clean_images(keyword, folder_name, max_num=200):
    os.makedirs(folder_name, exist_ok=True)
    print(f"📷 Scraping: {keyword} → {folder_name}")

    crawler = BingImageCrawler(storage={"root_dir": folder_name})
    crawler.crawl(keyword=keyword, max_num=max_num)

    print(f"🧹 Cleaning: {folder_name}")
    remove_duplicates_and_invalid(folder_name)

# === RUN SCRAPING ===

BASE_DIR = "assam_animals"

# Elephant
scrape_clean_images("Indian Elephant", os.path.join(BASE_DIR, "elephant"), max_num=200)

# Rhino
scrape_clean_images("Indian Rhinoceros", os.path.join(BASE_DIR, "rhino"), max_num=200)