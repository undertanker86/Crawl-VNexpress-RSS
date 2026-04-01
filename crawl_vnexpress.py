"""
Crawl articles from VnExpress by category.
Uses RSS feeds + multithreading.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import os

# ============================================================
# CONFIG
# ============================================================

CATEGORIES = {
    "thoi-su": "https://vnexpress.net/rss/thoi-su.rss",
    "the-gioi": "https://vnexpress.net/rss/the-gioi.rss",
    "kinh-doanh": "https://vnexpress.net/rss/kinh-doanh.rss",
    "the-thao": "https://vnexpress.net/rss/the-thao.rss",
    "giai-tri": "https://vnexpress.net/rss/giai-tri.rss",
    "giao-duc": "https://vnexpress.net/rss/giao-duc.rss",
    "suc-khoe": "https://vnexpress.net/rss/suc-khoe.rss",
    "doi-song": "https://vnexpress.net/rss/doi-song.rss",
    "du-lich": "https://vnexpress.net/rss/du-lich.rss",
    "khoa-hoc": "https://vnexpress.net/rss/khoa-hoc.rss",
    "so-hoa": "https://vnexpress.net/rss/so-hoa.rss",
    "phap-luat": "https://vnexpress.net/rss/phap-luat.rss",
}

MAX_WORKERS = 10
REQUEST_TIMEOUT = 10
OUTPUT_FILE = "vnexpress_dataset.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ============================================================
# COLLECT ARTICLE LINKS
# ============================================================


def get_links_from_rss(rss_url: str) -> list[str]:
    """Extract article URLs from an RSS feed."""
    try:
        res = requests.get(rss_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        res.raise_for_status()
        soup = BeautifulSoup(res.content, "xml")
        links = [item.find("link").text.strip() for item in soup.find_all("item") if item.find("link")]
        return links
    except Exception as e:
        print(f"  [RSS ERROR] {rss_url}: {e}")
        return []


# ============================================================
# SCRAPE ARTICLE CONTENT
# ============================================================


def scrape_article(url: str, label: str) -> dict | None:
    """Scrape a single article: title, description, content, date."""
    try:
        res = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")

        title_el = soup.select_one("h1.title-detail")
        title = title_el.get_text(strip=True) if title_el else ""

        desc_el = soup.select_one("p.description")
        description = desc_el.get_text(strip=True) if desc_el else ""

        content_nodes = soup.select("article.fck_detail p.Normal")
        content = " ".join(p.get_text(strip=True) for p in content_nodes)

        date_el = soup.select_one("span.date")
        pub_date = date_el.get_text(strip=True) if date_el else ""

        if not title or not content:
            return None

        return {
            "title": title,
            "description": description,
            "content": content,
            "label": label,
            "pub_date": pub_date,
            "url": url,
        }
    except Exception:
        return None


# ============================================================
# MAIN
# ============================================================


def main():
    print("=" * 60)
    print("  CRAWL VNEXPRESS DATA FOR MACHINE LEARNING")
    print("=" * 60)
    start_time = time.time()

    # Step 1: Collect links from RSS
    print("\n[1/2] COLLECTING ARTICLE LINKS...")
    all_tasks: list[tuple[str, str]] = []

    for category, rss_url in CATEGORIES.items():
        print(f"\n>> {category}")
        links = get_links_from_rss(rss_url)
        for link in links:
            all_tasks.append((link, category))
        print(f"  => {len(links)} articles")

    print(f"\n{'─' * 40}")
    print(f"Total: {len(all_tasks)} articles to scrape")
    print(f"{'─' * 40}")

    # Step 2: Scrape content with multithreading
    print(f"\n[2/2] SCRAPING CONTENT ({MAX_WORKERS} threads)...")
    final_data: list[dict] = []
    errors = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(scrape_article, url, label): (url, label)
            for url, label in all_tasks
        }

        done_count = 0
        total = len(futures)
        for future in as_completed(futures):
            done_count += 1
            result = future.result()
            if result:
                final_data.append(result)
            else:
                errors += 1

            if done_count % 50 == 0 or done_count == total:
                elapsed = time.time() - start_time
                print(f"  Progress: {done_count}/{total} | Success: {len(final_data)} | Errors: {errors} | {elapsed:.0f}s")

    # Step 3: Save to CSV
    if final_data:
        df = pd.DataFrame(final_data)
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

        print(f"\n{'=' * 60}")
        print(f"  DONE!")
        print(f"  - File: {os.path.abspath(OUTPUT_FILE)}")
        print(f"  - Total samples: {len(df)}")
        print(f"  - Time: {time.time() - start_time:.1f}s")
        print(f"\n  Distribution by category:")
        print(df["label"].value_counts().to_string(header=False))
        print(f"{'=' * 60}")
    else:
        print("\nNo data collected!")


if __name__ == "__main__":
    main()
