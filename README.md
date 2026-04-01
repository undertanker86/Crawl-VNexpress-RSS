# Crawl VnExpress

Crawl articles from VnExpress via RSS feeds for ML text classification.
## Requirements

### Setup conda env

## Setup

```bash
conda create -n crawl_vnexpress python=3.13 -y
conda activate crawl_vnexpress
pip install -r requirements.txt
```

## Run

```bash
python crawl_vnexpress.py
```

Output: `vnexpress_dataset.csv` with columns `title`, `description`, `content`, `label`, `pub_date`, `url`.
