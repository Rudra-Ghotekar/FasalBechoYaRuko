from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]

snapshot_download(
    repo_id="DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026",
    repo_type="dataset",
    local_dir=ROOT / "data" / "raw",
)
print("Download complete")