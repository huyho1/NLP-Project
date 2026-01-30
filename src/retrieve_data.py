from huggingface_hub import hf_hub_download
import pandas as pd
import pyarrow.dataset as ds
import gc, os
from tqdm import tqdm

repo = "fddemarco/pushshift-reddit-comments"
files_to_process = []

for y in ["2012", "2013", "2014", "2015"]:
    for m in [f"{i:02d}" for i in range(1, 13)]:
        files_to_process.append(f"data/RC_{y}-{m}.parquet")

for m in ["01", "02"]:
    files_to_process.append(f"data/RC_2016-{m}.parquet")

target_subreddits = {
    "wallstreetbets","investing","stocks","personalfinance",
    "trading","stockmarket","tradingreligion","asktrading",
    "bulltrader","finance","stocktrader","wealthify",
    "investoradvice","daytrading"
}

output_csv = "./Datasets/filtered_reddit.csv"
first_write = True

for file_path in tqdm(files_to_process, desc="Overall Progress"):
    try:
        print(f"\nDownloading {file_path} ...")
        local_file = hf_hub_download (
            repo_id=repo,
            filename=file_path,
            repo_type="dataset",
            local_dir="/tmp",
            local_dir_use_symlinks=False
        )

        dataset = ds.dataset(local_file, format="parquet")

        total_matches = 0

        for batch in dataset.to_batches(columns=["subreddit"]):
            df = batch.to_pandas()
            df["subreddit"] = df["subreddit"].str.lower().str.strip()

            mask = df["subreddit"].isin(target_subreddits)
            matches = mask.sum()
            total_matches += matches

        print(f"Matches found: {total_matches}")

        if total_matches > 0:
            for batch in dataset.to_batches():
                df = batch.to_pandas()
                df["subreddit"] = df["subreddit"].str.lower().str.strip()
                df_filtered = df[df["subreddit"].isin(target_subreddits)]
                if not df_filtered.empty:
                    df_filtered.to_csv(output_csv, mode="a", index=False, header=first_write)
                    first_write = False

        del dataset
        gc.collect()
        os.remove(local_file)
        os.system("rm -rf ~/.cache/huggingface/hub/*")
        print("Clear complete")

    except Exception as e:
        print(f"Error on {file_path}: {e}")
        continue

print("Done! Output saved to:", output_csv)