"""Criteo dataset download utility."""

import os
import subprocess


def download_criteo(output_dir: str = "data/raw") -> None:
    """Download Criteo Display Advertising dataset.

    Uses wget to download from Criteo's S3 bucket and extracts the archive.
    """
    os.makedirs(output_dir, exist_ok=True)
    archive_path = os.path.join(output_dir, "dac.tar.gz")

    if not os.path.exists(archive_path):
        print("Downloading Criteo dataset (~4.3GB compressed)...")
        subprocess.run(
            [
                "wget",
                "https://s3-eu-west-1.amazonaws.com/criteo-labs/dac.tar.gz",
                "-P",
                output_dir,
            ],
            check=True,
        )
    else:
        print(f"Archive already exists at {archive_path}, skipping download.")

    print("Extracting...")
    subprocess.run(
        ["tar", "-xzf", archive_path, "-C", output_dir],
        check=True,
    )
    print(f"Done! Dataset saved to {output_dir}/")


if __name__ == "__main__":
    download_criteo()
