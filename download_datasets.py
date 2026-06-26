import os
import warnings
import logging

warnings.filterwarnings('ignore')
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("datasets").setLevel(logging.ERROR)

from datasets import load_dataset

def download_all_datasets():
    # 1. Define a specific folder to hold the offline cache.
    # We will place this right next to the script in the FedCM directory.
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_dataset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    # Force Hugging Face to use this cache directory
    os.environ["HF_DATASETS_CACHE"] = cache_dir

    # 2. List the exact dataset identifiers we need
    datasets = [
        ("cifar10", None),
        ("cifar100", None),
        ("fashion_mnist", None),
        ("svhn", "cropped_digits"),  # SVHN requires the "cropped_digits" config
        ("flwrlabs/femnist", None),
    ]

    print(f"Starting dataset downloads. Files will be cached to:\n{cache_dir}\n")

    for ds_name, config in datasets:
        print(f"Downloading {ds_name}...")
        try:
            if config:
                load_dataset(ds_name, config, cache_dir=cache_dir)
            else:
                load_dataset(ds_name, cache_dir=cache_dir)
            print(f"  -> Successfully downloaded and cached {ds_name}.\n")
        except Exception as e:
            print(f"  -> Failed to download {ds_name}: {e}\n")

    print("=" * 60)
    print("DOWNLOAD COMPLETE!")
    print("=" * 60)
    print("Next steps for your HPC Cluster:")
    print("1. Compress the 'hf_dataset_cache' folder.")
    print("   (e.g., zip -r hf_dataset_cache.zip hf_dataset_cache/)")
    print("2. Move the compressed file to your HPC cluster and extract it.")
    print("3. In your cluster job script, set the environment variable:")
    print("   export HF_DATASETS_CACHE=\"/path/to/extracted/hf_dataset_cache\"")
    print("4. Run main.py as normal.")

if __name__ == "__main__":
    download_all_datasets()
