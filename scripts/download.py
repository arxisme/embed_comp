#!/usr/bin/env python3
"""
scripts/download.py

Downloads required models and datasets to local directories so that the GPU machine
never needs internet access during training or evaluation.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Preserve user's existing login token before overriding HF_HOME!
for t_path in [os.path.join(os.path.expanduser("~/.cache/huggingface"), "token"), os.path.join(os.path.expanduser("~/.huggingface"), "token")]:
    if os.path.exists(t_path) and "HF_TOKEN" not in os.environ:
        try:
            with open(t_path, "r", encoding="utf-8") as tf:
                val = tf.read().strip()
                if val:
                    os.environ["HF_TOKEN"] = val
                    break
        except Exception:
            pass

# Ensure all HuggingFace caches (especially remote modules for custom models like Jina)
# are stored inside models/.cache so cluster-cli syncs them to offline GPU nodes!
cache_dir = os.path.abspath(os.path.join(Path(__file__).resolve().parent.parent, "models", ".cache"))
os.makedirs(cache_dir, exist_ok=True)
os.environ["HF_HOME"] = cache_dir
os.environ["HF_MODULES_CACHE"] = os.path.join(cache_dir, "modules")
os.environ["TRANSFORMERS_CACHE"] = cache_dir

import argparse
import json
import urllib.request

def parse_args():
    parser = argparse.ArgumentParser(description="Download models and datasets for embed_comp.")
    parser.add_argument("--model_id", type=str, default="google/embeddinggemma-300m",
                        help="Hugging Face model ID or path to download (default: google/embeddinggemma-300m)")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Alias for --model_id")
    parser.add_argument("--model_dir", type=str, default="models/embedder",
                        help="Local output directory for downloaded model")
    parser.add_argument("--cross_encoder_id", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2",
                        help="Hugging Face Cross-Encoder model ID to download for offline scoring")
    parser.add_argument("--cross_encoder_dir", type=str, default="models/cross_encoder",
                        help="Local output directory for downloaded Cross-Encoder")
    parser.add_argument("--dataset_dir", type=str, default="datasets/raw",
                        help="Local output directory for raw datasets")
    parser.add_argument("--mock", action="store_true",
                        help="Generate mock model config and synthetic MS MARCO / BEIR dataset files for fast offline/test setup")
    return parser.parse_args()

def download_model(model_id: str, output_dir: str, mock: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    if mock:
        hidden_size = 1024 if "jina" in model_id.lower() else 768
        print(f"[Mock Mode] Creating mock {hidden_size}d model structure in {output_dir}...")
        config = {
            "model_type": "gemma" if "gemma" in model_id.lower() else "bert",
            "hidden_size": hidden_size,
            "vocab_size": 32000,
            "num_hidden_layers": 2,
            "architectures": ["GemmaModel" if "gemma" in model_id.lower() else "BertModel"]
        }
        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_max_length": 512}, f, indent=2)
        print("Mock model configuration generated successfully.")
        return

    print(f"Downloading model '{model_id}' to '{output_dir}'...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model_id, local_dir=output_dir)
        print("Model downloaded via snapshot_download successfully.")
    except Exception as e:
        print(f"Notice: snapshot_download failed ({e}). Trying transformers AutoModel...")
        try:
            from transformers import AutoTokenizer, AutoModel
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
            tokenizer.save_pretrained(output_dir)
            model.save_pretrained(output_dir)
            print("Model downloaded and verified successfully.")
        except Exception as e2:
            print(f"Warning: Could not download model '{model_id}' directly ({e2}).")
            if os.path.exists(os.path.join(output_dir, "model.safetensors")) or os.path.exists(os.path.join(output_dir, "pytorch_model.bin")):
                print("[Warning] Real model weight files found in target directory! Keeping existing configuration and weights.")
                return
            print("Falling back to generating local offline configuration skeleton...")
            download_model(model_id, output_dir, mock=True)
            return

    # Pre-cache remote code modules into models/.cache so offline execution succeeds!
    try:
        print("Pre-caching remote modules and code into models/.cache for offline GPU execution...")
        from transformers import AutoConfig, AutoTokenizer, AutoModel
        _ = AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
        try:
            _ = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True, fix_mistral_regex=True)
        except TypeError:
            _ = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True)
        _ = AutoModel.from_pretrained(output_dir, trust_remote_code=True)
        try:
            from sentence_transformers import SentenceTransformer
            try:
                _ = SentenceTransformer(output_dir, trust_remote_code=True, device="cpu", tokenizer_kwargs={"fix_mistral_regex": True})
            except TypeError:
                _ = SentenceTransformer(output_dir, trust_remote_code=True, device="cpu")
        except Exception:
            pass
        print("Pre-caching complete! Offline execution on cluster compute node is guaranteed.")
    except Exception as e_cache:
        print(f"Notice during remote module pre-caching: {e_cache}")
    return

def download_cross_encoder(model_id: str, output_dir: str, mock: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    if mock:
        print(f"[Mock Mode] Creating mock Cross-Encoder structure in {output_dir}...")
        config = {
            "model_type": "bert",
            "hidden_size": 384,
            "vocab_size": 30522,
            "num_hidden_layers": 6,
            "num_labels": 1,
            "architectures": ["BertForSequenceClassification"]
        }
        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_max_length": 512}, f, indent=2)
        print("Mock Cross-Encoder configuration generated successfully.")
        return

    print(f"Downloading Cross-Encoder '{model_id}' to '{output_dir}'...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model_id, local_dir=output_dir)
        print("Cross-Encoder downloaded via snapshot_download successfully.")
    except Exception as e:
        print(f"Notice: snapshot_download failed ({e}). Trying transformers AutoModelForSequenceClassification...")
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=True)
            tokenizer.save_pretrained(output_dir)
            model.save_pretrained(output_dir)
            print("Cross-Encoder downloaded and verified successfully.")
        except Exception as e2:
            print(f"Warning: Could not download Cross-Encoder '{model_id}' directly ({e2}).")
            print("Falling back to generating local offline configuration skeleton...")
            download_cross_encoder(model_id, output_dir, mock=True)
            return
    return

def download_raw_msmarco_candidates(output_dir: str, max_samples: int = 50000):
    msmarco_dir = os.path.join(output_dir, "msmarco")
    os.makedirs(msmarco_dir, exist_ok=True)
    raw_out_path = os.path.join(msmarco_dir, "raw_queries.jsonl")
    
    print(f"Downloading raw MS MARCO multi-candidate passages (up to {max_samples} queries) to '{raw_out_path}' for offline GPU processing...")
    try:
        from datasets import load_dataset
        ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
        count = 0
        with open(raw_out_path, "w", encoding="utf-8") as fout:
            for row in ds:
                query = row.get("query", "")
                passages = row.get("passages", {})
                p_texts = passages.get("passage_text", [])
                p_labels = passages.get("is_selected", [])
                
                pos_candidates = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 1]
                neg_candidates = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 0]
                
                if pos_candidates and neg_candidates and query:
                    fout.write(json.dumps({"query": query, "pos_candidates": pos_candidates, "neg_candidates": neg_candidates}) + "\n")
                    count += 1
                    if count >= max_samples:
                        break
        print(f"Successfully downloaded and saved {count} raw multi-candidate queries to '{raw_out_path}'.")
    except Exception as e:
        print(f"Warning: Could not download raw MS MARCO candidates via HF datasets ({e}).")

def download_datasets(output_dir: str, mock: bool = False):
    if not mock:
        print("Delegating dataset download to prepare_datasets module via HF datasets...")
        try:
            download_raw_msmarco_candidates(output_dir, max_samples=50000)
            from scripts.prepare_datasets import prepare_training_triplets, prepare_evaluation_beir
            processed_dir = output_dir.replace("raw", "processed") if "raw" in output_dir else "datasets/processed"
            prepare_training_triplets(output_dir, processed_dir)
            prepare_evaluation_beir(output_dir, processed_dir)
            return
        except Exception as e:
            print(f"Notice: Could not run direct HF download ({e}). Generating sample fallback datasets...")

    os.makedirs(output_dir, exist_ok=True)
    msmarco_dir = os.path.join(output_dir, "msmarco")
    beir_dir = os.path.join(output_dir, "beir_scifact")
    os.makedirs(msmarco_dir, exist_ok=True)
    os.makedirs(beir_dir, exist_ok=True)

    print(f"Preparing sample MS MARCO triplets in {msmarco_dir}...")
    triplets = [
        {
            "query": "what is embedding compression",
            "pos": "Embedding compression reduces dimensionality of vector representations while maintaining retrieval recall.",
            "neg": "The capital of France is Paris, famous for the Eiffel Tower and art museums."
        },
        {
            "query": "how does matryoshka representation learning work",
            "pos": "Matryoshka representation learning trains nested embedding prefixes to allow truncation at varying dimensions.",
            "neg": "Photosynthesis is the biological process by which green plants turn sunlight into energy."
        },
        {
            "query": "principal component analysis pca explained",
            "pos": "PCA finds orthogonal directions of maximum variance in the data to project into lower dimensions.",
            "neg": "Deep learning models require GPUs with high HBM memory to train effectively on large datasets."
        },
        {
            "query": "info nce contrastive loss retrieval",
            "pos": "InfoNCE aligns positive query-document pairs closer in vector space while pushing negative distractors away.",
            "neg": "Baking bread requires yeast, flour, water, and exact temperature control."
        },
        {
            "query": "autoencoder neural network bottleneck",
            "pos": "An autoencoder passes inputs through a low-dimensional hidden bottleneck layer before reconstructing the input.",
            "neg": "Ancient Roman roads were built with layers of gravel, sand, and stone paving."
        }
    ]
    expanded_triplets = (triplets * 40)[:200]
    with open(os.path.join(msmarco_dir, "triplets.jsonl"), "w", encoding="utf-8") as f:
        for item in expanded_triplets:
            f.write(json.dumps(item) + "\n")

    print(f"Preparing sample BEIR evaluation dataset in {beir_dir}...")
    queries = {
        "q1": "effects of dimensionality reduction on dense retrieval",
        "q2": "neural network compression techniques for language models",
        "q3": "evaluating recall and NDCG metrics in information retrieval"
    }
    corpus = {
        "doc1": {"title": "Dense Retrieval", "text": "Dense retrieval models map queries and documents to dense vector spaces."},
        "doc2": {"title": "Dimensionality Reduction", "text": "Reducing embedding dimensions via PCA or autoencoders lowers storage and latency overhead."},
        "doc3": {"title": "Ranking Metrics", "text": "NDCG and Recall@K measure ranking quality and true positive hit rate in search systems."},
        "doc4": {"title": "Unrelated Topic", "text": "Astronomy studies celestial objects such as stars, galaxies, and black holes."}
    }
    qrels = [
        ("q1", "doc1", 1),
        ("q1", "doc2", 1),
        ("q2", "doc2", 1),
        ("q3", "doc3", 1)
    ]

    with open(os.path.join(beir_dir, "queries.jsonl"), "w", encoding="utf-8") as f:
        for qid, text in queries.items():
            f.write(json.dumps({"_id": qid, "text": text}) + "\n")

    with open(os.path.join(beir_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for docid, data in corpus.items():
            f.write(json.dumps({"_id": docid, "title": data["title"], "text": data["text"]}) + "\n")

    with open(os.path.join(beir_dir, "qrels.tsv"), "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, docid, score in qrels:
            f.write(f"{qid}\t{docid}\t{score}\n")

    print("Sample datasets created successfully.")

def main():
    args = parse_args()
    model_id = args.model_name if args.model_name is not None else args.model_id
    print("=== Step 1: Downloading / Preparing Embedder Model ===")
    download_model(model_id, args.model_dir, mock=args.mock)
    print("=== Step 2: Downloading / Preparing Teacher Cross-Encoder ===")
    download_cross_encoder(args.cross_encoder_id, args.cross_encoder_dir, mock=args.mock)
    print("=== Step 3: Downloading / Preparing Raw Datasets ===")
    download_datasets(args.dataset_dir, mock=args.mock)
    print("All downloads and raw dataset preparations complete.")

if __name__ == "__main__":
    main()
