# Colab Commands

Run these cells after mounting Google Drive and cloning or uploading this repository.

```bash
%cd /content/ownRec
!pip -q install -r requirements-colab.txt
```

```bash
!python scripts/01_prepare_data.py \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/data \
  --max_reviews 200000 \
  --max_users 1000 \
  --max_items 2000
```

```bash
!python scripts/02_build_sid.py \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/data/items.parquet \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/sid \
  --embedding_dir /content/drive/MyDrive/TSRec_Lite/outputs/embeddings
```

```bash
!python scripts/03_build_sft_data.py \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/sid/items_with_sid.parquet \
  --splits_file /content/drive/MyDrive/TSRec_Lite/outputs/data/splits.json \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/sft_data
```

Random initialization baseline:

```bash
!python scripts/04_train_lora.py \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/sid/items_with_sid.parquet \
  --train_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/train_rec_only.jsonl \
  --valid_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/valid.jsonl \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/checkpoints/random_init
```

Semantic initialization:

```bash
!python scripts/04_train_lora.py \
  --semantic_init \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/sid/items_with_sid.parquet \
  --train_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/train_rec_only.jsonl \
  --valid_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/valid.jsonl \
  --sid_keywords_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/sid_keywords.json \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/checkpoints/semantic_init
```

Semantic initialization plus token-level alignment:

```bash
!python scripts/04_train_lora.py \
  --semantic_init \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/sid/items_with_sid.parquet \
  --train_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/train_full.jsonl \
  --valid_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/valid.jsonl \
  --sid_keywords_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/sid_keywords.json \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/checkpoints/semantic_align
```

Evaluate one adapter:

```bash
!python scripts/05_evaluate.py \
  --adapter_dir /content/drive/MyDrive/TSRec_Lite/outputs/checkpoints/semantic_align \
  --items_file /content/drive/MyDrive/TSRec_Lite/outputs/sid/items_with_sid.parquet \
  --test_file /content/drive/MyDrive/TSRec_Lite/outputs/sft_data/test.jsonl \
  --output_dir /content/drive/MyDrive/TSRec_Lite/outputs/results \
  --candidate_limit 1000
```
