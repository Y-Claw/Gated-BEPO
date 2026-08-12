# Keep the large model and dataset caches configurable.
hf_cache=${HF_CACHE_OVERRIDE:-$HOME/.cache/huggingface}
mkdir -p "$hf_cache"
export HF_HOME="$hf_cache"
export HF_DATASETS_CACHE="$hf_cache/datasets"
export TRANSFORMERS_CACHE="$hf_cache/transformers"
export HUGGINGFACE_HUB_CACHE="$hf_cache/hub"

save_path=${SEARCH_R1_DATA_DIR:-$HOME/data/searchR1}

index_file=$save_path/e5_Flat.index
corpus_file=$save_path/wiki-18.jsonl
retriever_name=e5
retriever_path=intfloat/e5-base-v2

python examples/search/retriever/retrieval_server.py \
  --index_path $index_file \
  --corpus_path $corpus_file \
  --topk 3 \
  --retriever_name $retriever_name \
  --retriever_model $retriever_path \
  --faiss_gpu \
  --port 8000 \
