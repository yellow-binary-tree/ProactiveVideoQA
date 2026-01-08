Code for offline models to inference on ProactiveVideoQA
---

We provide a minimum example code for offline models including GPT 4.1, Gemini, InternVL2.5, and LLaVA-OneVision to inference on ProactiveVideoQA. You can refer to this code to implement other models of interest.

For proactive models, we recommend that you refer to the official documentations in their homepages: [MMDuet](https://github.com/yellow-binary-tree/MMDuet) and [VideoLLM-Online](https://showlab.github.io/videollm-online).

# Requirements
```
transformers==4.90.0
torch==2.6.0
torchvision==0.21.0
Pillow
decord==0.6.0

openai
google-generativeai
```

If you want to run LLaVA-OneVision, you also need to install `llava` following [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)

# Example Usage
```shell
python -u inference_independent_chunks.py \
    --llm_pretrained OpenGVLab/InternVL2_5-8B \
    --video_chunk_sec 2 \
    --test_fname ../data/WEB/anno.json \
    --input_dir ../data/WEB/videos/ \
    --output_fname ./outputs/WEB/results.jsonl \
    > ./outputs/WEB/results.log 2>&1 &
```