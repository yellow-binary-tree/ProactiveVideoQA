PAUC
---

# Introduction
PAUC is a metric for evaluating proactive interaction models, as introduced in [ProactiveBench: A Comprehensive Benchmark Evaluating Proactive Interactions in Video Large Language Models](https://arxiv.org/abs/2507.09313).
Inspired by user journey maps, PAUC employs a line graph to track how the quality of a model’s responses evolves with time throughout the video, thereby highlighting the inherently dynamic nature of proactive interaction. 

![Metric](../assets/metric.jpg)

# How to use
1. First, you need to change your model predictions to the following format (the model output format of [MMDuet](https://github.com/yellow-binary-tree/MMDuet)). Each example should look like:
```json
{
    "question_id": "question_id of this example from data/{dataset}/anno.json",
    "model_response_list": [
        {"time": t1, "content": "model pred reply 1"},
        {"time": t2, "content": "model pred reply 2"},
    ]
}
```

2. Calculate the LLM score at each prediction time. We use [OpenAI Batch API](https://platform.openai.com/docs/guides/batch):

Suppose your model prediction file is `${output_folder}/pred.jsonl`:

- Create input batch file:
```bash
python judge_llm_scores_openai.py --func batch_input \
    --pred_fname ${output_folder}/pred.jsonl \
    --gold_fname ../data/${dataset}/anno.json \
    --output_fname ${output_folder}/batch_input-gpt-4.1.jsonl
```

- Send the batch file:
```bash
export OPENAI_API_KEY=your_openai_api_key
python judge_llm_scores_openai.py --func send_batch \
    --input_fname ${output_folder}/batch_input-gpt-4.1.jsonl \
    --description "${output_folder} LLM Score GPT-4.1"
```

- You can use the following command to check the processing of your batch request:
```bash
export OPENAI_API_KEY=your_openai_api_key
python judge_llm_scores_openai.py --func check_batch
```

- When your batch input is processed, you can get your batch output file id which looks like `file-XXXX`. Get OpenAI batch output:
```bash
export OPENAI_API_KEY=your_openai_api_key
python judge_llm_scores_openai.py --func get_batch \
    --output_fname ${output_folder}/batch_output-gpt-4.1.jsonl \
    --file_id file-XXXX
```

- Process the batch output to get the polyline of PAUC:
```bash
python judge_llm_scores_openai.py --func batch_output \
    --input_fname ${output_folder}/batch_output-gpt-4.1.jsonl \
    --pred_fname ${output_folder}/pred.jsonl \
    --gold_fname ../data/${dataset}/anno.json \
    --output_fname ${output_folder}/llm_scores-gpt-4.1.json
```

3. Calculate the final PAUC score:
```bash
python judge_llm_scores_openai.py --func stat_metric \
    --input_fname ${output_folder}/llm_scores-gpt-4.1.json
```
