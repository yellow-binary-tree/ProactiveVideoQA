import os, json
from tqdm import tqdm
from transformers import HfArgumentParser, TrainingArguments

from baselines import load_model, inference
from dataclasses import dataclass
from utils.video_utils import get_video_length_sec


@dataclass
class TestArguments(TrainingArguments):
    # model settings
    llm_pretrained: str = 'lmms-lab/llava-onevision-qwen2-7b-ov'
    attn_implementation: str = 'flash_attention_2'

    # inference settings
    frame_resolution: int = 384
    frame_fps: float = 2
    video_chunk_sec: int = 2
    need_judge_answerable: int = 1  # if true, in the first turn we will ask the model if the question is answerable, then in the next turn we will let the model to answer the question

    # input & output settings
    input_dir: str = '../data/WEB/videos/'      # folder of input videos
    test_fname: str = '../data/WEB/anno.json'   # input annotation file
    start_idx: int = 0
    end_idx: int = None     # set start_idx and end_idx if you only want to run on a subset
    output_fname: str = './outputs/WEB/results.jsonl'
    

if __name__ == '__main__':
    args, = HfArgumentParser(TestArguments).parse_args_into_dataclasses()
    print(args)

    if 'llava-onevision' in args.llm_pretrained.lower():
        model_type = 'llava_ov'
    elif 'internvl' in args.llm_pretrained.lower():
        model_type = 'internvl_2d5'
    elif 'openai_api' == args.llm_pretrained:
        model_type = 'openai_api'
    else:
        raise NotImplementedError
    baseline_model = load_model(model_type, args.llm_pretrained, args.attn_implementation)

    if os.path.exists(args.output_fname):
        tested_examples = [json.loads(line) for line in open(args.output_fname)]
        tested_questions = set([(e['question_id'], e['video_span'][0], e['video_span'][1]) for e in tested_examples])
    else:
        tested_questions = set()
    f_out = open(args.output_fname, 'a')
    test_data = json.load(open(args.test_fname))[args.start_idx: args.end_idx]

    for example_i, example in tqdm(enumerate(test_data), total=len(test_data)):
        try:
            if 'duration' in example:
                video_length_sec = example['duration']
            else:
               video_length_sec = get_video_length_sec(os.path.join(args.input_dir, example['video']))
        except:
            print(f"get video length sec error for {example['question_id']}, skipping")
            continue

        last_reply_end_time = example['answer'][-1]['reply_timespan'][1]
        previous_turns_output = []
        for start_sec in range(0, int(video_length_sec), args.video_chunk_sec):
            if start_sec > last_reply_end_time: break       # as replies after the last reply span will not count into the metrics
            end_sec = min(video_length_sec, start_sec + args.video_chunk_sec)
            if (example['question_id'], start_sec, end_sec) in tested_questions:
                print(f"question {example['question_id']} {start_sec} {end_sec} has been tested, skipping")
                continue

            original_question = example['conversation'][0]['content']
            additional_text_input = ""
            for input_turns in example['conversation']:
                if start_sec < input_turns['time'] <= end_sec:
                    additional_text_input += f"{input_turns['content']}\n"

            video_data = {
                'video_file': os.path.join(args.input_dir, example['video']),
                'start_sec': start_sec, 'end_sec': end_sec,
                'frame_resolution': args.frame_resolution, 'frame_fps': args.frame_fps
            }

            text_data = {
                'original_question': original_question,
                'additional_text_input': additional_text_input
            }

            if model_type in ['openai_api']:
                text_data['previous_turns_output'] = ' '.join(previous_turns_output)

            response_dict = inference(
                baseline_model=baseline_model,
                model_type=model_type, video_data=video_data, text_data=text_data,
                need_judge_answerable=args.need_judge_answerable, debug_print=example_i < 5)

            if model_type in ['openai_api']:
                previous_turns_output.append(response_dict['response'])

            res = {
                'video': example['video'], 'question_id': example['question_id'], 'video_span': [start_sec, end_sec],
                'answerable': response_dict['answerable'], 'model_response': response_dict['response'],
                'question': original_question
            }

            f_out.write(json.dumps(res) + '\n')
            f_out.flush()
    f_out.close()
