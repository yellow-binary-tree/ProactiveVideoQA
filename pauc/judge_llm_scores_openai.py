import argparse, json, os
import numpy as np


def load_model_preds(pred_fname):
    res_dict = dict()
    for line in open(pred_fname):
        example = json.loads(line)
        res_dict[example['question_id']] = [(e['time'], e['content']) for e in example['model_response_list'] if e.get('role', 'assistant') == 'assistant']
        # model_response_list may contain user input in some cases
    return res_dict


def create_openai_batch_input(pred_fname, gold_fname, output_fname, n_examples, openai_model):
    instruction = (
        "You are an evaluator for a video question answering system. Your task is to rate the whether the predicted answer covers the key points of the ground truth answer. Use the following scale to assign a score:\n"
        "- 3: Mostly covered; the predicted answer covers all key information in the ground truth answer, though it may have minor inaccuracies or rephrases.\n"
        "- 2: Partially covered; the predicted answer has some correct information, but also contains significant inaccuracies or missing key points.\n"
        "- 1: Incorrect; the predicted answer may be related to the ground truth answer, but most of the information is missing, or the predicted answer is not relevant to the question or in very poor quality."

        "Output the score only, do not add more explanations."
    )

    pred_data_dict = load_model_preds(pred_fname)
    gold_data_dict = json.load(open(gold_fname))
    gold_data_dict = {e['question_id']: e for e in gold_data_dict}
    os.makedirs(os.path.dirname(output_fname), exist_ok=True)

    added_examples = 0
    result_list = []
    for question_id, pred_data in pred_data_dict.items():
        if question_id not in gold_data_dict: continue
        gold_data = gold_data_dict[question_id]
        for turn_i, answer_turn in enumerate(gold_data['answer']):
            # find all pred sents in this ground truth answer span
            all_pred_sents = [(time, pred_sent) for time, pred_sent in pred_data \
                              if answer_turn['reply_timespan'][0] <= time <= answer_turn['reply_timespan'][1]]
            added_pred_sents = []
            for time, pred_sent in all_pred_sents:
                if pred_sent in added_pred_sents: continue
                added_pred_sents.append(pred_sent)
                model_input = (
                    f"Question: {gold_data['conversation'][0]['content']}\n"
                    f"Ground Truth Answer: {answer_turn['content']}\n"
                    f"Predicted Answer: {' '.join(added_pred_sents)}"
                )
                conversation = [
                    {'role': 'system', 'content': instruction},
                    {'role': 'user', 'content': model_input},
                ]
                custom_id = f"{gold_data['question_id']}={turn_i}={time}"
                output_example = {
                    "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions",
                    "body": {"model": openai_model, "messages": conversation}
                }
                result_list.append(output_example)

        added_examples += 1
        if added_examples == n_examples: break

    with open(output_fname, 'w', encoding='utf-8') as f_out:
        for example in result_list:
            f_out.write(json.dumps(example, ensure_ascii=False) + '\n')


def process_openai_batch_output(pred_fname, gold_fname, input_fname, output_fname, n_examples=-1):
    gold_data_list = json.load(open(gold_fname))
    gold_data_dict = {example['question_id']: example for example in gold_data_list}
    output_dict = dict()

    pred_data_list = [json.loads(line) for line in open(pred_fname)]
    pred_data_dict = dict()
    for example in pred_data_list:
        pred_data_dict[example['question_id']] = [(e['time'], e['content']) for e in example['model_response_list'] if e.get('role', 'assistant') == 'assistant']

    for line in open(input_fname):
        example = json.loads(line)
        splits = example['custom_id'].split('=')
        question_id, turn_id, pred_time = '='.join(splits[:-2]), int(splits[-2]), float(splits[-1])
        if question_id not in output_dict:
            gold_data = gold_data_dict[question_id]
            for answer_i, answer in enumerate(gold_data['answer']):
                gold_start_time, gold_end_time = answer['reply_timespan'][0], answer['reply_timespan'][1]
                answer['preds'] = [(time, sent) for time, sent in pred_data_dict[question_id] if gold_start_time <= time <= gold_end_time]
                answer['judge_scores'] = dict()
            output_dict[question_id] = gold_data
        gold_turn = output_dict[question_id]['answer'][turn_id]
        openai_judge_output = example['response']['body']['choices'][0]['message']['content']
        # NOTE: LLM output scores are in {1, 2, 3}, but when calculating PAUC area under curve we should use y \in {0, 1, 2}
        if openai_judge_output[0] in '012345':
            openai_judge_score = int(openai_judge_output[0]) - 1
        else:
            openai_judge_score = None

        if openai_judge_score is not None:
            if gold_turn['reply_timespan'][0] <= pred_time <= gold_turn['reply_timespan'][1]:
                gold_turn['judge_scores'][pred_time] = openai_judge_score

    for example in pred_data_list:
        question_id = example['question_id']
        output_example = output_dict.get(question_id, None)
        if output_example is None:
            # the model has no predictons in this ground truth reply span.
            gold_example = gold_data_dict[question_id]
            for answer in gold_example['answer']:
                answer['judge_scores'] = dict()
                answer['preds'] = list()
            output_dict[question_id] = gold_example
            continue

        # if there are some replies after related_timespan but in reply_timespan, and the score of these replies are lower than the last one in related_timespan,
        # remove the last turn, as this is possiblely from the second turn.
        for answer in output_example['answer']:
            if len(answer['judge_scores']) <= 1: continue
            judge_score_items = sorted(answer['judge_scores'].items(), key=lambda x: x[0])
            last_score_in_related_timespan = 0
            for time, score in judge_score_items:
                if time <= answer['related_timespan'][1]:
                    last_score_in_related_timespan = score
                elif score < last_score_in_related_timespan:
                    del answer['judge_scores'][time]

    with open(output_fname, 'w', encoding='utf-8') as f_out:
        json.dump(list(output_dict.values()), f_out, ensure_ascii=False, indent=2)


def stat_metric(input_fname, omega=0.5, max_score=2, start_score=0.5):
    pred_data = json.load(open(input_fname))
    auc_list = list()
    for example in pred_data:
        for turn in example['answer']:
            if not len(turn['judge_scores']):
                # if there is no pred reply, use start_score / max_score directly
                auc_list.append(start_score / max_score)
                continue

            points = [[float(key) - turn['reply_timespan'][0], val] for key, val in turn['judge_scores'].items()]
            max_x, max_y = turn['reply_timespan'][1] - turn['reply_timespan'][0], max_score
            auc_list.append(area_under_line_ratio(points, max_x, max_y, omega, start_score))
    return {'mean_auc': np.mean(auc_list), 'num_videos': len(pred_data), 'num_turns': len(auc_list)}


def area_under_line_ratio(points, max_x, max_y, omega=0.5, start_score=0.5):
    """
    Calculate the area enclosed between the polyline formed by the coordinate points and the x-axis.
    Note that adjacent points are not connected by a diagonal line. Instead, at the x-coordinate of the subsequent point (x_2), the y-value abruptly increases to y_2.

    :param points: A list containing (x, y) tuples, e.g., [(x1, y1), (x2, y2), ...]
    :return: The area (float)
    """
    if not len(points): return 0
    points = sorted(points, key=lambda p: p[0])

    # ----- ADJUSTING THE IMPORTANCE OF TIMELINESS -----
    # Yet, an answer generated near the end of the span may still have its value.  
    # If this hyperparameter is 0, the x-axis remains unmodified—this is a scenario where timeliness is more important than correctness.  
    # If this hyperparameter is 1, all points on the x-axis are shifted to 1—this is a scenario where correctness is more important than timeliness.
    points = [(x * (1 - omega), y) for x, y in points]
    points.append([max_x, points[-1][1]])
    prev_y, prev_x, area = start_score, 0, 0  
    max_area = max_x * max_y
    for i in range(len(points)):
        x1, y1 = points[i]
        area += (x1 - prev_x) * prev_y
        prev_x, prev_y = x1, y1
    return area / max_area


def openai_send_batch(batch_input_fname, description="debug"):
    from openai import OpenAI
    client = OpenAI()
    batch_input_file = client.files.create(file=open(batch_input_fname, "rb"), purpose="batch")
    batch_input_file_id = batch_input_file.id
    batch_metadata = client.batches.create(
        input_file_id=batch_input_file_id, 
        endpoint="/v1/chat/completions", completion_window="24h", 
        metadata={"description": description})
    print(batch_input_fname)
    print(batch_metadata)


def openai_get_batch(output_file_id, output_fname):
    from openai import OpenAI
    client = OpenAI()
    if output_file_id is not None:
        file_response = client.files.content(output_file_id)
        print(f'saving result file {output_file_id} to {output_fname}')
        os.makedirs(os.path.dirname(output_fname), exist_ok=True)
        with open(output_fname, 'w') as f_out:
            f_out.write(file_response.text)
    else:
        print('output_file_id is None, batch not completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--func', type=str)
    parser.add_argument('--input_fname', type=str)
    parser.add_argument('--pred_fname', type=str)
    parser.add_argument('--gold_fname', type=str)
    parser.add_argument('--output_fname', type=str)
    parser.add_argument('--n_examples', type=int, default=-1)
    parser.add_argument('--openai_model', type=str, default='gpt-4.1')
    parser.add_argument('--max_scores', type=int, default=3)
    
    parser.add_argument('--description', type=str)
    parser.add_argument('--file_id', type=str)
    args = parser.parse_args()
    print(args)

    if args.func == 'batch_input':
        create_openai_batch_input(args.pred_fname, args.gold_fname, args.output_fname, args.n_examples, args.openai_model, args.max_scores)
    elif args.func == 'batch_output':
        process_openai_batch_output(args.pred_fname, args.gold_fname, args.input_fname, args.output_fname, args.n_examples)

    elif args.func == 'stat_metric':
        print(f"NOTE: max_score={args.max_scores}, so the largest y-axis is {args.max_scores-1}")
        for omega in [0, 0.5, 1]:
            res = stat_metric(args.input_fname, omega=omega, max_score=args.max_scores-1)
            print(round(res['mean_auc'] * 100, 1), end=' & ')
        print('num_examples:', res['num_videos'])
        print()

    elif args.func == 'send_batch':
        openai_send_batch(batch_input_fname=args.input_fname, description=args.description)
    elif args.func == 'get_batch':
        openai_get_batch(output_file_id=args.file_id, output_fname=args.output_fname)

    elif args.func == 'check_batch':
        from openai import OpenAI
        from datetime import datetime
        client = OpenAI()
        for task in client.batches.list(limit=20).data:
            if task.metadata is not None:
                print(task.id, datetime.fromtimestamp(task.created_at), task.metadata.get('description', ''),
                      task.status, f"{task.request_counts.completed} / {task.request_counts.total}",
                      task.output_file_id, end='\n\n')
            else:
                print(task.id, datetime.fromtimestamp(task.created_at), '',
                      task.status, f"{task.request_counts.completed} / {task.request_counts.total}",
                      task.output_file_id, end='\n\n')
    else:
        raise NotImplementedError
