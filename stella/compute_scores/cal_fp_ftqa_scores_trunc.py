import os
import json
import tqdm
import argparse
import evaluate
from numpy import mean
# from metrics.bleu.bleu import Bleu
# from metrics.bertscore.bertscore import BERTScore
# from metrics.meteor.meteor import Meteor
# from metrics.rouge.rouge import Rouge
from plot_piechart import plot_rougeL_distribution
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

def load_metrics():
    """Load evaluation metrics."""
    bleu = evaluate.load("./stella/compute_scores/metrics/bleu")
    print('BLEU loaded!')
    bertscore = evaluate.load("./stella/compute_scores/metrics/bertscore")
    print('BERTScore loaded!')
    meteor = evaluate.load('./stella/compute_scores/metrics/meteor')
    print('METEOR loaded!')
    rouge = evaluate.load("./stella/compute_scores/metrics/rouge")
    print('ROUGE loaded!')
    return bleu, bertscore, meteor, rouge

def compute_scores(item, bleu, bertscore, meteor, rouge):
    """Compute BLEU, BERTScore, METEOR, and ROUGE scores for a given item."""
    pre_list = [item["predict_answer"]]
    target_list = [item["target_answer"]]
    tar_len = len(target_list[0])
    
    bleu_score_2 = bleu.compute(predictions=[p[:tar_len] for p in pre_list], references=target_list, max_order=2)["bleu"]
    bleu_score_4 = bleu.compute(predictions=[p[:tar_len] for p in pre_list], references=target_list, max_order=4)["bleu"]
    
    try:
        bert_scores = bertscore.compute(predictions=[p[:tar_len] for p in pre_list], references=target_list, model_type=args.bertscore_model, num_layers=24)
        bert_score_f1 = bert_scores["f1"]
    except Exception as e:
        print(f'Error computing BERTScore: {e}')
        bert_score_f1 = None

    meteor_score = meteor.compute(predictions=[p[:tar_len] for p in pre_list], references=target_list, gamma=0)["meteor"]
    rouge_scores = rouge.compute(predictions=[p[:tar_len] for p in pre_list], references=target_list)
    
    return bleu_score_2, bleu_score_4, bert_score_f1, meteor_score, rouge_scores

def process_items(content, bleu, bertscore, meteor, rouge):
    """Process each item in the content and compute scores."""
    result = []
    bleu_2_scores, bleu_4_scores = [], []
    bert_scores, meteor_scores = [], []
    rouge_1_scores, rouge_2_scores, rouge_L_scores = [], [], []
    predict_none_count, bert_score_none_count = 0, 0
    
    for item in tqdm.tqdm(content):
        if not item.get("predict_answer"):
            predict_none_count += 1
            continue
        
        bleu_2, bleu_4, bert_score, meteor_score, rouge_scores = compute_scores(item, bleu, bertscore, meteor, rouge)
        
        bleu_2_scores.append(bleu_2)
        bleu_4_scores.append(bleu_4)
        if bert_score is not None:
            bert_scores.append(bert_score)
        else:
            bert_score_none_count += 1
        
        meteor_scores.append(meteor_score)
        rouge_1_scores.append(rouge_scores['rouge1'])
        rouge_2_scores.append(rouge_scores['rouge2'])
        rouge_L_scores.append(rouge_scores['rougeL'])
        
        item.update({
            "bleu-2": bleu_2,
            "bleu-4": bleu_4,
            "bert_score-f1": bert_score,
            "meteor_score": meteor_score,
            "rouge1": rouge_scores['rouge1'],
            "rouge2": rouge_scores['rouge2'],
            "rougeL": rouge_scores['rougeL']
        })
        result.append(item)

        if len(result) + predict_none_count == len(content):
            mean_score_dict = {
                "mean_bleu_2_score": round(mean(bleu_2_scores), 4),
                "mean_bleu_4_score": round(mean(bleu_4_scores), 4),
                "mean_bert_score": round(mean(bert_scores), 4) if bert_scores else 'None',
                "mean_meteor_score": round(mean(meteor_scores), 4),
                "mean_rouge1_score": round(mean(rouge_1_scores), 4),
                "mean_rouge2_score": round(mean(rouge_2_scores), 4),
                "mean_rougeL_score": round(mean(rouge_L_scores), 4),
                "bert_score_none_count": bert_score_none_count
            }
            result.append(mean_score_dict)

        if (len(result) + predict_none_count) % 100 == 0 or (len(result) + predict_none_count) == len(content):
            with open(save_file, "w") as outfile:
                json.dump(result, outfile, indent=2)

    return mean_score_dict

if __name__ == "__main__":
    argParser = argparse.ArgumentParser()
    argParser.add_argument("--infile", help="Path to the input file", required=True)
    argParser.add_argument("--save_folder", default='./results_scores', help="Path to save the results")
    argParser.add_argument("--bertscore_model", default='/share/project/linwenjun/model/biobert-large-cased-v1.1', help="model name or path for BERTScore")
    args = argParser.parse_args()

    bleu, bertscore, meteor, rouge = load_metrics()
    
    infile = args.infile
    with open(infile) as f:
        content = json.load(f)
    
    save_subfolder = os.path.dirname(infile).split('/')[-1]
    outfile = 'Scores-' + os.path.splitext(os.path.basename(infile))[0] + '-trunc.json'
    os.makedirs(os.path.join(args.save_folder, save_subfolder), exist_ok=True)
    save_file = os.path.join(args.save_folder, save_subfolder, outfile)
    print(f'Score results saved to: {save_file}')
    
    mean_score_dict = process_items(content, bleu, bertscore, meteor, rouge)

    for key, value in mean_score_dict.items():
        print(f'{key}: {value}')
    
    plot_rougeL_distribution(save_file, args.save_folder)