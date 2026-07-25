import json
import tqdm
import os
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def plot_rougeL_distribution(infile, save_folder):
    with open(infile) as f:
        content = json.load(f)
    
    rougeL_scores = []

    mean_bleu_2_score = content[-1]['mean_bleu_2_score']
    mean_bleu_4_score = content[-1]['mean_bleu_4_score']
    mean_bert_score = content[-1]['mean_bert_score']
    mean_meteor_score = content[-1]['mean_meteor_score']
    mean_rouge1_score = content[-1]['mean_rouge1_score']
    mean_rouge2_score = content[-1]['mean_rouge2_score']
    mean_rougeL_score = content[-1]['mean_rougeL_score']

    for item in tqdm.tqdm(content[:-1]):
        rougeL = item['rougeL']
        rougeL_scores.append(rougeL)

    rouge_scores = [float(score) for score in rougeL_scores]
    rouge_scores.sort()

    interval_size = (max(rouge_scores) - min(rouge_scores)) / 5
    intervals = [
        (min(rouge_scores), min(rouge_scores) + interval_size),
        (min(rouge_scores) + interval_size, min(rouge_scores) + 2 * interval_size),
        (min(rouge_scores) + 2 * interval_size, min(rouge_scores) + 3 * interval_size),
        (min(rouge_scores) + 3 * interval_size, min(rouge_scores) + 4 * interval_size),
        (min(rouge_scores) + 4 * interval_size, max(rouge_scores))
    ]
    score_counts = {interval: 0 for interval in intervals}
    for score in rouge_scores:
        for i, interval in enumerate(intervals):
            if interval[0] <= score <= interval[1]:
                score_counts[interval] += 1
                break

    total_scores = len(rouge_scores)
    for interval in score_counts:
        score_counts[interval] = (score_counts[interval] / total_scores) * 100

    plt.figure(figsize=(7, 7))
    title = os.path.splitext(os.path.basename(infile))[0]
    plt.title(f'Rouge-L Score Distribution\n{title}', loc='center', fontsize=8)
    plt.text(0.04, 0.10, f'mean_bleu-2: {mean_bleu_2_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.04, 0.07, f'mean_bleu-4: {mean_bleu_4_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.04, 0.04, f'mean_meteor: {mean_meteor_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.04, 0.01, f'mean_bertscore: {mean_bert_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.70, 0.07, f'mean_rouge-1: {mean_rouge1_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.70, 0.04, f'mean_rouge-2: {mean_rouge2_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.text(0.70, 0.01, f'mean_rouge-L: {mean_rougeL_score:.4f}', ha='left', va='bottom', transform=plt.gcf().transFigure)
    plt.pie(score_counts.values(), labels=[f"{interval[0]:.2f}-{interval[1]:.2f}" for interval in intervals], autopct='%1.1f%%', startangle=90, shadow=True)
    
    save_subfolder = os.path.dirname(infile).split('/')[-1]
    os.makedirs(os.path.join(save_folder, save_subfolder), exist_ok=True)
    outfig = os.path.splitext(os.path.basename(infile))[0] + '.png'
    save_fig = os.path.join(save_folder, save_subfolder, outfig)
    print(f'Piechart saved to: {save_fig}')
    plt.savefig(save_fig)
    plt.close()

# 如果需要直接执行脚本时调用的代码可以放在下面的部分
if __name__ == "__main__":
    import argparse
    argParser = argparse.ArgumentParser()
    argParser.add_argument("--infile", help="path to the input file", required=True)
    argParser.add_argument("--save_folder", default='./results_scores', help="path to save the output figure")
    args = argParser.parse_args()

    plot_rougeL_distribution(args.infile, args.save_folder)