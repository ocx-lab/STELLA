import os
import json
import argparse
from collections import defaultdict

def calculate_accuracy(json_file):

    with open(json_file, 'r') as f:
        data = json.load(f)

    answers = defaultdict(list)

    for item in data:
        struc_id = item["struc_id"]
        is_correct = item["target_answer"] == item["predict_answer"]
        answers[struc_id].append(is_correct)

    total_proteins = len(answers)
    correct_proteins = sum(all(answers) for answers in answers.values())

    accuracy = correct_proteins / total_proteins
    return correct_proteins, total_proteins, accuracy

if __name__ == "__main__":

    argParser = argparse.ArgumentParser()
    argParser.add_argument("--infile", help="Path to the input JSON file", required=True)
    args = argParser.parse_args()

    correct_count, total_items, accuracy = calculate_accuracy(args.infile)
    
    print("MCQA_4x:")
    print(f"Total Items: {total_items}")
    print(f"Correct Answers: {correct_count}")
    print(f"Accuracy: {accuracy:.4f}")
    
    
import json
import os
import argparse

def calculate_accuracy(json_file):

    with open(json_file, 'r') as file:
        data = json.load(file)
    
    total_items = len(data)
    correct_count = sum(1 for item in data if item["predict_answer"] == item["target_answer"])
    
    accuracy = correct_count / total_items if total_items > 0 else 0

    return correct_count, total_items, accuracy

if __name__ == "__main__":

    argParser = argparse.ArgumentParser()
    argParser.add_argument("--infile", help="Path to the input JSON file", required=True)
    args = argParser.parse_args()

    correct_count, total_items, accuracy = calculate_accuracy(args.infile)
    
    print("MCQA_1X:")
    print(f"Total Items: {total_items}")
    print(f"Correct Answers: {correct_count}")
    print(f"Accuracy: {accuracy:.4f}")