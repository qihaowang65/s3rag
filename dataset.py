import torch
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import argparse
from transformers import DPRContextEncoder, DPRContextEncoderTokenizer, DPRQuestionEncoder, DPRQuestionEncoderTokenizer
import spacy
from torch.utils.data import TensorDataset, random_split
import json
from pathlib import Path
import subprocess




parser = argparse.ArgumentParser()
parser.add_argument('-i','--input', type = str, help='Input Json File', required=True)
parser.add_argument('-t','--text', type = str, help = 'Context File', required=True)
parser.add_argument('-o','--output', type =str, help='Output Folder', required=True)
args = vars(parser.parse_args())

filename = args['input']
output_folder = args['output']
contextfile = args['text']
with open(filename,'r', encoding = 'utf-8') as json_file:
    data = json.load(json_file)

all_questions = []
answers = []
gt = []
for i in range(len(data)):
    ret = []
    current = data[i]
    if 'answer' not in current:
        continue
    if current['answer'] is None:
        continue
    gt.append(current['gt_indices'])
    all_questions.append(current['question'])
    answers.append(current['answer'])

with open(contextfile, 'r', encoding='utf-8') as fp:
    lines = fp.readlines()

Path(output_folder).mkdir(parents=True, exist_ok=True)

class RAGQADataset(Dataset):
    def __init__(
        self,
        questions,
        question_token,
        question_mask,
        positive_masks,
        q_embedding,
        answer
    ):
        self.questions = questions
        self.question_token = question_token
        self.question_mask = question_mask
        self.positive_masks = positive_masks
        self.q_embedding = q_embedding
        self.answer = answer

    def __len__(self):
        return self.question_token.size(0)

    def __getitem__(self, idx):
        return (
            self.questions[idx],
            self.question_token[idx],
            self.question_mask[idx],
            self.positive_masks[idx],
            self.q_embedding[idx],
            self.answer[idx]
        )

device = 'cuda'
#Graph Construction
NER = spacy.load("en_core_web_sm")
edges = []
for i in range(len(lines)-1):
    edges.append([i,i+1])

entity_to_node = {}
for i in range(len(lines)):
    text1 = NER(lines[i])
    for word in text1.ents:
        entity = word.text
        if entity in entity_to_node:
            entity_to_node[entity].append(i)
        else:
            entity_to_node[entity] = [i]

for entity in entity_to_node:
    current = set(entity_to_node[entity])
    for each1 in current:
        for each2 in current:
            if each1 < each2:
                edges.append((each1,each2))
                
edges = torch.tensor(edges).T
#End of Graph Construction
tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-multiset-base")
model = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-multiset-base")
model.to(device)
batch_size = 64
all_embeddings = []

text_embeddings = tokenizer(
    lines,
    padding='max_length',
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

text_inputs = text_embeddings['input_ids']
text_mask = text_embeddings['attention_mask']

for i in range(0, len(lines), batch_size):
    batch_texts = lines[i:i + batch_size]
    inputs = tokenizer(batch_texts, return_tensors="pt", padding='max_length', truncation=True,max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.pooler_output  
        all_embeddings.append(embeddings.cpu())  

final_embeddings = torch.cat(all_embeddings, dim=0)
data = {
    'edges': edges,
    'features': final_embeddings,
    'text_embedding': text_inputs,
    'text_mask': text_mask
}

torch.save(data, os.path.join(output_folder,"GraphText.pt"))

positive_masks = torch.zeros((len(all_questions), len(final_embeddings)), dtype=torch.bool)
for i in range(len(gt)):
    for each in gt[i]:
        positive_masks[i][each] = True

tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
    "facebook/dpr-question_encoder-multiset-base"
)

all_embeddings = tokenizer(
    all_questions,
    padding='max_length',
    truncation=True,
    max_length=512,
    return_tensors="pt"
)
question_embedding = all_embeddings['input_ids']
question_mask = all_embeddings['attention_mask']

decoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-multiset-base")
tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-multiset-base")
decoder.to(device)

batch_size = 64
p_encoding = []

for i in range(0, len(all_questions), batch_size):
    batch_texts = all_questions[i:i + batch_size]


    inputs = tokenizer(batch_texts, return_tensors="pt", padding='max_length', truncation=True,max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = decoder(**inputs)
        embeddings = outputs.pooler_output  
        p_encoding.append(embeddings.cpu())  

p_embedding = torch.cat(p_encoding, dim=0)
full_dataset = RAGQADataset(all_questions,question_embedding, question_mask, positive_masks,p_embedding,answers)
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size

train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
torch.save(train_dataset, os.path.join(output_folder,'train_dataset.pt') )
torch.save(test_dataset, os.path.join(output_folder,'test_dataset.pt'))
subprocess.run(["cp", contextfile, os.path.join(output_folder,Path(contextfile).name)])
