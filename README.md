# Mechanistic Analysis of Subject–Verb Agreement

Analyze subject–verb agreement in English using GPT-2 and BERT, with evaluation on BLiMP minimal-pair datasets. This project includes model evaluation, attention visualization, and activation patching to study layer-wise contributions.

## Features

- Evaluate GPT-2 on subject–verb agreement tasks  
- Compute **accuracy, precision, and recall**  
- Visualize BERT attention patterns using **BERTViz**  
- Perform **activation patching** to analyze layer importance  

## Installation

```bash
pip install transformer_lens bertviz transformers datasets sentencepiece einops torch
```

## Usage

```python
from transformer_lens import HookedTransformer
from transformers import BertTokenizer, BertModel

# Load GPT-2
model = HookedTransformer.from_pretrained("gpt2", device="cpu")

# Load BERT
bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased", output_attentions=True)
```
## Dataset

Uses BLiMP minimal-pair dataset for irregular plural subject–verb agreement. Contains sentence_good (correct) and sentence_bad (incorrect) sentences.


<img width="619" height="252" alt="image" src="https://github.com/user-attachments/assets/84fbb233-93ed-4056-9a50-12b3926c11f4" />

## Google Colab

You can run this project directly on Google Colab:  
[Open in Colab](https://colab.research.google.com/drive/134DVyCTzjzi0SR-KxxQfcD-182FzTmEc?usp=sharing)


## References

1. BLiMP Dataset
2. TransformerLens
3. BERTViz

