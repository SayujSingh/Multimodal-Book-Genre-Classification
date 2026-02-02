PROJECT TITLE Multimodal Book Genre Classification

PROJECT OVERVIEW This project implements a multimodal deep learning system designed to classify book genres by processing two distinct data sources: Book Cover Images and Textual Descriptions. The architecture uses a Late Fusion strategy to synthesize visual aesthetics and semantic context, enabling accurate predictions in a multi-label environment where a single book may belong to several genres simultaneously.

MAJOR TECHNICAL OUTCOMES

Model Performance The model was trained for 20 epochs on an NVIDIA GPU using the AdamW optimizer. The results demonstrate a high degree of learning efficiency:

Peak Micro-F1 Score: 0.3803 

Final Training Loss: 0.0878 

Final Validation Loss: 0.1246 

Success: The training loss dropped significantly from 0.3366 at Epoch 1 to 0.0878 by Epoch 20.

Architecture and Fusion Strategy

Visual Branch: A ResNet-50 model extracts high-level features from book covers.

Text Branch: A DistilBERT model extracts semantic features from book descriptions.

Fusion: These features are concatenated into a unified embedding for final classification.

Regularization: Dropout techniques were applied to prevent the model from over-relying on a single modality.

Key Implementation Details

The system was implemented using the PyTorch framework.

Images were resized to 224 by 224 pixels and normalized.

Text was tokenized with a maximum sequence length of 256 tokens.

The training used BCEWithLogitsLoss to manage multi-label genre predictions.

HOW TO USE FOR INFERENCE The final model is saved as best_model_finetuned.pth.

Environment: Ensure torch, transformers, and PIL are installed.

Input: Provide a book cover image and its textual description.

Run: Load the weights into the MultimodalClassifier class.

Output: Apply a probability threshold of 0.3 to determine the final predicted genres.

GITHUB REPOSITORY CONTENTS

README.md: Project overview and technical outcomes.

main.py: Training and evaluation script.

best_model_finetuned.pth: The trained model weights.

training.log: Detailed history of the training process.