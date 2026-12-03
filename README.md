# Domain-Adapted Text-to-Speech (TTS) Fine-Tuning & Inference Optimization

Fine-tuning **Coqui TTS** models for domain-specific pronunciation—covering **technical English** terms (such as `"API"`, `"CUDA"`, and `"OAuth"`) and **Hindi** speech synthesis—alongside **PyTorch post-training quantization and pruning** for faster CPU inference[cite: 1, 2, 3, 4].

## Project Overview

Standard pre-trained TTS models often struggle with technical jargon, acronyms, and regional phonetics or prosody[cite: 1, 2, 3]. This project builds and evaluates two fine-tuned Coqui TTS pipelines and optimizes inference efficiency for lightweight environments:

1. **Technical English TTS:** Combines general-purpose speech data (such as LJSpeech) with curated technical sentences and phonetic adjustments for terms like `"API"`, `"CUDA"`, and `"OAuth"`[cite: 1, 2, 3].
2. **Hindi Regional TTS:** Fine-tuned on native-speaker speech samples from Mozilla Common Voice with attention to regional phonemes, stress patterns, and prosody[cite: 2, 3].
3. **Inference Optimization (Bonus):** Applies PyTorch post-training quantization and model pruning to reduce model footprint and speed up CPU inference while preserving audio quality[cite: 4, 5].

## Key Results

| Task / Variant | Key Metric / Evaluation | Inference Speed |
| :--- | :--- | :--- |
| **Task 1: Technical English TTS** | **4.3 / 5** MOS (pronunciation clarity & naturalness); improved accuracy on terms like `"API"` and `"CUDA"`[cite: 3] | **0.9s** per sentence[cite: 3] |
| **Task 2: Hindi TTS** | **4.5 / 5** MOS (naturalness & intelligibility); strong phoneme & prosody alignment[cite: 3] | **~1.0s** per sentence[cite: 3] |
| **Quantization (PyTorch PTQ)** | **40%** model size reduction; **4.2 / 5** MOS[cite: 4] | **25%** faster on CPU[cite: 4] |
| **Pruning** | Parameter reduction with minimal audio quality drop (**4.1 / 5** MOS)[cite: 4, 5] | Further CPU speedup[cite: 4] |

## Training & Methodology Highlights

* **Base Framework:** Coqui TTS (`idiap/coqui-ai-TTS`) for multi-speaker flexibility and phonetic control[cite: 1, 2].
* **Dataset Curation:** Mixed LJSpeech with technical blog/interview sentences for English jargon; sourced native Hindi speech from Mozilla Common Voice[cite: 2].
* **Training Setup:** Fine-tuned with cross-validation and hyperparameter tuning (including batch size `32` and learning rate `1e-4` for the English technical model) to balance domain adaptation and generalization[cite: 2, 3].
























Steps to Run the Code:

1. Clone the repository: Start by downloading the project files from the repository using the GitHub clone option.
  
2. Set up a virtual environment: Create a virtual environment to isolate the project dependencies, then activate the environment.

3. Install dependencies: Use the requirements file provided in the repository to install all necessary Python libraries and packages.

4. Prepare the dataset: Ensure that the required dataset (audio files and transcripts) is placed in the appropriate folder as instructed in the repository’s README.

5. Run the fine-tuning scripts: Execute the scripts for fine-tuning the English and regional language models.

6. Run inference: After the models are trained, test them by running the inference script to generate audio from text.
