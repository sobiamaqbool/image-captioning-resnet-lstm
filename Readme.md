# Image Caption Generation Using ResNet18 and LSTM

A deep learning-based image captioning system that generates
natural language descriptions of images using a pretrained
ResNet18 encoder and an LSTM decoder implemented in PyTorch.

## Project Overview

Image captioning is a multimodal learning task that combines
computer vision and natural language processing to generate
textual descriptions of visual content.

This project implements an encoder-decoder architecture trained
on the Flickr8k dataset. The encoder extracts visual features
from images, while the decoder generates captions sequentially.

## Key Features

- Pretrained ResNet18 for visual feature extraction.
- LSTM-based caption generation.
- Custom vocabulary construction.
- Caption tokenization using NLTK.
- Variable-length sequence padding.
- Packed sequence processing.
- GPU-accelerated training with CUDA when available.
- Model checkpoint saving and loading.
- Greedy decoding for caption generation.
- Image and generated caption visualization.

## System Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[Pretrained ResNet18]
    C --> D[Visual Feature Extraction]
    D --> E[Linear Feature Projection]
    E --> F[LSTM Decoder]
    F --> G[Word Prediction]
    G --> H[Generated Caption]
```

## Dataset

The model uses the Flickr8k dataset, which contains approximately
8,000 images with five human-annotated captions per image.

The training notebook uses the dataset's predefined training
image list.

### Data Preprocessing

- RGB image conversion.
- Image resizing to 224 x 224 pixels.
- Image tensor normalization.
- Lowercase caption conversion.
- NLTK-based word tokenization.
- Vocabulary construction using a minimum frequency of five.
- Sequence truncation and padding.
- Special tokens for sequence boundaries and unknown words.

## Model Architecture

### Encoder

A pretrained ResNet18 network extracts visual features from
input images.

The original classification layer is replaced by a trainable
linear projection that maps visual features into a
256-dimensional embedding space.

### Decoder

The decoder consists of:

- Word embedding layer.
- LSTM recurrent neural network.
- Image-conditioned hidden and cell states.
- Fully connected vocabulary prediction layer.

Captions are generated autoregressively using greedy decoding.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Encoder | ResNet18 |
| Decoder | LSTM |
| Image size | 224 x 224 |
| Embedding size | 256 |
| Hidden size | 512 |
| Maximum training sequence length | 20 |
| Batch size | 32 |
| Epochs | 20 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Cross-entropy |

## Training Results

The original training run completed 20 epochs.

| Epoch | Training Loss |
|------:|--------------:|
| 1 | 3.3817 |
| 5 | 2.1231 |
| 10 | 1.4993 |
| 15 | 1.1360 |
| 20 | 0.9313 |

The training loss decreased by approximately 72.5% during
optimization.

These results represent training loss rather than independent
test-set captioning performance.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| PyTorch | Model development and training |
| Torchvision | ResNet18 and image transformations |
| NLTK | Caption tokenization |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Matplotlib | Visualization |
| tqdm | Training progress monitoring |
| Google Colab | Development environment |

## Repository Structure

```text
image-captioning-resnet-lstm/
├── Main.ipynb
└── Readme.md
```

- Main.ipynb: Complete notebook containing data preprocessing,
  model architecture, training, checkpoint loading and
  caption generation.
- Readme.md: Project documentation.

## Installation

Clone the repository:

```bash
git clone https://github.com/sobiamaqbool/image-captioning-resnet-lstm.git
cd image-captioning-resnet-lstm
```

Install dependencies:

```bash
pip install torch torchvision nltk numpy pillow matplotlib tqdm jupyter
```

## Dataset Preparation

Download the Flickr8k image and caption dataset.

Update the following variables in the notebook according to
your dataset location:

- IMAGE_DIR
- CAPTION_FILE
- TRAIN_IMAGES_FILE

## Usage

Open Main.ipynb using Google Colab or Jupyter Notebook.

For local execution, remove the Google Drive mounting cell
and replace the Colab-specific file paths.

Run the notebook cells to:

1. Prepare the vocabulary and dataset.
2. Initialize the encoder and decoder.
3. Train the captioning model.
4. Save the trained model as caption.pth.
5. Load the trained checkpoint.
6. Generate a caption for an input image.
7. Display the image with its generated caption.

## Limitations

- The current architecture uses global image features.
- No explicit visual attention mechanism is implemented.
- Greedy decoding may produce repetitive or generic captions.
- Independent validation and test metrics are not reported.
- The trained model checkpoint is not included in the repository.

## Future Improvements

- Attention-based caption generation.
- Beam search decoding.
- BLEU, METEOR and CIDEr evaluation.
- Validation loss monitoring and early stopping.
- Transformer-based captioning architectures.
- Interactive image captioning interface.
- Improved reproducibility and modular code organization.

## Learning Outcomes

- Multimodal deep learning.
- Transfer learning using pretrained CNNs.
- Recurrent neural networks and sequence modeling.
- Vocabulary construction and text preprocessing.
- Encoder-decoder architectures.
- Autoregressive text generation.
- PyTorch model training and inference.
