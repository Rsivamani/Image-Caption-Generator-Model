# Image-Caption-Generator-Model

### Project Overview
This project implements a state-of-the-art **Image Captioning system** by combining **Convolutional Neural Networks (CNN)** for visual understanding and **Long Short-Term Memory (LSTM)** networks for sequential language generation.

Given any photo, the model describes exactly what it sees — in fluent English!

### Understanding CNN (Convolutional Neural Networks)
CNNs are deep neural networks specifically designed to process grid-like data such as images. They automatically learn hierarchical features:
- Low-level: edges, textures, colors
- High-level: objects, shapes, scenes

In this project, we use the powerful **VGG16** model (pre-trained on ImageNet) as our **image feature extractor**. It converts any input image into a fixed 4096-dimensional feature vector that represents its visual content.

---

### What is LSTM?
**Long Short-Term Memory (LSTM)** is an advanced type of Recurrent Neural Network (RNN) designed to handle sequential data like text.

Unlike regular RNNs, LSTMs have memory cells and three intelligent gates:
- **Forget Gate** → Discards irrelevant information
- **Input Gate** → Decides what new info to store
- **Output Gate** → Controls what to output next

This allows LSTM to generate coherent, grammatically correct sentences — one word at a time.

---

### Dataset Used
- **Name:** Flickr8k  
- **Total Images:** 8,091 high-quality real-world photos  
- **Captions per Image:** 5 written descriptions  
- **Total Captions:** ~40,455  
- **Vocabulary Size (after preprocessing):** ~8,631 unique words  
- **Max Caption Length:** 35 words

---

---

### Step-by-Step Project Workflow

1. **Data Loading & Preprocessing**  
   Load 8091 images and their 5 captions each → clean text (lowercase, remove punctuation, add `<start>` & `<end>` tokens)

2. **Feature Extraction using VGG16**  
   Remove classification layer → extract 4096-dim feature vector per image → save in `features.pkl`

3. **Text Tokenization**  
   Build vocabulary → convert words to integers → pad sequences → save tokenizer

4. **Data Generator**  
   Custom Keras generator yields batches of:  
   `(image_feature, partial_caption)` → `next_word`

5. **Model Architecture (Keras Functional API)**
   - Input 1: Image features (4096,)
   - Input 2: Partial caption sequence (padded)
   - Embedding Layer → LSTM (256 units)
   - Merge image features with LSTM
   - Final Dense layer with softmax over 8,631 words
     <img width="711" height="607" alt="model_step" src="https://github.com/user-attachments/assets/d5695d16-c85a-4651-a646-e2b1848262cf" />


6. **Training**
   - 90% training (7,281 images), 10% validation
   - 25 epochs, batch size 64
   - Loss: Categorical Crossentropy
   - Optimizer: Adam

7. **Inference (Testing)**
   - Load trained model + tokenizer
   - Extract features from new image
   - Greedy decoding with repetition prevention
   - Generate clean, readable caption
---

### Key Features
- Real-time caption generation
- Prevents repetitive words (e.g., "dog dog dog")
- Clean, beginner-friendly, fully commented code
- Ready for deployment or portfolio showcase
---
### Output Sample
<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/d6e57567-9240-4c3b-80d5-309aa88dce6a" />

