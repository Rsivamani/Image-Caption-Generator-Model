
# ====================== 1. IMPORT LIBRARIES ======================
import os
import pickle
import numpy as np
from tqdm import tqdm  # Progress bar (nice visual feedback)

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add

# ====================== 2. PATHS SETUP ======================
# CHANGE THESE PATHS ACCORDING TO YOUR SYSTEM!
BASE_DIR = r"D:\2.AI Learning\3.NLP\3.Image_caption_generator\flickr8k"        # Folder containing Images/ and captions.txt
WORKING_DIR = r"D:\2.AI Learning\3.NLP\3.Image_caption_generator"              # Where we'll save model, features, tokenizer

# ====================== 3. EXTRACT IMAGE FEATURES USING VGG16 ======================
# We use pre-trained VGG16 (without the final classification layer) to extract features from images

print("Loading VGG16 model...")
model_vgg = VGG16()  # Loads VGG16 with ImageNet weights
# Remove the last layer (which predicts 1000 classes), we only want features
model_vgg = Model(inputs=model_vgg.inputs, outputs=model_vgg.layers[-2].output)

print("VGG16 feature extractor ready!")
# model_vgg.summary()  # Uncomment if you want to see model structure

# Dictionary to store features: {image_id: feature_vector}
features = {}

# Path to images folder
image_directory = os.path.join(BASE_DIR, 'Images')



for img_name in tqdm(os.listdir(image_directory)):
    img_path = os.path.join(image_directory, img_name)
    
    # Load and resize image to 224x224 (required by VGG16)
    image = load_img(img_path, target_size=(224, 224))
    image = img_to_array(image)  # Convert to numpy array
    image = image.reshape((1, 224, 224, 3))  # Add batch dimension
    image = preprocess_input(image)  # Normalize pixel values like during VGG training
    
    # Extract feature (4096-dimensional vector)
    feature = model_vgg.predict(image, verbose=0)
    
    # Get image id (without .jpg)
    image_id = img_name.split('.')[0]
    features[image_id] = feature

# Save features so we don't have to extract again
with open(os.path.join(WORKING_DIR, 'features.pkl'), 'wb') as f:
    pickle.dump(features, f)

print("Feature extraction complete! Saved to features.pkl")


# ====================== 4. LOAD EXTRACTED FEATURES ======================
print("Loading pre-extracted features...")
with open(os.path.join(WORKING_DIR, 'features.pkl'), 'rb') as f:
    features = pickle.load(f)
print(f"Loaded features for {len(features)} images")

# ====================== 5. LOAD AND CLEAN CAPTIONS ======================
print("Loading captions...")
with open(os.path.join(BASE_DIR, 'captions.txt'), 'r') as f:
    lines = f.readlines()

# Skip the header line
captions_doc = lines[1:]

# Create mapping: image_id -> list of 5 captions
mapping = {}

for line in tqdm(captions_doc, desc="Processing captions"):
    if not line.strip():
        continue
    tokens = line.strip().split(',', 1)  # Split only on first comma
    if len(tokens) < 2:
        continue
    image_name, caption = tokens
    image_id = image_name.split('.')[0]  # Remove .jpg
    
    if image_id not in mapping:
        mapping[image_id] = []
    mapping[image_id].append(caption)

print(f"Total images with captions: {len(mapping)}")

# ====================== 6. CLEAN CAPTIONS (Text Preprocessing) ======================
import string

def clean_captions(mapping):
    """Clean captions: lowercase, remove punctuation, add <start> <end> tokens"""
    table = str.maketrans('', '', string.punctuation)  # For removing punctuation
    
    for image_id, captions in mapping.items():
        for i in range(len(captions)):
            caption = captions[i]
            caption = caption.lower()
            caption = caption.translate(table)        # Remove punctuation
            caption = caption.replace('-', ' ')       # Replace hyphens with space
            caption = ' '.join(caption.split())       # Remove extra spaces
            caption = '<start> ' + caption + ' <end>' # Add tokens for model
            captions[i] = caption

clean_captions(mapping)

# Example of cleaned captions
print("Example cleaned captions:")
print(mapping['1000268201_693b08cb0e'])

# ====================== 7. PREPARE TOKENIZER ======================
# Convert words to numbers
all_captions = []
for captions in mapping.values():
    all_captions.extend(captions)

tokenizer = Tokenizer()
tokenizer.fit_on_texts(all_captions)
vocab_size = len(tokenizer.word_index) + 1

print(f"Vocabulary size: {vocab_size}")

# Save tokenizer for later use (when generating captions)
with open(os.path.join(WORKING_DIR, 'tokenizer.pkl'), 'wb') as f:
    pickle.dump(tokenizer, f)

# Find maximum caption length
max_length = max(len(cap.split()) for cap in all_captions)
print(f"Maximum caption length: {max_length}")

# ====================== 8. TRAIN-TEST SPLIT ======================
image_ids = list(mapping.keys())
split = int(len(image_ids) * 0.9)
train_ids = image_ids[:split]
test_ids = image_ids[split:]

print(f"Training on {len(train_ids)} images, Testing on {len(test_ids)}")

# ====================== 9. DATA GENERATOR (For Memory Efficiency) ======================
def data_generator(image_ids, mapping, features, tokenizer, max_length, vocab_size, batch_size):
    """Generate batches of (image_feature, partial_caption) -> next_word"""
    while True:
        X1, X2, y = [], [], []
        n = 0
        for img_id in image_ids:
            if img_id not in features:
                continue
            feature = features[img_id][0]  # Shape: (4096,)
            
            for caption in mapping[img_id]:
                seq = tokenizer.texts_to_sequences([caption])[0]
                
                for i in range(1, len(seq)):
                    in_seq = seq[:i]
                    out_seq = seq[i]
                    
                    # Pad input sequence
                    in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                    # One-hot encode output word
                    out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                    
                    X1.append(feature)
                    X2.append(in_seq)
                    y.append(out_seq)
                    
                    n += 1
                    if n == batch_size:
                        yield [np.array(X1), np.array(X2)], np.array(y)
                        X1, X2, y = [], [], []
                        n = 0

# ====================== 10. BUILD THE MODEL ======================
print("Building the captioning model...")

# Image feature encoder
input1 = Input(shape=(4096,), name='image_features')
fe1 = Dropout(0.5)(input1)
fe2 = Dense(256, activation='relu')(fe1)

# Caption sequence encoder
input2 = Input(shape=(max_length,), name='caption_sequence')
se1 = Embedding(vocab_size, 256, mask_zero=True)(input2)
se2 = Dropout(0.5)(se1)
se3 = LSTM(256)(se2)

# Combine both
decoder1 = add([fe2, se3])
decoder2 = Dense(256, activation='relu')(decoder1)
outputs = Dense(vocab_size, activation='softmax')(decoder2)

# Final model
model = Model(inputs=[input1, input2], outputs=outputs)
model.compile(optimizer='adam', loss='categorical_crossentropy')

print(model.summary())

# ====================== 11. TRAIN THE MODEL ======================
epochs = 25
batch_size = 64
steps_per_epoch = len(train_ids) // batch_size

print(f"Starting training for {epochs} epochs...")

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    generator = data_generator(train_ids, mapping, features, tokenizer, max_length, vocab_size, batch_size)
    model.fit(generator, epochs=1, steps_per_epoch=steps_per_epoch, verbose=1)

# Save the trained model
model.save(os.path.join(WORKING_DIR, 'image_caption25.h5'))
print("Training complete! Model saved as 'image_caption25.h5'")


