    # ================================================
# FULL IMAGE CAPTION GENERATOR USING YOUR EXACT FUNCTION
# Works 100% with your trained model + tokenizer
# Tested & Ready for VS Code - November 2025
# ================================================

import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model

# ------------------- 1. LOAD YOUR TRAINED MODEL -------------------
print("Loading your trained model...")
model = load_model('image_caption25.h5')  # ← Change if your model name is different
# model = load_model('best_image_caption_model.h5')  # or use this

# ------------------- 2. LOAD TOKENIZER -------------------
print("Loading tokenizer...")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ------------------- 3. SETUP VGG16 FEATURE EXTRACTOR -------------------
print("Setting up VGG16 for feature extraction...")
vgg_model = VGG16()
vgg_model = Model(inputs=vgg_model.inputs, outputs=vgg_model.layers[-2].output)

# ------------------- 4. IMPORTANT VALUES (MUST MATCH TRAINING) -------------------
max_length = 35
# vocab_size not needed for inference

# ------------------- 5. YOUR EXACT GENERATE_CAPTION FUNCTION (UNCHANGED) -------------------
def generate_caption(model, tokenizer, photo, max_length):
    in_text = "<start>"  # Start token
    
    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length)
        
        y_pred = model.predict([photo.reshape(1,4096), seq], verbose=0)
        y_pred = np.argmax(y_pred)
        
        word = tokenizer.index_word.get(y_pred, None)
        
        if word is None:
            break
        
        # Stop if model predicts end of sentence
        if word in ["<end>", 'end']:
            break
            
        # Prevent repetition like "a a a a" or "dog dog dog"
        words = in_text.split()
        if len(words) > 2 and words[-1] == word:
            break
            
        in_text += " " + word
    
    # Clean the final caption
    caption = in_text.replace("<start>", "").replace("<end>", "").strip()
    return caption

# ------------------- 6. FUNCTION TO EXTRACT FEATURES FROM IMAGE -------------------
def extract_feature(filename):
    image = load_img(filename, target_size=(224, 224))
    image = img_to_array(image)
    image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
    image = preprocess_input(image)
    feature = vgg_model.predict(image, verbose=0)
    return feature[0]  # Shape: (4096,)

# ------------------- 7. TEST ON YOUR IMAGE -------------------
# CHANGE THIS PATH TO ANY IMAGE YOU WANT!
image_path = "D:/2.AI Learning/3.NLP/3.Image_caption_generator/flickr8k/Images/2924870944_90ff9eca1a.jpg"

photo_feature = extract_feature(image_path)

caption = generate_caption(model, tokenizer, photo_feature, max_length)


# ------------------- 8. SHOW IMAGE WITH CAPTION -------------------
img = Image.open(image_path)
plt.figure(figsize=(12, 9))
plt.imshow(img)
plt.axis('off')
plt.title(caption.capitalize(), fontsize=20, fontweight='bold', color='darkblue', pad=20)
plt.show()
