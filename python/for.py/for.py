# ================================================
# Plant Disease Classification - Debugged Version
# ================================================

# Basic Libraries
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ======================
# Create Sample Dataset
# ======================
print("🔹 Creating sample dataset...")

# Create directories for sample data
sample_dataset_path = "C:\\Users\\leoma\\Downloads\\Test"
color_path = os.path.join(sample_dataset_path, "color")
os.makedirs(color_path, exist_ok=True)

# Create class directories
class_names = ['healthy', 'diseased']
for class_name in class_names:
    os.makedirs(os.path.join(color_path, class_name), exist_ok=True)

# Generate sample images
def create_sample_image(is_healthy, size=(128, 128)):
    """Create a synthetic plant leaf image"""
    img = np.ones((size[0], size[1], 3), dtype=np.uint8) * 100
    
    # Add green color for plant
    img[:, :, 1] = np.random.randint(100, 200, size)
    
    if is_healthy:
        # Healthy leaf - uniform green
        img[:, :, 0] = np.random.randint(0, 50, size)
        img[:, :, 2] = np.random.randint(0, 50, size)
        
        # Add some vein patterns
        for i in range(5):
            x, y = np.random.randint(0, size[0], 2)
            cv2.line(img, (x, 0), (x, size[1]), (50, 200, 50), 1)
            cv2.line(img, (0, y), (size[0], y), (50, 200, 50), 1)
    else:
        # Diseased leaf - spots and discoloration
        img[:, :, 0] = np.random.randint(50, 150, size)  # More blue
        img[:, :, 2] = np.random.randint(50, 150, size)  # More red
        
        # Add disease spots
        for i in range(10):
            center = (np.random.randint(0, size[0]), np.random.randint(0, size[1]))
            radius = np.random.randint(5, 20)
            color = (np.random.randint(150, 255), 
                     np.random.randint(0, 100), 
                     np.random.randint(0, 100))
            cv2.circle(img, center, radius, color, -1)
    
    return img

# Create 100 sample images for each class
for i, class_name in enumerate(class_names):
    for j in range(50):  # Create 50 samples per class
        img = create_sample_image(is_healthy=(i == 0))
        img_path = os.path.join(color_path, class_name, f"sample_{j}.jpg")
        cv2.imwrite(img_path, img)

print("✅ Sample dataset created with 100 images (50 healthy, 50 diseased)")

# ======================
# Data Generators
# ======================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    shear_range=0.2,
    validation_split=0.2  # 20% for validation
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Create data generators for each image type
def create_generators(image_type, target_size=(128, 128), batch_size=16):
    base_path = os.path.join(sample_dataset_path, image_type)
    
    # Check if the image type directory exists
    if not os.path.exists(base_path):
        print(f"❌ Error: Directory '{base_path}' does not exist.")
        return None, None, None
    
    # Detect grayscale vs color
    color_mode = 'grayscale' if image_type == 'grayscale' else 'rgb'
    input_shape = (target_size[0], target_size[1], 1 if image_type == 'grayscale' else 3)

    try:
        train_generator = train_datagen.flow_from_directory(
            base_path,
            target_size=target_size,
            batch_size=batch_size,
            class_mode='categorical',
            color_mode=color_mode,
            subset='training',
            shuffle=True
        )
        
        validation_generator = train_datagen.flow_from_directory(
            base_path,
            target_size=target_size,
            batch_size=batch_size,
            class_mode='categorical',
            color_mode=color_mode,
            subset='validation',
            shuffle=True
        )
        
        return train_generator, validation_generator, input_shape
    
    except Exception as e:
        print(f"❌ Error creating generators for {image_type}: {str(e)}")
        return None, None, None


# ======================
# Model Architecture (Simplified for sample dataset)
# ======================
def create_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam', 
        loss='categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model


# ======================
# Callbacks
# ======================
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=0.0001)


# ======================
# Training Function
# ======================
def train_model_for_type(img_type):
    print(f"\n🔹 Training on {img_type.upper()} images...\n")
    
    # Generators
    train_gen, val_gen, input_shape = create_generators(img_type)
    
    # Check if generators were created successfully
    if train_gen is None or val_gen is None:
        print(f"❌ Failed to create generators for {img_type}")
        return None, None, None, None
    
    print(f"Classes: {train_gen.class_indices}")
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    
    # Model
    model = create_model(input_shape=input_shape, num_classes=train_gen.num_classes)
    
    # Training
    try:
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=5,  # Reduced for sample dataset
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return model, history, train_gen, val_gen
    
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        return None, None, None, None


# ======================
# Train on Color Images
# ======================
color_model, color_history, color_train_gen, color_val_gen = train_model_for_type('color')

# Check if training was successful
if color_model is not None:
    # Evaluate
    loss, acc = color_model.evaluate(color_val_gen)
    print(f"\n✅ Color Model - Validation Accuracy: {acc*100:.2f}%")

    # Save Model
    color_model.save("plant_disease_color_cnn_sample.h5")
    print("Model saved as 'plant_disease_color_cnn_sample.h5'")
    
    # ======================
    # Plot Training History
    # ======================
    def plot_history(history, title="Model Training History"):
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title(title + " - Accuracy")
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(title + " - Loss")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.tight_layout()
        plt.show()

    plot_history(color_history, "Color Images")
    
    # ======================
    # Prediction Function
    # ======================
    def predict_disease(model, class_indices, img_path, target_size=(128, 128)):
        # Check if image exists
        if not os.path.exists(img_path):
            print(f"❌ Error: Image path '{img_path}' does not exist.")
            return None, None
            
        try:
            # Load & preprocess image
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=target_size)
            img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0

            # Handle grayscale
            if model.input_shape[-1] == 1 and img_array.shape[-1] == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                img_array = np.expand_dims(img_array, axis=-1)
            
            img_array = np.expand_dims(img_array, axis=0)
            
            # Predict
            prediction = model.predict(img_array, verbose=0)
            class_idx = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Fix class mapping
            idx_to_class = {v: k for k, v in class_indices.items()}
            predicted_class = idx_to_class[class_idx]
            
            return predicted_class, confidence
        
        except Exception as e:
            print(f"❌ Error during prediction: {str(e)}")
            return None, None

    # Test prediction on a sample image
    test_img_path = os.path.join(color_path, class_names[0], "sample_0.jpg")
    predicted_class, confidence = predict_disease(color_model, color_train_gen.class_indices, test_img_path)
    
    if predicted_class:
        print(f"\n🔍 Test Prediction: {predicted_class} with confidence: {confidence:.2f}")
        
        # Display the test image
        test_img = cv2.imread(test_img_path)
        test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(4, 4))
        plt.imshow(test_img)
        plt.title(f"Predicted: {predicted_class} ({confidence:.2f})")
        plt.axis('off')
        plt.show()

else:
    print("❌ Training failed. Please check your dataset structure.")

# Clean up sample dataset
import shutil
shutil.rmtree(sample_dataset_path)
print(f"\n🧹 Cleaned up sample dataset: {sample_dataset_path}")