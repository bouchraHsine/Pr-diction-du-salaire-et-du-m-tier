# Importation des bibliothèques nécessaires
import tensorflow as tf         #tensorflow : La bibliothèque principale pour le machine learning.
from tensorflow.keras import layers, models      #layers et models : Pour construire des modèles de réseaux de neurones.
from tensorflow.keras.applications import MobileNetV2         #Un modèle pré-entraîné pour la classification d'images.
from tensorflow.keras.preprocessing.image import ImageDataGenerator  #ImageDataGenerator : Pour le prétraitement et l'augmentation des données.
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  #EarlyStopping et ReduceLROnPlateau : Des callbacks pour améliorer l'entraînement.

# Répertoires des données
train_dir = "dataset/train"  # Répertoire contenant les images d'entraînement
validation_dir = "dataset/validation"  # Répertoire contenant les images de validation

# Paramètres
img_height, img_width = 224, 224  # Dimensions des images (compatibles avec MobileNetV2)
batch_size = 32  # Nombre d'images traitées en une seule fois
num_classes = len(["chef", "doctor", "engineer", "farmer", "firefighter", "judge", "mechanic", "pilot", "police", "waiter"])  # Nombre de classes

# Prétraitement des données avec augmentation pour l'entraînement
train_datagen = ImageDataGenerator(
    rescale=1./255,  # Normalisation des valeurs des pixels entre 0 et 1
    rotation_range=20,  # Rotation aléatoire des images jusqu'à 20 degrés
    width_shift_range=0.2,  # Décalage horizontal aléatoire jusqu'à 20% de la largeur
    height_shift_range=0.2,  # Décalage vertical aléatoire jusqu'à 20% de la hauteur
    shear_range=0.2,  # Cisaillement aléatoire des images
    zoom_range=0.2,  # Zoom aléatoire jusqu'à 20%
    horizontal_flip=True  # Retournement horizontal aléatoire des images
)

# Prétraitement des données de validation (seulement la normalisation)
validation_datagen = ImageDataGenerator(rescale=1./255)

# Chargement des données d'entraînement
train_data = train_datagen.flow_from_directory(
    train_dir,  # Répertoire des images d'entraînement
    target_size=(img_height, img_width),  # Redimensionnement des images
    batch_size=batch_size,  # Taille des lots pour l'entraînement
    class_mode="categorical"  # Encodage des étiquettes en one-hot
)

# Chargement des données de validation
validation_data = validation_datagen.flow_from_directory(
    validation_dir,  # Répertoire des images de validation
    target_size=(img_height, img_width),  # Redimensionnement des images
    batch_size=batch_size,  # Taille des lots pour la validation
    class_mode="categorical"  # Encodage des étiquettes en one-hot
)

# Chargement du modèle MobileNetV2 pré-entraîné sans la couche de classification (include_top=False)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Gel des couches du modèle de base (pour ne pas les réentraîner)
base_model.trainable = False

# Construction du modèle
model = models.Sequential([
    base_model,  # Modèle pré-entraîné
    layers.GlobalAveragePooling2D(),  # Pooling global pour réduire la dimension
    layers.Dense(128, activation='relu'),  # Couches entièrement connectées
    layers.Dropout(0.5),  # Dropout pour éviter le surapprentissage
    layers.Dense(num_classes, activation='softmax')  # Couche de sortie avec softmax pour multi-classe
])

# Compilation du modèle
model.compile(optimizer='adam',  # Utilisation de l'optimiseur Adam
              loss='categorical_crossentropy',  # Fonction de perte pour la classification multi-classes
              metrics=['accuracy'])  # Métrique pour évaluer la précision

# Callbacks pour améliorer l'entraînement
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)  # Arrête l'entraînement si la perte de validation ne s'améliore pas
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)  # Réduit le taux d'apprentissage si la perte de validation stagne

# Entraînement du modèle
history = model.fit(
    train_data,  # Données d'entraînement
    epochs=20,  # Nombre d'époques d'entraînement
    validation_data=validation_data,  # Données de validation
    callbacks=[early_stopping, reduce_lr]  # Utilisation des callbacks définis
)

# Sauvegarde du modèle
model.save("profession_classifier_model.h5")
print("Modèle sauvegardé.")

# Évaluation du modèle sur le jeu de validation
val_loss, val_acc = model.evaluate(validation_data)
print(f"Validation accuracy: {val_acc * 100:.2f}%")