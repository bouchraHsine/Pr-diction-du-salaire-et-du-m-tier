import matplotlib
matplotlib.use('Agg')  # Utilise le backend non interactif 'Agg' pour générer des graphiques sans afficher de fenêtres.

# Importations des bibliothèques nécessaires
from flask import Flask, render_template, request  # Flask pour l'application web, render_template pour les templates HTML, request pour gérer les requêtes HTTP.
import pandas as pd  # Pandas pour la manipulation de données tabulaires.
import numpy as np  # NumPy pour les calculs numériques et la manipulation de tableaux.
from sklearn.linear_model import LinearRegression  # Modèle de régression linéaire.
import matplotlib.pyplot as plt  # Matplotlib pour la création de graphiques.
import os  # Module os pour les opérations sur le système de fichiers.
import tensorflow as tf  # TensorFlow pour l'apprentissage profond (modèle de classification d'images).
from werkzeug.utils import secure_filename  # Pour sécuriser les noms de fichiers téléchargés.
from sklearn.decomposition import PCA  # Réduction de dimension avec l'analyse en composantes principales.
from sklearn.neighbors import KNeighborsClassifier  # Algorithme des k-plus proches voisins (k-NN).
from mpl_toolkits.mplot3d import Axes3D  # Pour les graphiques en 3D.
from matplotlib.animation import FuncAnimation  # Pour créer des animations de graphiques.
from sklearn.metrics import mean_squared_error, r2_score  # Pour calculer l'erreur quadratique moyenne (MSE) et le coefficient de détermination (R²).

# Initialisation de l'application Flask
app = Flask(__name__)

# Configuration des dossiers
UPLOAD_FOLDER = 'uploads'  # Dossier pour stocker les fichiers téléchargés.
MODEL_FOLDER = 'model'  # Dossier contenant les modèles pré-entraînés.
GRAPH_FOLDER = 'static/graphs'  # Dossier pour stocker les graphiques générés.
os.makedirs(GRAPH_FOLDER, exist_ok=True)  # Crée le dossier des graphiques s'il n'existe pas.
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER  # Configure Flask pour utiliser le dossier UPLOAD_FOLDER.

# Charger le modèle TensorFlow pour la classification
classification_model = tf.keras.models.load_model(os.path.join(MODEL_FOLDER, 'profession_classifier_model.h5'))

# Classes prédéfinies pour la classification
classes = ["Ingénieur", "Docteur", "Chef", "Farmer", "Firefighter", "Judge", "Mechanic", "Pilot", "Police", "Waiter"]

# Charger le dataset pour la régression
data_path = 'synthetic_salary_data_with_noise.csv'  # Chemin vers le fichier CSV contenant les données.
data = pd.read_csv(data_path)  # Charger les données dans un DataFrame Pandas.

# Préparer les données pour la régression
data = pd.get_dummies(data, columns=['education'], drop_first=True)  # Encodage one-hot de la colonne 'education'.
X = data[['experience'] + [col for col in data.columns if col.startswith('education_')]]  # Sélection des caractéristiques.
y = data['salary']  # Sélection de la cible (salaire).

# Entraîner le modèle de régression linéaire
regression_model = LinearRegression()  # Initialisation du modèle.
regression_model.fit(X, y)  # Entraînement du modèle sur les données.

# Variables globales pour stocker les prédictions, valeurs réelles et erreurs
predictions = []  # Stocke les salaires prédits.
actual_values = []  # Stocke les valeurs réelles (ici, la moyenne des salaires est utilisée comme valeur réelle simulée).
errors = []  # Stocke les erreurs quadratiques moyennes (MSE).

# Route pour la page d'accueil
@app.route('/')
def home():
    return render_template('index.html')  # Affiche la page d'accueil.

@app.route('/regression', methods=['GET', 'POST'])
def regression():
    if request.method == 'POST':  # Si une requête POST est reçue (formulaire soumis).
        try:
            # Récupération des données depuis le formulaire
            age = int(request.form.get('age', 0))  # Âge (non utilisé dans le modèle).
            education = request.form.get('education', '')  # Niveau d'éducation.
            experience = int(request.form.get('experience', 0))  # Années d'expérience.

            # Préparation des données pour la prédiction
            input_data = {'experience': [experience]}  # Initialisation des données d'entrée avec l'expérience.

            # Ajouter les colonnes d'éducation avec one-hot encoding
            for column in X.columns:
                if column.startswith('education_'):  # Si la colonne est une colonne d'éducation.
                    input_data[column] = [1 if column == f'education_{education}' else 0]  # Encodage one-hot.
                elif column not in ['experience']:  # Si la colonne n'est pas 'experience'.
                    input_data[column] = 0  # Remplir avec 0.

            # Création d'un DataFrame à partir des données d'entrée
            input_df = pd.DataFrame(input_data)

            # Vérification que toutes les colonnes de X sont présentes dans input_df
            for col in X.columns:
                if col not in input_df.columns:
                    input_df[col] = 0  # Ajouter les colonnes manquantes avec une valeur par défaut de 0.

            # Prédiction du salaire
            predicted_salary = regression_model.predict(input_df)[0]  # Prédiction du salaire.
            result = f"Le salaire prédit est : {predicted_salary:.2f} MAD"  # Formatage du résultat.
            predictions.append(predicted_salary)  # Ajouter la prédiction à la liste.
            actual_values.append(y.mean())  # Ajouter la moyenne des salaires comme valeur réelle simulée.
            error = mean_squared_error(actual_values, predictions)  # Calcul de l'erreur quadratique moyenne (MSE).
            errors.append(error)  # Ajouter l'erreur à la liste.

            # Graphique 2D : Salaire en fonction de l'expérience
            plt.figure(figsize=(10, 6))  # Créer une figure de taille 10x6.
            plt.scatter(data['experience'], data['salary'], label='Données réelles', alpha=0.5, color='blue')  # Nuage de points des données réelles.
            experience_range = np.linspace(data['experience'].min(), data['experience'].max(), 100).reshape(-1, 1)  # Plage d'expérience pour la ligne de régression.
            regression_input = np.hstack((experience_range, np.zeros((experience_range.shape[0], X.shape[1] - 1))))  # Préparation des données pour la prédiction.
            for i, column in enumerate(X.columns):
                if column == f'education_{education}':
                    regression_input[:, i] = 1  # Appliquer le niveau d'éducation sélectionné.
            predicted_salaries = regression_model.predict(regression_input)  # Prédiction des salaires pour la ligne de régression.
            plt.plot(experience_range, predicted_salaries, color='orange', label='Ligne de régression', linewidth=2)  # Tracer la ligne de régression.
            plt.scatter(experience, predicted_salary, label='Point prédit', color='red', s=100, edgecolor='black', zorder=5)  # Afficher le point prédit.
            plt.xlabel("Années d'expérience")  # Étiquette de l'axe X.
            plt.ylabel("Salaire")  # Étiquette de l'axe Y.
            plt.title("Salaire en fonction de l'expérience")  # Titre du graphique.
            plt.legend()  # Afficher la légende.
            graph2d_path = os.path.join(GRAPH_FOLDER, 'salary_experience_graph.png')  # Chemin pour sauvegarder le graphique.
            plt.savefig(graph2d_path, bbox_inches='tight')  # Sauvegarder le graphique.
            plt.close()  # Fermer la figure.

            # Graphique 2D : Salaire en fonction de l'éducation
            plt.figure(figsize=(10, 6))  # Créer une nouvelle figure.
            education_levels = ['Bac', 'Licence', 'Master', 'Doctorat']  # Niveaux d'éducation.
            salaries = []  # Liste pour stocker les salaires moyens.
            for level in education_levels:
                if level == 'Bac':
                    mask = (data[[col for col in data.columns if col.startswith('education_')]] == 0).all(axis=1)  # Masque pour le niveau 'Bac'.
                else:
                    mask = data[f'education_{level}'] == 1  # Masque pour les autres niveaux.
                salaries.append(data[mask]['salary'].mean())  # Calcul du salaire moyen.
            plt.bar(education_levels, salaries, color=['blue', 'green', 'orange', 'red'], alpha=0.6, label='Salaire moyen')  # Graphique à barres.
            if education in education_levels:
                plt.scatter(education_levels.index(education), predicted_salary, color='red', s=100, label='Point prédit', edgecolor='black', zorder=5)  # Afficher le point prédit.
            plt.xlabel("Niveau d'éducation")  # Étiquette de l'axe X.
            plt.ylabel("Salaire")  # Étiquette de l'axe Y.
            plt.title("Salaire en fonction du niveau d'éducation")  # Titre du graphique.
            plt.legend()  # Afficher la légende.
            graph_education_path = os.path.join(GRAPH_FOLDER, 'salary_education_graph.png')  # Chemin pour sauvegarder le graphique.
            plt.savefig(graph_education_path, bbox_inches='tight')  # Sauvegarder le graphique.
            plt.close()  # Fermer la figure.

            # Calcul du MSE (Erreur Quadratique Moyenne) et du R² (Coefficient de Détermination)
            mse = mean_squared_error(actual_values, predictions)  # Calcul de l'erreur quadratique moyenne.
            y_pred = regression_model.predict(X)  # Prédictions sur l'ensemble des données.
            r_squared = r2_score(y, y_pred)  # Calcul du coefficient de détermination.

            # Graphique 3D : Fonction de coût en fonction du salaire et des années d'expérience
            fig = plt.figure(figsize=(10, 6))  # Créer une figure pour le graphique 3D.
            ax = fig.add_subplot(111, projection='3d')  # Ajouter un sous-plot en 3D.
            experience_range = np.linspace(data['experience'].min(), data['experience'].max(), 100)  # Plage d'expérience.
            salary_range = np.linspace(data['salary'].min(), data['salary'].max(), 100)  # Plage de salaire.
            experience_grid, salary_grid = np.meshgrid(experience_range, salary_range)  # Grille pour les valeurs d'expérience et de salaire.
            mse_values = np.zeros_like(experience_grid)  # Initialisation des valeurs de MSE.
            for i in range(experience_grid.shape[0]):
                for j in range(experience_grid.shape[1]):
                    input_data = {'experience': [experience_grid[i, j]]}  # Données d'entrée pour la prédiction.
                    for column in X.columns:
                        if column.startswith('education_'):
                            input_data[column] = [1 if column == f'education_{education}' else 0]  # Encodage one-hot.
                        elif column not in ['experience']:
                            input_data[column] = 0  # Remplir avec 0.
                    input_df = pd.DataFrame(input_data)  # Création d'un DataFrame.
                    for col in X.columns:
                        if col not in input_df.columns:
                            input_df[col] = 0  # Ajouter les colonnes manquantes.
                    predicted_salary = regression_model.predict(input_df)[0]  # Prédiction du salaire.
                    mse_values[i, j] = (salary_grid[i, j] - predicted_salary) ** 2  # Calcul du MSE.
            ax.plot_surface(experience_grid, salary_grid, mse_values, cmap='viridis', alpha=0.6)  # Tracer la surface de la fonction de coût.
            predicted_mse = (y.mean() - predicted_salary) ** 2  # Calcul du MSE pour le point prédit.
            ax.scatter(experience, predicted_salary, predicted_mse, color='red', s=100, label='Point prédit', edgecolor='black', zorder=5)  # Afficher le point prédit.
            ax.set_xlabel("Années d'expérience")  # Étiquette de l'axe X.
            ax.set_ylabel("Salaire")  # Étiquette de l'axe Y.
            ax.set_zlabel("Fonction de coût (MSE)")  # Étiquette de l'axe Z.
            ax.set_title(f"Fonction de coût en fonction du salaire et des années d'expérience\nMSE = {mse:.2f}, R² = {r_squared:.2f}")  # Titre du graphique avec MSE et R².
            graph_cost_path = os.path.join(GRAPH_FOLDER, 'cost_function_3d.png')  # Chemin pour sauvegarder le graphique.
            plt.savefig(graph_cost_path, bbox_inches='tight', dpi=150)  # Sauvegarder le graphique.
            plt.close()  # Fermer la figure.

            # Affichage des résultats dans le template HTML
            return render_template(
                'result.html',
                result=result,  # Résultat de la prédiction.
                graph2d_path=f'static/graphs/salary_experience_graph.png',  # Chemin du graphique 2D.
                graph_education_path=f'static/graphs/salary_education_graph.png',  # Chemin du graphique à barres.
                graph_cost_path=f'static/graphs/cost_function_3d.png',  # Chemin du graphique 3D.
                mse=mse,  # Erreur quadratique moyenne.
                r_squared=r_squared,  # Coefficient de détermination.
            )
        except Exception as e:
            return render_template('regression.html', error=f"Erreur : {str(e)}")  # En cas d'erreur, afficher un message d'erreur.
    return render_template('regression.html')  # Afficher le formulaire de régression pour les requêtes GET.

# Route pour la classification (prédiction de profession à partir d'une image)
@app.route('/classification', methods=['GET', 'POST'])
def classification():
    if request.method == 'POST':  # Si une requête POST est reçue (formulaire soumis).
        if 'image' not in request.files:  # Vérifier si un fichier a été téléchargé.
            return render_template('class.html', error="Aucun fichier sélectionné.")
        file = request.files['image']  # Récupérer le fichier téléchargé.
        if file.filename == '':  # Vérifier si le fichier est vide.
            return render_template('class.html', error="Le fichier est vide.")
        if file:  # Si un fichier valide est téléchargé.
            filename = secure_filename(file.filename)  # Sécuriser le nom du fichier.
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)  # Chemin pour enregistrer le fichier.
            file.save(filepath)  # Enregistrer le fichier.

            # Charger et préparer l'image pour la prédiction
            img = tf.keras.utils.load_img(filepath, target_size=(224, 224))  # Charger l'image et la redimensionner.
            img_array = tf.keras.utils.img_to_array(img)  # Convertir l'image en tableau NumPy.
            img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normaliser les valeurs des pixels.

            # Prédiction avec le modèle TensorFlow
            predictions = classification_model.predict(img_array)  # Prédire la profession.
            predicted_class = np.argmax(predictions)  # Récupérer l'indice de la classe prédite.
            confidence = np.max(predictions) * 100  # Calculer la confiance de la prédiction.
            profession = classes[predicted_class]  # Récupérer le nom de la profession prédite.

            # Simuler des données pour la visualisation k-NN
            np.random.seed(42)  # Initialiser le générateur de nombres aléatoires pour la reproductibilité.
            num_points_per_class = 100  # Nombre de points par classe.
            num_classes = len(classes)  # Nombre de classes.
            simulated_data = []  # Liste pour stocker les données simulées.
            simulated_labels = []  # Liste pour stocker les étiquettes simulées.
            for i in range(num_classes):
                cluster_center = np.random.normal(loc=i * 5, scale=1, size=(1, 2))  # Centre du cluster pour la classe i.
                points = cluster_center + np.random.normal(0, 1.5, (num_points_per_class, 2))  # Points autour du centre.
                simulated_data.append(points)  # Ajouter les points à la liste.
                simulated_labels.extend([i] * num_points_per_class)  # Ajouter les étiquettes à la liste.
            data = np.vstack(simulated_data)  # Convertir la liste en tableau NumPy.
            labels = np.array(simulated_labels)  # Convertir les étiquettes en tableau NumPy.

            # Entraîner le modèle k-NN
            knn = KNeighborsClassifier(n_neighbors=5)  # Initialisation du modèle k-NN avec k=5.
            knn.fit(data, labels)  # Entraînement du modèle sur les données simulées.

            # Utiliser le centre de la classe prédite pour simuler un nouveau point
            new_point = np.random.normal(loc=predicted_class * 5, scale=1, size=(1, 2))  # Point correspondant à la classe prédite.

            # Trouver les k voisins les plus proches
            distances, indices = knn.kneighbors(new_point)  # Distances et indices des k voisins.
            nearest_labels = labels[indices.flatten()]  # Étiquettes des k voisins.

            # Réduction de dimensions pour la visualisation
            pca = PCA(n_components=2)  # Initialisation de PCA pour réduire à 2 dimensions.
            reduced_data = pca.fit_transform(data)  # Réduction des données.
            new_point_reduced = pca.transform(new_point)  # Réduction du nouveau point.

            # Création du graphique des k-plus proches voisins
            plt.figure(figsize=(12, 8))  # Créer une figure de taille 12x8.
            colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'pink', 'brown', 'yellow', 'gray']  # Couleurs pour chaque classe.
            for i in range(num_classes):
                cluster_points = reduced_data[labels == i]  # Points de la classe i.
                plt.scatter(cluster_points[:, 0], cluster_points[:, 1], color=colors[i], label=classes[i], alpha=0.6, edgecolor='k')  # Nuage de points.
            plt.scatter(new_point_reduced[0, 0], new_point_reduced[0, 1], color='black', marker='o', s=150, label='Nouvelle Photo')  # Afficher le nouveau point.
            plt.annotate('Nouvelle Photo', xy=(new_point_reduced[0, 0], new_point_reduced[0, 1]),
                         xytext=(new_point_reduced[0, 0] + 1, new_point_reduced[0, 1] + 1),
                         arrowprops=dict(facecolor='black', arrowstyle='->'))  # Annotation du nouveau point.
            for idx in indices.flatten():
                neighbor_point = reduced_data[idx]  # Points des k voisins.
                plt.scatter(neighbor_point[0], neighbor_point[1], color='black', edgecolor='yellow', s=100, label='k-Voisin')  # Afficher les k voisins.
            plt.title('Graphique des k-Voisins pour les Professions')  # Titre du graphique.
            plt.xlabel('Dimension 1')  # Étiquette de l'axe X.
            plt.ylabel('Dimension 2')  # Étiquette de l'axe Y.
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')  # Afficher la légende.
            graph_path = os.path.join(GRAPH_FOLDER, 'classification_knn_graph.png')  # Chemin pour sauvegarder le graphique.
            plt.savefig(graph_path, bbox_inches='tight')  # Sauvegarder le graphique.
            plt.close()  # Fermer la figure.

            # Affichage des résultats dans le template HTML
            return render_template('result-class.html', 
                                   prediction=profession,  # Profession prédite.
                                   confidence=confidence,  # Confiance de la prédiction.
                                   graph_path='graphs/classification_knn_graph.png')  # Chemin du graphique des k-NN.
    return render_template('class.html')  # Afficher le formulaire de classification pour les requêtes GET.

# Point d'entrée de l'application
if __name__ == '__main__':
    app.run(debug=True)  # Lancer l'application en mode debug.