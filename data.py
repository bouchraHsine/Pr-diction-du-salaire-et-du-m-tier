import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Nombre d'exemples à générer
n_samples = 4000

# Génération des données
np.random.seed(42)

# Colonnes catégorielles
education_levels = ['Bac', 'Licence', 'Master', 'Doctorat']

# Colonnes numériques
age = np.random.randint(22, 61, size=n_samples)
experience = np.random.randint(0, 41, size=n_samples)
education = np.random.choice(education_levels, size=n_samples)

# Fonction pour calculer le salaire avec du bruit et un salaire minimum de 3000 DH
def calculate_salary(experience, education):
    """Calcule le salaire en fonction de l'expérience et du niveau d'éducation avec du bruit."""
    base_salary = experience * 500
    
    # Utiliser np.select pour vectoriser les conditions
    conditions = [
        education == 'Doctorat',
        education == 'Master',
        education == 'Licence',
        education == 'Bac'
    ]
    choices = [15000, 9000, 6000, 3000]
    
    # Appliquer les conditions pour obtenir le facteur d'éducation
    education_factor = np.select(conditions, choices, default=0)
    
    # Ajout de bruit aléatoire pour disperser les points
    noise = np.random.normal(0, 5000, size=len(experience))  # Bruit avec une distribution normale
    salary = base_salary + education_factor + noise
    
    # Assurer que le salaire ne soit pas inférieur à 3000 DH
    salary = np.maximum(salary, 3000)  # Tout salaire < 3000 sera remplacé par 3000
    
    return salary

# Calcul des salaires
salaries = calculate_salary(experience, education)

# Création du DataFrame
data = {
    'age': age,
    'education': education,
    'experience': experience,
    'salary': salaries
}
df_synthetic = pd.DataFrame(data)

# Sauvegarde du dataset
df_synthetic.to_csv('synthetic_salary_data_with_noise.csv', index=False)

# Affichage d'un aperçu
print(df_synthetic.head())

# Visualisation des données
plt.figure(figsize=(10, 6))
plt.scatter(df_synthetic['experience'], df_synthetic['salary'], alpha=0.5, color='blue', label='Données réelles')

# Ajouter la ligne de régression linéaire
# Préparer les données pour la régression
X = df_synthetic[['experience']]  # Variable indépendante (expérience)
y = df_synthetic['salary']        # Variable dépendante (salaire)

# Ajuster le modèle de régression linéaire
regression_model = LinearRegression()
regression_model.fit(X, y)

# Prédire les salaires pour tracer la ligne de régression
predicted_salaries = regression_model.predict(X)

# Tracer la ligne de régression
plt.plot(X, predicted_salaries, color='red', label='Ligne de régression', linewidth=2)

# Ajouter des labels et un titre
plt.xlabel("Années d'expérience")
plt.ylabel("Salaire")
plt.title("Salaire en fonction de l'expérience avec bruit et régression linéaire")
plt.legend()

# Afficher le graphique
plt.show()