"""
ML-based Drug Interaction Risk Classification Model
Uses RandomForestClassifier to predict risk levels for drug pairs
that are not in the known interactions database.
"""

import json
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# Category risk matrix — defines inherent interaction risk between drug categories
CATEGORY_RISK = {
    ('Anticoagulant', 'NSAID'): 'high',
    ('Anticoagulant', 'Antiplatelet'): 'high',
    ('Anticoagulant', 'Antibiotic'): 'medium',
    ('Anticoagulant', 'Antifungal'): 'high',
    ('NSAID', 'NSAID'): 'medium',
    ('NSAID', 'Corticosteroid'): 'medium',
    ('NSAID', 'ACE Inhibitor'): 'medium',
    ('NSAID', 'ARB'): 'medium',
    ('NSAID', 'Diuretic'): 'medium',
    ('NSAID', 'Mood Stabilizer'): 'high',
    ('NSAID', 'Immunosuppressant'): 'high',
    ('Opioid Analgesic', 'Benzodiazepine'): 'high',
    ('Opioid Analgesic', 'Sedative'): 'high',
    ('Opioid Analgesic', 'Antidepressant'): 'high',
    ('Opioid Analgesic', 'Anticonvulsant'): 'medium',
    ('Benzodiazepine', 'Sedative'): 'high',
    ('Benzodiazepine', 'Antidepressant'): 'medium',
    ('Benzodiazepine', 'Antihistamine'): 'low',
    ('Antidepressant', 'Antidepressant'): 'high',
    ('Antidepressant', 'Opioid Analgesic'): 'high',
    ('Antidepressant', 'Antiemetic'): 'medium',
    ('ACE Inhibitor', 'ARB'): 'high',
    ('ACE Inhibitor', 'Diuretic'): 'medium',
    ('ACE Inhibitor', 'Mood Stabilizer'): 'high',
    ('Beta Blocker', 'Calcium Channel Blocker'): 'high',
    ('Beta Blocker', 'Antidiabetic'): 'medium',
    ('Beta Blocker', 'Bronchodilator'): 'high',
    ('Statin', 'Antifungal'): 'high',
    ('Statin', 'Antibiotic'): 'medium',
    ('Statin', 'Calcium Channel Blocker'): 'medium',
    ('PDE5 Inhibitor', 'Nitrate'): 'high',
    ('Cardiac Glycoside', 'Diuretic'): 'high',
    ('Cardiac Glycoside', 'Calcium Channel Blocker'): 'high',
    ('Antidiabetic', 'Corticosteroid'): 'medium',
    ('Antidiabetic', 'Antibiotic'): 'medium',
    ('Anticonvulsant', 'Anticonvulsant'): 'medium',
    ('Anticonvulsant', 'Antibiotic'): 'medium',
    ('Anticonvulsant', 'Antifungal'): 'medium',
    ('Antimalarial', 'Antibiotic'): 'medium',
    ('Proton Pump Inhibitor', 'Antiplatelet'): 'high',
    ('Proton Pump Inhibitor', 'Thyroid Hormone'): 'medium',
    ('Antineoplastic', 'Antidepressant'): 'high',
    ('Immunosuppressant', 'NSAID'): 'high',
    ('Mood Stabilizer', 'Diuretic'): 'high',
}

# Severity to numeric encoding
SEVERITY_MAP = {'low': 0, 'medium': 1, 'high': 2}
SEVERITY_LABELS = {0: 'low', 1: 'medium', 2: 'high'}

# All known drug categories
ALL_CATEGORIES = [
    'ACE Inhibitor', 'ARB', 'Analgesic', 'Antibiotic', 'Anticoagulant',
    'Anticonvulsant', 'Antidepressant', 'Antidiabetic', 'Antiemetic',
    'Antifungal', 'Antihistamine', 'Antimalarial', 'Antineoplastic',
    'Antiplatelet', 'Benzodiazepine', 'Beta Blocker', 'Bronchodilator',
    'Calcium Channel Blocker', 'Cardiac Glycoside', 'Corticosteroid',
    'Diuretic', 'H2 Blocker', 'Immunosuppressant', 'Leukotriene Inhibitor',
    'Mood Stabilizer', 'NSAID', 'Nitrate', 'Opioid Analgesic',
    'PDE5 Inhibitor', 'Proton Pump Inhibitor', 'Sedative', 'Statin',
    'Thyroid Hormone'
]


class DrugInteractionModel:
    def __init__(self):
        self.category_encoder = LabelEncoder()
        self.category_encoder.fit(ALL_CATEGORIES)
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.is_trained = False
        self._train_model()
    
    def _get_category_features(self, cat1, cat2):
        """
        Extract features from a pair of drug categories.
        Returns a feature vector encoding the category pair.
        """
        try:
            cat1_encoded = self.category_encoder.transform([cat1])[0]
        except ValueError:
            cat1_encoded = len(ALL_CATEGORIES)
        
        try:
            cat2_encoded = self.category_encoder.transform([cat2])[0]
        except ValueError:
            cat2_encoded = len(ALL_CATEGORIES)
        
        # Ensure consistent ordering (smaller category index first)
        if cat1_encoded > cat2_encoded:
            cat1_encoded, cat2_encoded = cat2_encoded, cat1_encoded
        
        # Feature vector:
        # [cat1_idx, cat2_idx, same_category, category_distance, 
        #  cat1_one_hot..., cat2_one_hot...]
        same_category = 1 if cat1 == cat2 else 0
        category_distance = abs(cat1_encoded - cat2_encoded)
        
        # One-hot encoding for both categories
        cat1_onehot = [1 if i == cat1_encoded else 0 for i in range(len(ALL_CATEGORIES))]
        cat2_onehot = [1 if i == cat2_encoded else 0 for i in range(len(ALL_CATEGORIES))]
        
        features = [cat1_encoded, cat2_encoded, same_category, category_distance] + cat1_onehot + cat2_onehot
        return features
    
    def _train_model(self):
        """Train the model using the category risk matrix as training data."""
        X = []
        y = []
        
        # Generate training data from category risk matrix
        for (cat1, cat2), severity in CATEGORY_RISK.items():
            features = self._get_category_features(cat1, cat2)
            X.append(features)
            y.append(SEVERITY_MAP[severity])
            
            # Also add the reverse pair
            features_rev = self._get_category_features(cat2, cat1)
            X.append(features_rev)
            y.append(SEVERITY_MAP[severity])
        
        # Add "low risk" examples for unrelated categories
        for i, cat1 in enumerate(ALL_CATEGORIES):
            for j, cat2 in enumerate(ALL_CATEGORIES):
                if i >= j:
                    continue
                pair = (cat1, cat2)
                pair_rev = (cat2, cat1)
                if pair not in CATEGORY_RISK and pair_rev not in CATEGORY_RISK:
                    # Only add some of the low-risk pairs to balance the dataset
                    if (i + j) % 3 == 0:
                        features = self._get_category_features(cat1, cat2)
                        X.append(features)
                        y.append(SEVERITY_MAP['low'])
        
        X = np.array(X)
        y = np.array(y)
        
        self.model.fit(X, y)
        self.is_trained = True
    
    def predict_risk(self, category1, category2):
        """
        Predict interaction risk level between two drug categories.
        
        Returns: dict with 'severity', 'confidence', and 'probabilities'
        """
        if not self.is_trained:
            return {
                'severity': 'unknown',
                'confidence': 0,
                'probabilities': {'low': 0.33, 'medium': 0.33, 'high': 0.34}
            }
        
        # Check the known risk matrix first
        pair = (category1, category2)
        pair_rev = (category2, category1)
        
        if pair in CATEGORY_RISK:
            severity = CATEGORY_RISK[pair]
            return {
                'severity': severity,
                'confidence': 95,
                'probabilities': {s: (90 if s == severity else 5) for s in ['low', 'medium', 'high']}
            }
        
        if pair_rev in CATEGORY_RISK:
            severity = CATEGORY_RISK[pair_rev]
            return {
                'severity': severity,
                'confidence': 95,
                'probabilities': {s: (90 if s == severity else 5) for s in ['low', 'medium', 'high']}
            }
        
        # Use ML model for unknown pairs
        features = self._get_category_features(category1, category2)
        features = np.array(features).reshape(1, -1)
        
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        severity = SEVERITY_LABELS[prediction]
        confidence = round(float(max(probabilities)) * 100, 1)
        
        prob_dict = {}
        for idx, label in SEVERITY_LABELS.items():
            if idx < len(probabilities):
                prob_dict[label] = round(float(probabilities[idx]) * 100, 1)
            else:
                prob_dict[label] = 0
        
        return {
            'severity': severity,
            'confidence': confidence,
            'probabilities': prob_dict
        }
    
    def get_risk_description(self, severity, cat1, cat2, drug1_name, drug2_name):
        """Generate a human-readable risk description in Uzbek."""
        descriptions = {
            'high': f"⚠️ {drug1_name} ({cat1}) va {drug2_name} ({cat2}) o'rtasida yuqori xavfli o'zaro ta'sir aniqlandi. Bu kombinatsiya jiddiy sog'liq muammolariga olib kelishi mumkin.",
            'medium': f"⚡ {drug1_name} ({cat1}) va {drug2_name} ({cat2}) o'rtasida o'rtacha xavfli o'zaro ta'sir mavjud bo'lishi mumkin. Ehtiyotkorlik bilan qo'llang.",
            'low': f"ℹ️ {drug1_name} ({cat1}) va {drug2_name} ({cat2}) o'rtasida past xavfli o'zaro ta'sir mavjud bo'lishi mumkin. Odatda xavfsiz, lekin kuzatish tavsiya etiladi."
        }
        return descriptions.get(severity, f"{drug1_name} va {drug2_name} o'rtasidagi xavf darajasi aniqlanmadi.")
    
    def get_recommendation(self, severity):
        """Get generic recommendation based on severity level."""
        recommendations = {
            'high': "Shifokor bilan zudlik bilan maslahatlashing. Bu dorilarni birgalikda qo'llamang.",
            'medium': "Shifokor nazoratida qo'llang. Yon ta'sirlarni diqqat bilan kuzating.",
            'low': "Odatda xavfsiz kombinatsiya. Agar noodatiy alomatlar paydo bo'lsa, shifokorga murojaat qiling."
        }
        return recommendations.get(severity, "Shifokor bilan maslahatlashing.")
