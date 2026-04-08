"""
Core Drug Interaction Checking Engine
Combines database lookups with ML-based predictions.
"""

import json
import os
from itertools import combinations
from nlp_utils import DrugNLP
from ml_model import DrugInteractionModel
from ai_analyzer import DrugAIAnalyzer


class InteractionChecker:
    def __init__(self):
        self.nlp = DrugNLP()
        self.ml_model = DrugInteractionModel()
        self.ai_analyzer = DrugAIAnalyzer()
        self._load_interactions()
    
    def _load_interactions(self):
        """Load the drug interactions database."""
        interactions_path = os.path.join(os.path.dirname(__file__), 'data', 'drug_interactions.json')
        with open(interactions_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Build a lookup dictionary
        self.interactions = {}
        for interaction in data['interactions']:
            key = self._make_key(interaction['drug1'], interaction['drug2'])
            self.interactions[key] = interaction
    
    def _make_key(self, drug1_id, drug2_id):
        """Create a consistent key for a drug pair (alphabetically sorted)."""
        pair = sorted([drug1_id.lower(), drug2_id.lower()])
        return f"{pair[0]}|{pair[1]}"
    
    def check_interactions(self, drug_names, symptoms=""):
        """
        Check all pairwise interactions between a list of drug names.
        
        Args:
            drug_names: List of drug name strings
            symptoms: Optional patient symptoms/conditions text
        
        Returns:
            dict with 'resolved_drugs', 'interactions', 'summary'
        """
        # Step 1: Resolve drug names using NLP
        resolved_drugs = []
        unresolved = []
        
        for name in drug_names:
            drug_id, drug_info, confidence = self.nlp.resolve_drug(name)
            if drug_id:
                resolved_drugs.append({
                    'input_name': name,
                    'drug_id': drug_id,
                    'drug_info': drug_info,
                    'confidence': confidence
                })
            else:
                unresolved.append(name)
        
        # Step 2: Check all pairwise combinations
        found_interactions = []
        ml_predictions = []
        
        if len(resolved_drugs) >= 2:
            for drug_a, drug_b in combinations(resolved_drugs, 2):
                key = self._make_key(drug_a['drug_id'], drug_b['drug_id'])
                
                if key in self.interactions:
                    # Known interaction found in database
                    interaction = self.interactions[key].copy()
                    interaction['drug1_name'] = drug_a['drug_info']['name']
                    interaction['drug2_name'] = drug_b['drug_info']['name']
                    interaction['source'] = 'database'
                    found_interactions.append(interaction)
                else:
                    # Use ML model to predict
                    cat1 = drug_a['drug_info']['category']
                    cat2 = drug_b['drug_info']['category']
                    prediction = self.ml_model.predict_risk(cat1, cat2)
                    
                    if prediction['severity'] != 'low' or prediction['confidence'] > 70:
                        ml_prediction = {
                            'drug1': drug_a['drug_id'],
                            'drug2': drug_b['drug_id'],
                            'drug1_name': drug_a['drug_info']['name'],
                            'drug2_name': drug_b['drug_info']['name'],
                            'severity': prediction['severity'],
                            'confidence': prediction['confidence'],
                            'probabilities': prediction['probabilities'],
                            'effect': self.ml_model.get_risk_description(
                                prediction['severity'],
                                cat1, cat2,
                                drug_a['drug_info']['name'],
                                drug_b['drug_info']['name']
                            ),
                            'recommendation': self.ml_model.get_recommendation(prediction['severity']),
                            'source': 'ml_prediction',
                            'type': 'bashorat (ML model)'
                        }
                        ml_predictions.append(ml_prediction)
        
        # Step 3: AI Analysis
        ai_analysis = None
        if len(resolved_drugs) >= 2:
            drug_names_for_ai = [d['drug_info']['name'] for d in resolved_drugs]
            ai_analysis = self.ai_analyzer.analyze(drug_names_for_ai, symptoms=symptoms)
        
        # Step 4: Generate summary
        summary = self._generate_summary(found_interactions, ml_predictions, resolved_drugs, unresolved)
        
        return {
            'resolved_drugs': resolved_drugs,
            'unresolved_drugs': unresolved,
            'interactions': found_interactions,
            'ml_predictions': ml_predictions,
            'ai_analysis': ai_analysis,
            'summary': summary
        }
    
    def _generate_summary(self, interactions, ml_predictions, resolved_drugs, unresolved):
        """Generate a summary of the check results."""
        total_drugs = len(resolved_drugs)
        total_interactions = len(interactions)
        total_predictions = len(ml_predictions)
        
        high_count = sum(1 for i in interactions if i['severity'] == 'high')
        medium_count = sum(1 for i in interactions if i['severity'] == 'medium')
        low_count = sum(1 for i in interactions if i['severity'] == 'low')
        
        high_count += sum(1 for p in ml_predictions if p['severity'] == 'high')
        medium_count += sum(1 for p in ml_predictions if p['severity'] == 'medium')
        low_count += sum(1 for p in ml_predictions if p['severity'] == 'low')
        
        # Overall risk level
        if high_count > 0:
            overall_risk = 'high'
            overall_risk_uz = 'Yuqori xavf'
            overall_message = f"⚠️ {high_count} ta yuqori xavfli o'zaro ta'sir aniqlandi! Shifokor bilan zudlik bilan maslahatlashing."
        elif medium_count > 0:
            overall_risk = 'medium'
            overall_risk_uz = "O'rtacha xavf"
            overall_message = f"⚡ {medium_count} ta o'rtacha xavfli o'zaro ta'sir aniqlandi. Ehtiyotkorlik bilan qo'llang."
        elif low_count > 0:
            overall_risk = 'low'
            overall_risk_uz = 'Past xavf'
            overall_message = f"ℹ️ {low_count} ta past xavfli o'zaro ta'sir aniqlandi. Odatda xavfsiz."
        else:
            overall_risk = 'safe'
            overall_risk_uz = 'Xavfsiz'
            overall_message = "✅ Aniqlangan dorilar o'rtasida ma'lum o'zaro ta'sir topilmadi."
        
        return {
            'total_drugs': total_drugs,
            'total_interactions': total_interactions + total_predictions,
            'high_count': high_count,
            'medium_count': medium_count,
            'low_count': low_count,
            'overall_risk': overall_risk,
            'overall_risk_uz': overall_risk_uz,
            'overall_message': overall_message,
            'unresolved_count': len(unresolved)
        }
