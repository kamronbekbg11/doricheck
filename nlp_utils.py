"""
NLP Utilities for Drug Name Processing
- Fuzzy matching for misspelled drug names
- Brand name to generic name resolution
- Text normalization
"""

import json
import os
from fuzzywuzzy import fuzz, process


class DrugNLP:
    def __init__(self, drugs_path=None):
        if drugs_path is None:
            drugs_path = os.path.join(os.path.dirname(__file__), 'data', 'drugs.json')
        
        with open(drugs_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.drugs = {d['id']: d for d in data['drugs']}
        self._build_name_index()
    
    def _build_name_index(self):
        """Build an index mapping all known names (generic, brand) to drug IDs."""
        self.name_to_id = {}
        self.all_names = []
        
        for drug_id, drug in self.drugs.items():
            # Map generic name
            generic = drug['generic_name'].lower()
            self.name_to_id[generic] = drug_id
            self.all_names.append(generic)
            
            # Map primary name
            primary = drug['name'].lower()
            self.name_to_id[primary] = drug_id
            if primary not in self.all_names:
                self.all_names.append(primary)
            
            # Map brand names
            for brand in drug.get('brand_names', []):
                brand_lower = brand.lower()
                self.name_to_id[brand_lower] = drug_id
                if brand_lower not in self.all_names:
                    self.all_names.append(brand_lower)
            
            # Map drug ID itself
            self.name_to_id[drug_id.lower()] = drug_id
    
    def normalize_name(self, name):
        """Normalize a drug name: lowercase, strip whitespace."""
        if not name:
            return ""
        return name.strip().lower()
    
    def resolve_drug(self, query, threshold=65):
        """
        Resolve a drug query to a drug ID.
        Uses exact matching first, then fuzzy matching.
        
        Returns: (drug_id, drug_info, confidence) or (None, None, 0)
        """
        normalized = self.normalize_name(query)
        
        if not normalized:
            return None, None, 0
        
        # Exact match
        if normalized in self.name_to_id:
            drug_id = self.name_to_id[normalized]
            return drug_id, self.drugs[drug_id], 100
        
        # Fuzzy match
        result = process.extractOne(normalized, self.all_names, scorer=fuzz.ratio)
        if result and result[1] >= threshold:
            matched_name = result[0]
            drug_id = self.name_to_id[matched_name]
            return drug_id, self.drugs[drug_id], result[1]
        
        return None, None, 0
    
    def search_drugs(self, query, limit=10):
        """
        Search for drugs matching a query string.
        Returns a list of matching drugs with relevance scores.
        """
        normalized = self.normalize_name(query)
        if not normalized or len(normalized) < 1:
            return []
        
        results = []
        seen_ids = set()
        
        # First pass: prefix matching (prioritized)
        for name, drug_id in self.name_to_id.items():
            if name.startswith(normalized) and drug_id not in seen_ids:
                seen_ids.add(drug_id)
                drug = self.drugs[drug_id]
                results.append({
                    'id': drug_id,
                    'name': drug['name'],
                    'generic_name': drug['generic_name'],
                    'category': drug['category'],
                    'score': 100
                })
        
        # Second pass: contains matching
        if len(results) < limit:
            for name, drug_id in self.name_to_id.items():
                if normalized in name and drug_id not in seen_ids:
                    seen_ids.add(drug_id)
                    drug = self.drugs[drug_id]
                    results.append({
                        'id': drug_id,
                        'name': drug['name'],
                        'generic_name': drug['generic_name'],
                        'category': drug['category'],
                        'score': 80
                    })
        
        # Third pass: fuzzy matching
        if len(results) < limit and len(normalized) >= 3:
            fuzzy_results = process.extract(normalized, self.all_names, scorer=fuzz.ratio, limit=limit)
            for result in fuzzy_results:
                match_name = result[0]
                score = result[1]
                if score >= 50:
                    drug_id = self.name_to_id[match_name]
                    if drug_id not in seen_ids:
                        seen_ids.add(drug_id)
                        drug = self.drugs[drug_id]
                        results.append({
                            'id': drug_id,
                            'name': drug['name'],
                            'generic_name': drug['generic_name'],
                            'category': drug['category'],
                            'score': score
                        })
        
        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:limit]
    
    def get_drug_info(self, drug_id):
        """Get full drug information by ID."""
        return self.drugs.get(drug_id)
    
    def get_all_drug_names(self):
        """Get a list of all primary drug names for autocomplete."""
        return [drug['name'] for drug in self.drugs.values()]
