"""
Flask Application — Drug Interaction Checker
Main entry point with all routes.
"""

from flask import Flask, render_template, request, jsonify
from interaction_checker import InteractionChecker
from nlp_utils import DrugNLP

app = Flask(__name__)

# Initialize components
checker = InteractionChecker()
nlp = DrugNLP()


@app.route('/')
def index():
    """Main page — drug interaction checker form."""
    all_drugs = nlp.get_all_drug_names()
    return render_template('index.html', all_drugs=all_drugs)


@app.route('/check', methods=['POST'])
def check_interactions():
    """Check drug interactions — accepts form data or JSON."""
    if request.is_json:
        data = request.get_json()
        drug_names = data.get('drugs', [])
        symptoms = data.get('symptoms', '')
    else:
        # Get drugs from form
        drug_names = request.form.getlist('drugs')
        symptoms = request.form.get('symptoms', '')
        # Also check for comma-separated input
        if not drug_names:
            drugs_input = request.form.get('drugs_input', '')
            drug_names = [d.strip() for d in drugs_input.split(',') if d.strip()]
    
    if len(drug_names) < 2:
        if request.is_json:
            return jsonify({'error': "Kamida 2 ta dori nomini kiriting."}), 400
        return render_template('index.html', 
                             error="Kamida 2 ta dori nomini kiriting.",
                             all_drugs=nlp.get_all_drug_names())
    
    # Run interaction check
    results = checker.check_interactions(drug_names, symptoms=symptoms)
    
    if request.is_json:
        # Clean drug_info for JSON serialization
        for drug in results['resolved_drugs']:
            drug['drug_info'] = {
                'name': drug['drug_info']['name'],
                'generic_name': drug['drug_info']['generic_name'],
                'category': drug['drug_info']['category'],
                'description': drug['drug_info']['description']
            }
        return jsonify(results)
    
    return render_template('results.html', results=results)


@app.route('/api/search')
def search_drugs():
    """Drug search/autocomplete API."""
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify([])
    
    results = nlp.search_drugs(query, limit=8)
    return jsonify(results)


@app.route('/api/drug/<drug_id>')
def get_drug_info(drug_id):
    """Get detailed drug information."""
    drug = nlp.get_drug_info(drug_id)
    if drug:
        return jsonify(drug)
    return jsonify({'error': 'Dori topilmadi'}), 404


@app.route('/about')
def about():
    """About page."""
    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True, port=5000)
