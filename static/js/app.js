/**
 * DoriCheck AI — Frontend JavaScript
 * Drug search autocomplete & dynamic chip management
 */

document.addEventListener('DOMContentLoaded', () => {
    const searchInput = document.getElementById('drug-search');
    const searchDropdown = document.getElementById('search-results');
    const drugChips = document.getElementById('drug-chips');
    const hiddenInputs = document.getElementById('hidden-inputs');
    const noDrugsText = document.getElementById('no-drugs-text');
    const drugCount = document.getElementById('drug-count');
    const btnCheck = document.getElementById('btn-check');
    const checkerForm = document.getElementById('checker-form');

    // Only run on the main page
    if (!searchInput) return;

    let selectedDrugs = [];
    let searchTimeout = null;

    // ====== SEARCH ======
    searchInput.addEventListener('input', (e) => {
        const query = e.target.value.trim();
        
        if (searchTimeout) clearTimeout(searchTimeout);
        
        if (query.length < 1) {
            hideDropdown();
            return;
        }

        searchTimeout = setTimeout(() => {
            fetchDrugs(query);
        }, 200); // 200ms debounce
    });

    searchInput.addEventListener('focus', () => {
        const query = searchInput.value.trim();
        if (query.length >= 1) {
            fetchDrugs(query);
        }
    });

    // Close dropdown on outside click
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.search-input-wrapper')) {
            hideDropdown();
        }
    });

    // Keyboard navigation
    searchInput.addEventListener('keydown', (e) => {
        const items = searchDropdown.querySelectorAll('.search-item');
        const active = searchDropdown.querySelector('.search-item.active-item');
        
        if (e.key === 'ArrowDown') {
            e.preventDefault();
            if (!active && items.length > 0) {
                items[0].classList.add('active-item');
            } else if (active) {
                const next = active.nextElementSibling;
                active.classList.remove('active-item');
                if (next && next.classList.contains('search-item')) {
                    next.classList.add('active-item');
                } else if (items.length > 0) {
                    items[0].classList.add('active-item');
                }
            }
        } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            if (active) {
                const prev = active.previousElementSibling;
                active.classList.remove('active-item');
                if (prev && prev.classList.contains('search-item')) {
                    prev.classList.add('active-item');
                } else if (items.length > 0) {
                    items[items.length - 1].classList.add('active-item');
                }
            }
        } else if (e.key === 'Enter') {
            e.preventDefault();
            if (active) {
                const drugId = active.dataset.id;
                const drugName = active.dataset.name;
                addDrug(drugId, drugName);
            }
        } else if (e.key === 'Escape') {
            hideDropdown();
        }
    });

    async function fetchDrugs(query) {
        try {
            const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
            const results = await response.json();
            renderDropdown(results);
        } catch (err) {
            console.error('Search error:', err);
        }
    }

    function renderDropdown(results) {
        if (results.length === 0) {
            searchDropdown.innerHTML = '<div class="search-no-results">Dori topilmadi</div>';
            searchDropdown.classList.add('active');
            return;
        }

        // Filter out already-selected drugs
        const filtered = results.filter(r => !selectedDrugs.find(d => d.id === r.id));

        if (filtered.length === 0) {
            searchDropdown.innerHTML = '<div class="search-no-results">Barcha natijalar allaqachon tanlangan</div>';
            searchDropdown.classList.add('active');
            return;
        }

        searchDropdown.innerHTML = filtered.map(drug => `
            <div class="search-item" data-id="${drug.id}" data-name="${drug.name}">
                <div>
                    <div class="search-item-name">${drug.name}</div>
                    <div class="search-item-generic">${drug.generic_name}</div>
                </div>
                <span class="search-item-category">${drug.category}</span>
            </div>
        `).join('');

        // Add click handlers
        searchDropdown.querySelectorAll('.search-item').forEach(item => {
            item.addEventListener('click', () => {
                addDrug(item.dataset.id, item.dataset.name);
            });
        });

        searchDropdown.classList.add('active');
    }

    function hideDropdown() {
        searchDropdown.classList.remove('active');
    }

    // ====== DRUG CHIPS ======
    function addDrug(id, name) {
        // Check if already selected
        if (selectedDrugs.find(d => d.id === id)) {
            return;
        }

        selectedDrugs.push({ id, name });
        updateUI();
        searchInput.value = '';
        hideDropdown();
        searchInput.focus();
    }

    function removeDrug(id) {
        selectedDrugs = selectedDrugs.filter(d => d.id !== id);
        updateUI();
    }

    function updateUI() {
        // Update count
        drugCount.textContent = selectedDrugs.length;

        // Update chips
        if (selectedDrugs.length === 0) {
            drugChips.innerHTML = '<p class="no-drugs-text" id="no-drugs-text">Hali dori tanlanmagan. Yuqoridagi qidiruv maydonidan dori qo\'shing.</p>';
            drugChips.classList.remove('has-drugs');
        } else {
            drugChips.classList.add('has-drugs');
            drugChips.innerHTML = selectedDrugs.map(drug => `
                <div class="drug-chip" data-id="${drug.id}">
                    <span>💊 ${drug.name}</span>
                    <button type="button" class="chip-remove" onclick="window.removeDrugChip('${drug.id}')" title="Olib tashlash">✕</button>
                </div>
            `).join('');
        }

        // Update hidden inputs
        hiddenInputs.innerHTML = selectedDrugs.map(drug => 
            `<input type="hidden" name="drugs" value="${drug.name}">`
        ).join('');

        // Update button state
        btnCheck.disabled = selectedDrugs.length < 2;
    }

    // Global function for chip removal
    window.removeDrugChip = (id) => {
        removeDrug(id);
    };

    // ====== FORM SUBMIT ======
    if (checkerForm) {
        checkerForm.addEventListener('submit', (e) => {
            if (selectedDrugs.length < 2) {
                e.preventDefault();
                return;
            }
            
            btnCheck.classList.add('loading');
            btnCheck.disabled = true;
        });
    }
});
