class ModelVisualizationApp {
    constructor() {
        this.selectedModels = [];
        this.modelCards = [];
        this.comparePanel = null;
        this.maxSelections = 2;
        
        this.init();
    }

    init() {
        this.comparePanel = new ComparePanel('tabContent');
        this.renderModelCards();
        this.bindEvents();
    }

    renderModelCards() {
        const grid = document.getElementById('modelsGrid');
        if (!grid) return;

        grid.innerHTML = '';

        Object.values(MODELS_DATA).forEach(modelData => {
            const card = new ModelCard(
                modelData,
                this.onModelSelect.bind(this),
                this.onModelDeselect.bind(this)
            );
            this.modelCards.push(card);
            grid.appendChild(card.render());
        });
    }

    onModelSelect(modelData) {
        if (this.selectedModels.length >= this.maxSelections) {
            this.showNotification(`最多只能选择 ${this.maxSelections} 个模型进行对比`);
            return false;
        }

        if (this.selectedModels.find(m => m.name === modelData.name)) {
            return false;
        }

        this.selectedModels.push(modelData);
        this.updateComparisonSection();
        return true;
    }

    onModelDeselect(modelData) {
        this.selectedModels = this.selectedModels.filter(m => m.name !== modelData.name);
        this.updateComparisonSection();
    }

    updateComparisonSection() {
        const comparisonSection = document.getElementById('comparisonSection');
        
        if (this.selectedModels.length > 0) {
            comparisonSection.style.display = 'block';
            this.comparePanel.setModels(this.selectedModels);
        } else {
            comparisonSection.style.display = 'none';
        }
    }

    bindEvents() {
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const tab = e.target.dataset.tab;
                this.switchTab(tab);
            });
        });
    }

    switchTab(tabName) {
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.remove('active');
            if (btn.dataset.tab === tabName) {
                btn.classList.add('active');
            }
        });

        this.comparePanel.setActiveTab(tabName);
    }

    showNotification(message, type = 'warning') {
        const notification = document.createElement('div');
        notification.className = `notification ${type}`;
        notification.textContent = message;
        
        document.body.appendChild(notification);
        
        notification.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 15px 25px;
            border-radius: 8px;
            color: white;
            font-size: 14px;
            z-index: 10000;
            animation: slideIn 0.3s ease;
            ${type === 'warning' ? 'background: #f39c12;' : ''}
            ${type === 'error' ? 'background: #e74c3c;' : ''}
            ${type === 'success' ? 'background: #2ecc71;' : ''}
        `;

        setTimeout(() => {
            notification.style.animation = 'slideOut 0.3s ease';
            setTimeout(() => {
                notification.remove();
            }, 300);
        }, 3000);
    }
}

const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

document.addEventListener('DOMContentLoaded', () => {
    new ModelVisualizationApp();
});
