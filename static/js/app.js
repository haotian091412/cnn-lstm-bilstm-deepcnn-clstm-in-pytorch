class EmbeddingVisualizer {
    constructor() {
        this.apiBase = '';
        this.currentData = null;
        this.isCompareMode = false;
        this.colorBy = 'label';
        this.plotDiv = document.getElementById('embedding-plot');
        this.loadingOverlay = document.getElementById('loading-overlay');
        this.detailsPanel = document.getElementById('details-panel');
        this.hoverTooltip = document.getElementById('hover-tooltip');
        
        this.init();
    }

    init() {
        this.bindEvents();
        this.checkApiHealth();
    }

    bindEvents() {
        const modeSelect = document.getElementById('mode-select');
        modeSelect.addEventListener('change', (e) => {
            this.isCompareMode = e.target.value === 'compare';
            this.toggleModeUI();
        });

        const reductionMethod = document.getElementById('reduction-method');
        reductionMethod.addEventListener('change', (e) => {
            const tsneParams = document.getElementById('tsne-params');
            tsneParams.style.display = e.target.value === 'tsne' ? 'block' : 'none';
        });

        const perplexitySlider = document.getElementById('perplexity');
        const perplexityValue = document.getElementById('perplexity-value');
        perplexitySlider.addEventListener('input', (e) => {
            perplexityValue.textContent = e.target.value;
        });

        const colorByRadios = document.querySelectorAll('input[name="color-by"]');
        colorByRadios.forEach(radio => {
            radio.addEventListener('change', (e) => {
                this.colorBy = e.target.value;
                if (this.currentData) {
                    this.updatePlot();
                }
            });
        });

        document.getElementById('visualize-btn').addEventListener('click', () => {
            this.fetchAndVisualize();
        });

        document.getElementById('clear-btn').addEventListener('click', () => {
            this.clearVisualization();
        });

        document.getElementById('close-details').addEventListener('click', () => {
            this.detailsPanel.style.display = 'none';
        });

        this.plotDiv.addEventListener('plotly_hover', (data) => {
            this.handleHover(data);
        });

        this.plotDiv.addEventListener('plotly_unhover', () => {
            this.hideTooltip();
        });

        this.plotDiv.addEventListener('plotly_click', (data) => {
            this.handleClick(data);
        });

        document.addEventListener('mousemove', (e) => {
            this.updateTooltipPosition(e);
        });
    }

    toggleModeUI() {
        const singleModelGroup = document.getElementById('single-model-group');
        const compareModelsGroup = document.getElementById('compare-models-group');
        const colorByModel = document.getElementById('color-by-model');

        if (this.isCompareMode) {
            singleModelGroup.style.display = 'none';
            compareModelsGroup.style.display = 'block';
            colorByModel.style.display = 'inline';
        } else {
            singleModelGroup.style.display = 'block';
            compareModelsGroup.style.display = 'none';
            colorByModel.style.display = 'none';
        }
    }

    async checkApiHealth() {
        try {
            const response = await fetch(`${this.apiBase}/api/health`);
            const data = await response.json();
            if (data.success) {
                console.log('API is healthy:', data);
            }
        } catch (error) {
            console.error('API health check failed:', error);
        }
    }

    showLoading() {
        this.loadingOverlay.style.display = 'flex';
    }

    hideLoading() {
        this.loadingOverlay.style.display = 'none';
    }

    getSelectedModels() {
        if (this.isCompareMode) {
            const checkboxes = document.querySelectorAll('.model-checkbox:checked');
            return Array.from(checkboxes).map(cb => cb.value);
        } else {
            return [document.getElementById('model-select').value];
        }
    }

    async fetchAndVisualize() {
        const models = this.getSelectedModels();
        const dataset = document.getElementById('dataset-select').value;
        const reductionMethod = document.getElementById('reduction-method').value;
        const maxSamples = parseInt(document.getElementById('max-samples').value);
        const perplexity = parseInt(document.getElementById('perplexity').value);

        if (models.length === 0) {
            alert('Please select at least one model');
            return;
        }

        this.showLoading();

        try {
            let url, body;
            
            if (this.isCompareMode && models.length > 1) {
                url = `${this.apiBase}/api/embeddings/compare`;
                body = JSON.stringify({
                    models: models,
                    dataset: dataset,
                    reduction_method: reductionMethod,
                    max_samples: maxSamples,
                    perplexity: perplexity
                });
            } else {
                url = `${this.apiBase}/api/embeddings/visualize`;
                body = JSON.stringify({
                    model: models[0],
                    dataset: dataset,
                    reduction_method: reductionMethod,
                    max_samples: maxSamples,
                    perplexity: perplexity
                });
            }

            const response = await fetch(url, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: body
            });

            const data = await response.json();

            if (data.success) {
                this.currentData = data;
                this.updateInfoPanel(data);
                this.updateLegend(data);
                this.createPlot(data);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            console.error('Fetch error:', error);
            alert('Failed to fetch visualization data. Please check the server.');
        } finally {
            this.hideLoading();
        }
    }

    updateInfoPanel(data) {
        const infoContent = document.getElementById('info-content');
        
        let modelInfo = '';
        if (data.models) {
            modelInfo = data.models.join(', ');
        } else {
            modelInfo = data.model;
        }

        const statsHtml = `
            <div class="info-stat">
                <span class="label">Model(s):</span>
                <span class="value">${modelInfo}</span>
            </div>
            <div class="info-stat">
                <span class="label">Dataset:</span>
                <span class="value">${data.dataset}</span>
            </div>
            <div class="info-stat">
                <span class="label">Reduction:</span>
                <span class="value">${data.reduction_method.toUpperCase()}</span>
            </div>
            <div class="info-stat">
                <span class="label">Samples:</span>
                <span class="value">${data.total_samples}</span>
            </div>
            ${data.embedding_dim ? `
            <div class="info-stat">
                <span class="label">Embedding Dim:</span>
                <span class="value">${data.embedding_dim}</span>
            </div>
            ` : ''}
        `;
        
        infoContent.innerHTML = statsHtml;
    }

    updateLegend(data) {
        const legendContent = document.getElementById('legend-content');
        
        if (data.label_stats) {
            let legendHtml = '<div class="legend-items">';
            
            for (const [label, stats] of Object.entries(data.label_stats)) {
                legendHtml += `
                    <div class="legend-item">
                        <div class="legend-color" style="background-color: ${stats.color}"></div>
                        <span class="legend-label">${label}</span>
                        <span class="legend-count">(${stats.count})</span>
                    </div>
                `;
            }
            
            legendHtml += '</div>';
            legendContent.innerHTML = legendHtml;
        } else if (data.model_color_map) {
            let legendHtml = '<div class="legend-items">';
            
            for (const [model, color] of Object.entries(data.model_color_map)) {
                legendHtml += `
                    <div class="legend-item">
                        <div class="legend-color" style="background-color: ${color}"></div>
                        <span class="legend-label">${model}</span>
                    </div>
                `;
            }
            
            legendHtml += '</div>';
            legendContent.innerHTML = legendHtml;
        }
    }

    createPlot(data) {
        const points = data.points;
        
        const traces = this.prepareTraces(points, data);
        
        const layout = {
            title: {
                text: `Embedding Space Visualization (${data.reduction_method.toUpperCase()})`,
                font: {
                    size: 16,
                    color: '#4a5568'
                }
            },
            xaxis: {
                title: 'Dimension 1',
                showgrid: true,
                gridcolor: '#e2e8f0',
                zerolinecolor: '#cbd5e0'
            },
            yaxis: {
                title: 'Dimension 2',
                showgrid: true,
                gridcolor: '#e2e8f0',
                zerolinecolor: '#cbd5e0'
            },
            hovermode: 'closest',
            showlegend: false,
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            margin: {
                l: 60,
                r: 20,
                t: 60,
                b: 60
            }
        };

        const config = {
            responsive: true,
            displayModeBar: true,
            displaylogo: false,
            modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d']
        };

        Plotly.newPlot(this.plotDiv, traces, layout, config);
    }

    prepareTraces(points, data) {
        const traces = [];
        const groups = {};

        if (this.colorBy === 'label') {
            points.forEach((point, index) => {
                const label = point.label;
                if (!groups[label]) {
                    let color = '#1f77b4';
                    if (point.label_color) {
                        color = point.label_color;
                    } else if (point.color) {
                        color = point.color;
                    } else if (data.label_stats && data.label_stats[label]) {
                        color = data.label_stats[label].color;
                    } else if (data.label_color_map && data.label_color_map[label]) {
                        color = data.label_color_map[label];
                    }
                    groups[label] = {
                        x: [],
                        y: [],
                        texts: [],
                        labels: [],
                        ids: [],
                        models: [],
                        color: color
                    };
                }
                groups[label].x.push(point.x);
                groups[label].y.push(point.y);
                groups[label].texts.push(point.text);
                groups[label].labels.push(point.label);
                groups[label].ids.push(index);
                groups[label].models.push(point.model || '');
            });
        } else {
            points.forEach((point, index) => {
                const model = point.model || 'Unknown';
                if (!groups[model]) {
                    groups[model] = {
                        x: [],
                        y: [],
                        texts: [],
                        labels: [],
                        ids: [],
                        models: [],
                        color: point.model_color || (data.model_color_map && data.model_color_map[model] ? data.model_color_map[model] : '#ff7f0e')
                    };
                }
                groups[model].x.push(point.x);
                groups[model].y.push(point.y);
                groups[model].texts.push(point.text);
                groups[model].labels.push(point.label);
                groups[model].ids.push(index);
                groups[model].models.push(model);
            });
        }

        for (const [name, group] of Object.entries(groups)) {
            const hoverTexts = group.texts.map((text, i) => {
                let hoverText = `<b>${group.labels[i]}</b><br>`;
                if (group.models[i]) {
                    hoverText += `<i>${group.models[i]}</i><br>`;
                }
                hoverText += `${this.truncateText(text, 100)}`;
                return hoverText;
            });

            traces.push({
                x: group.x,
                y: group.y,
                mode: 'markers',
                type: 'scatter',
                name: name,
                text: hoverTexts,
                hoverinfo: 'text',
                marker: {
                    size: 8,
                    color: group.color,
                    opacity: 0.8,
                    line: {
                        width: 1,
                        color: 'white'
                    }
                },
                customdata: group.ids.map((id, i) => ({
                    id: id,
                    pointIndex: i,
                    groupName: name
                }))
            });
        }

        return traces;
    }

    updatePlot() {
        if (!this.currentData) return;
        this.createPlot(this.currentData);
    }

    clearVisualization() {
        Plotly.purge(this.plotDiv);
        this.currentData = null;
        this.detailsPanel.style.display = 'none';
        
        document.getElementById('info-content').innerHTML = '<p>Select parameters and click "Visualize" to start.</p>';
        document.getElementById('legend-content').innerHTML = '<p class="no-data">No visualization data yet.</p>';
    }

    handleHover(data) {
        if (!data.points || data.points.length === 0) return;
        
        const pointData = data.points[0];
        const customData = pointData.customdata;
        const pointIndex = customData.pointIndex;
        const groupName = customData.groupName;
        
        let point;
        if (this.colorBy === 'label') {
            point = this.currentData.points.find(p => p.label === groupName);
        } else {
            point = this.currentData.points.find(p => p.model === groupName);
        }
        
        if (!point) {
            const groupPoints = this.currentData.points.filter(p => 
                this.colorBy === 'label' ? p.label === groupName : p.model === groupName
            );
            if (groupPoints && groupPoints[pointIndex]) {
                point = groupPoints[pointIndex];
            }
        }
        
        if (point) {
            this.showTooltip(point.label, point.text);
        }
    }

    handleClick(data) {
        if (!data.points || data.points.length === 0) return;
        
        const pointData = data.points[0];
        const customData = pointData.customdata;
        const pointIndex = customData.pointIndex;
        const groupName = customData.groupName;
        
        let point;
        const groupPoints = this.currentData.points.filter(p => 
            this.colorBy === 'label' ? p.label === groupName : p.model === groupName
        );
        
        if (groupPoints && groupPoints[pointIndex]) {
            point = groupPoints[pointIndex];
        }
        
        if (point) {
            this.showDetails(point);
        }
    }

    showTooltip(label, text) {
        const tooltip = this.hoverTooltip;
        const tooltipLabel = document.getElementById('tooltip-label');
        const tooltipText = document.getElementById('tooltip-text');
        
        tooltipLabel.textContent = label;
        tooltipText.textContent = this.truncateText(text, 80);
        tooltip.style.display = 'block';
    }

    hideTooltip() {
        this.hoverTooltip.style.display = 'none';
    }

    updateTooltipPosition(e) {
        if (this.hoverTooltip.style.display === 'none') return;
        
        const tooltip = this.hoverTooltip;
        const x = e.clientX + 15;
        const y = e.clientY + 15;
        
        tooltip.style.left = `${x}px`;
        tooltip.style.top = `${y}px`;
    }

    showDetails(point) {
        const detailId = document.getElementById('detail-id');
        const detailLabel = document.getElementById('detail-label');
        const detailModel = document.getElementById('detail-model');
        const detailModelItem = document.getElementById('detail-model-item');
        const detailCoords = document.getElementById('detail-coords');
        const detailText = document.getElementById('detail-text');
        
        detailId.textContent = point.id;
        detailLabel.textContent = point.label;
        detailCoords.textContent = `(${point.x.toFixed(4)}, ${point.y.toFixed(4)})`;
        detailText.textContent = point.text;
        
        if (point.model) {
            detailModel.textContent = point.model;
            detailModelItem.style.display = 'flex';
        } else {
            detailModelItem.style.display = 'none';
        }
        
        this.detailsPanel.style.display = 'block';
    }

    truncateText(text, maxLength) {
        if (!text) return '';
        if (text.length <= maxLength) return text;
        return text.substring(0, maxLength) + '...';
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new EmbeddingVisualizer();
});
