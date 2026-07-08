// ===== Navigation =====
document.addEventListener('DOMContentLoaded', () => {
    const navItems = document.querySelectorAll('.nav-item');
    const pages = document.querySelectorAll('.page');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const targetPage = item.dataset.page;

            navItems.forEach(n => n.classList.remove('active'));
            item.classList.add('active');

            pages.forEach(p => p.classList.remove('active'));
            document.getElementById('page-' + targetPage).classList.add('active');

            // Trigger animations for the new page
            animatePage(targetPage);
        });
    });

    // Initial animations
    animatePage('dashboard');
    loadSampleImages();
    buildClassDist();
});

// ===== Page Animations =====
function animatePage(page) {
    switch(page) {
        case 'dashboard':
            animateDiagnosisChart();
            animateRiskChart();
            animateROCComparison();
            animateFusionComparison();
            break;
        case 'dataset':
            buildClassDist();
            break;
    }
}

// ===== Diagnosis Chart =====
function animateDiagnosisChart() {
    const data = [
        { label: 'E1 Clinical', value: 0.727, color: 'blue' },
        { label: 'E2 Image', value: 1.000, color: 'green' },
        { label: 'E3 Multimodal', value: 0.953, color: 'purple' },
    ];

    const container = document.getElementById('diagnosis-chart');
    container.innerHTML = '';

    data.forEach((d, i) => {
        const row = document.createElement('div');
        row.className = 'bar-row';
        row.innerHTML = `
            <span class="bar-label">${d.label}</span>
            <div class="bar-track">
                <div class="bar-fill ${d.color}" style="width: 0%"></div>
            </div>
        `;
        container.appendChild(row);

        setTimeout(() => {
            row.querySelector('.bar-fill').style.width = (d.value * 100) + '%';
            row.querySelector('.bar-fill').textContent = d.value.toFixed(3);
        }, 100 + i * 150);
    });
}

// ===== Risk Chart =====
function animateRiskChart() {
    const data = [
        { label: 'E4 Image', value: 1.000, color: 'green' },
        { label: 'E5 Multimodal', value: 0.673, color: 'amber' },
    ];

    const container = document.getElementById('risk-chart');
    container.innerHTML = '';

    data.forEach((d, i) => {
        const row = document.createElement('div');
        row.className = 'bar-row';
        row.innerHTML = `
            <span class="bar-label">${d.label}</span>
            <div class="bar-track">
                <div class="bar-fill ${d.color}" style="width: 0%"></div>
            </div>
        `;
        container.appendChild(row);

        setTimeout(() => {
            row.querySelector('.bar-fill').style.width = (d.value * 100) + '%';
            row.querySelector('.bar-fill').textContent = d.value.toFixed(3);
        }, 100 + i * 150);
    });
}

// ===== ROC Comparison =====
function animateROCComparison() {
    const data = [
        { name: 'E1 Clinical', value: '0.727', task: 'Diagnosis', best: false },
        { name: 'E2 Image', value: '1.000', task: 'Diagnosis', best: true },
        { name: 'E3 Multimodal', value: '0.953', task: 'Diagnosis', best: false },
        { name: 'E4 Image Risk', value: '1.000', task: 'Risk Strat.', best: true },
        { name: 'E5 MM Risk', value: '0.673', task: 'Risk Strat.', best: false },
    ];

    const container = document.getElementById('roc-comparison');
    container.innerHTML = '';

    data.forEach((d, i) => {
        const item = document.createElement('div');
        item.className = 'roc-item' + (d.best ? ' best' : '');
        item.innerHTML = `
            <div class="roc-name">${d.name}</div>
            <div class="roc-value">${d.value}</div>
            <div class="roc-task">${d.task}</div>
        `;
        item.style.opacity = '0';
        item.style.transform = 'translateY(10px)';
        container.appendChild(item);

        setTimeout(() => {
            item.style.transition = 'all 0.4s ease';
            item.style.opacity = '1';
            item.style.transform = 'translateY(0)';
        }, 100 + i * 100);
    });
}

// ===== Fusion Comparison =====
function animateFusionComparison() {
    const data = [
        { name: 'S1: Late Fusion', auc: '0.735', f1: '0.594', acc: '0.567', best: false },
        { name: 'S2: Attention Fusion', auc: '0.828', f1: '0.696', acc: '0.767', best: false },
        { name: 'S3: Early Fusion ⭐', auc: '0.953', f1: '0.865', acc: '0.917', best: true },
    ];

    const container = document.getElementById('fusion-comparison');
    container.innerHTML = '';

    data.forEach((d, i) => {
        const card = document.createElement('div');
        card.className = 'fusion-mini' + (d.best ? ' best' : '');
        card.innerHTML = `
            <h4>${d.name}</h4>
            <div class="fusion-mini-val">AUC: ${d.auc}</div>
            <div style="font-size:0.75rem;color:#64748b;margin-top:4px;">
                F1: ${d.f1} | Acc: ${d.acc}
            </div>
        `;
        container.appendChild(card);
    });
}

// ===== Sample Images =====
function loadSampleImages() {
    const sampleFiles = [
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P001_IMT.png',
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P003_IMT.png',
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P003_CCA_L1.png',
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P004_CCA_L1.png',
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P004_IMT.png',
        'clinical_carotid_dataset_v3/CAROTID_IMAGES/P005_IMT.png',
    ];

    const container = document.getElementById('sample-images');
    if (!container) return;

    sampleFiles.forEach(src => {
        const img = document.createElement('img');
        img.className = 'sample-img';
        img.src = src;
        img.alt = 'Carotid ultrasound';
        img.onerror = function() {
            this.style.background = '#e2e8f0';
            this.style.display = 'flex';
            this.style.alignItems = 'center';
            this.style.justifyContent = 'center';
            this.alt = '🖼️';
        };
        container.appendChild(img);
    });
}

// ===== Class Distribution =====
function buildClassDist() {
    const container = document.getElementById('class-dist');
    if (!container) return;

    const diagnosisData = {
        train: [
            { label: 'No Plaque', value: 164, cls: 'c0' },
            { label: 'Plaque', value: 76, cls: 'c1' },
        ],
        test: [
            { label: 'No Plaque', value: 41, cls: 'c0' },
            { label: 'Plaque', value: 19, cls: 'c1' },
        ]
    };

    const riskData = {
        train: [
            { label: 'Low', value: 22, cls: 'c0' },
            { label: 'Intermediate', value: 32, cls: 'c1' },
            { label: 'High', value: 22, cls: 'c2' },
        ],
        test: [
            { label: 'Low', value: 6, cls: 'c0' },
            { label: 'Intermediate', value: 8, cls: 'c1' },
            { label: 'High', value: 5, cls: 'c2' },
        ]
    };

    container.innerHTML = '';

    // Diagnosis
    ['diagnosis', 'risk'].forEach(type => {
        const data = type === 'diagnosis' ? diagnosisData : riskData;
        const title = type === 'diagnosis' ? 'Chẩn đoán (Diagnosis)' : 'Phân tầng nguy cơ (Risk)';

        ['train', 'test'].forEach(split => {
            const group = document.createElement('div');
            group.className = 'dist-group';

            const maxVal = Math.max(...data[split].map(d => d.value));
            const barsHTML = data[split].map(d => {
                const height = (d.value / maxVal) * 100;
                return `
                    <div class="dist-bar ${d.cls}" data-height="${height}" style="height: 0;">
                        <span class="dist-val">${d.value}</span>
                    </div>
                    <div class="dist-label">${d.label}</div>
                `;
            }).join('');

            group.innerHTML = `
                <h4>${title} — ${split.charAt(0).toUpperCase() + split.slice(1)}</h4>
                <div class="dist-bars">${barsHTML}</div>
            `;
            container.appendChild(group);
        });
    });

    // Animate bars
    setTimeout(() => {
        document.querySelectorAll('.dist-bar').forEach(bar => {
            bar.style.height = bar.dataset.height + '%';
        });
    }, 200);
}

// ===== Prediction Demo =====
document.getElementById('prediction-form')?.addEventListener('submit', (e) => {
    e.preventDefault();

    const age = parseFloat(document.getElementById('age').value);
    const sex = parseFloat(document.getElementById('sex').value);
    const lpa = parseFloat(document.getElementById('lpa').value);
    const apob = parseFloat(document.getElementById('apob').value);
    const ldl = parseFloat(document.getElementById('ldl').value);
    const trig = parseFloat(document.getElementById('trig').value);
    const chol = parseFloat(document.getElementById('chol').value);
    const nonhdl = parseFloat(document.getElementById('nonhdl').value);
    const imt = parseFloat(document.getElementById('imt').value);
    const risk = parseFloat(document.getElementById('risk').value);

    // Heuristic prediction based on clinical thresholds
    let plaqueScore = 0;
    let factors = [];

    // Age factor
    if (age >= 65) { plaqueScore += 0.2; factors.push('Tuổi cao (≥65)'); }
    else if (age >= 55) { plaqueScore += 0.1; factors.push('Tuổi trung bình (55-64)'); }

    // IMT factor
    if (imt >= 1.0) { plaqueScore += 0.3; factors.push('IMT cao (≥1.0mm)'); }
    else if (imt >= 0.9) { plaqueScore += 0.15; factors.push('IMT bình thường trên (0.9-1.0mm)'); }

    // LDL factor
    if (ldl >= 160) { plaqueScore += 0.15; factors.push('LDL cao (≥160)'); }
    else if (ldl >= 130) { plaqueScore += 0.05; factors.push('LDL bình thường trên (130-160)'); }

    // Cholesterol factor
    if (chol >= 200) { plaqueScore += 0.1; factors.push('Cholesterol cao (≥200)'); }

    // Triglyceride
    if (trig >= 150) { plaqueScore += 0.1; factors.push('Triglyceride cao (≥150)'); }

    // Sex factor
    if (sex === 1) { plaqueScore += 0.05; factors.push('Nam giới'); }

    // Risk score
    if (risk >= 0.5) { plaqueScore += 0.1; factors.push('Baseline risk cao'); }

    // Normalize to probability
    const probability = Math.min(Math.max(plaqueScore, 0.05), 0.95);
    const hasPlaque = probability >= 0.5;

    const resultContainer = document.getElementById('prediction-result');
    resultContainer.innerHTML = `
        <div class="prediction-output">
            <div class="pred-class ${hasPlaque ? 'plaque' : 'no-plaque'}">
                ${hasPlaque ? '⚠️ Có khả năng Xơ vữa (Plaque)' : '✅ Không phát hiện Xơ vữa (No Plaque)'}
            </div>

            <div class="pred-prob-bar">
                <div class="pred-prob-label">
                    <span>No Plaque: ${(1 - probability).toFixed(1)%}</span>
                    <span>Plaque: ${probability.toFixed(1)%}</span>
                </div>
                <div class="pred-prob-track">
                    <div class="pred-prob-fill" style="width: ${probability * 100}%; background: linear-gradient(90deg, ${hasPlaque ? '#ef4444' : '#10b981'}, ${hasPlaque ? '#dc2626' : '#059669'});"></div>
                </div>
            </div>

            <div class="pred-details">
                <h4 style="margin-bottom:8px;font-size:0.85rem;">📋 Các yếu tố đánh giá:</h4>
                <ul>
                    ${factors.map(f => `<li>• ${f}</li>`).join('')}
                    <li>• <strong>Xác suất:</strong> ${probability.toFixed(3)}</li>
                    <li>• <strong>Ngưỡng:</strong> ≥ 0.500 → Plaque</li>
                </ul>
            </div>

            <p style="margin-top:16px;font-size:0.7rem;color:#94a3b8;">
                ⚠️ Đây là demo heuristic — mô hình thực tế dùng MLP训练 trên 300 bệnh nhân (ROC-AUC: 0.727)
            </p>
        </div>
    `;
});
